package cmd

import (
	"strings"
	"testing"
)

// TestResolveSessionMode pins the decision tree for where `tanrenai run`
// sends inference: --local, an explicitly named backend, stored
// credentials, or the embedded local fallback.
func TestResolveSessionMode(t *testing.T) {
	cases := []struct {
		name     string
		local    bool
		explicit bool
		token    string
		want     sessionMode
		wantLog  string
	}{
		{name: "local flag wins over everything", local: true, explicit: true, token: "tok", want: sessionModeLocal},
		{name: "explicit server-url without login is remote", explicit: true, want: sessionModeRemote, wantLog: "Using backend at http://gpu-box:8080"},
		{name: "explicit server-url with login is remote", explicit: true, token: "tok", want: sessionModeRemote, wantLog: "Using backend at http://gpu-box:8080"},
		{name: "logged in uses the platform", token: "tok", want: sessionModeRemote},
		{name: "nothing configured falls back to local", want: sessionModeLocal, wantLog: "Not logged in"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			prevURL, prevExplicit, prevToken := serverURL, serverURLExplicit, authToken
			defer func() { serverURL, serverURLExplicit, authToken = prevURL, prevExplicit, prevToken }()
			serverURL, serverURLExplicit, authToken = "http://gpu-box:8080", tc.explicit, tc.token

			var logged []string
			log := &startupLog{emit: func(_, msg string) { logged = append(logged, msg) }}
			if got := resolveSessionMode(runParams{local: tc.local}, log); got != tc.want {
				t.Errorf("mode = %v, want %v", got, tc.want)
			}
			if tc.wantLog == "" {
				if len(logged) != 0 {
					t.Errorf("unexpected log output: %q", logged)
				}

				return
			}
			if len(logged) != 1 || !strings.Contains(logged[0], tc.wantLog) {
				t.Errorf("log = %q, want one line containing %q", logged, tc.wantLog)
			}
		})
	}
}

// TestSameBackend pins when a stored login token may be sent: only to the
// backend that issued it. Pointing --server-url at another machine must not
// hand that machine the platform credential.
func TestSameBackend(t *testing.T) {
	cases := []struct {
		target, login string
		want          bool
	}{
		{"https://api.example.com", "https://api.example.com", true},
		{"https://api.example.com/", "https://API.example.com", true},
		{"http://192.168.1.50:8080", "https://api.example.com", false},
		{"https://api.example.com:8443", "https://api.example.com", false},
		{"https://evil.example.com", "https://api.example.com", false},
		{"https://api.example.com.evil.net", "https://api.example.com", false},
		{"http://192.168.1.50:8080", "", true},
		{"not a url", "https://api.example.com", false},
	}
	for _, tc := range cases {
		if got := sameBackend(tc.target, tc.login); got != tc.want {
			t.Errorf("sameBackend(%q, %q) = %v, want %v", tc.target, tc.login, got, tc.want)
		}
	}
}
