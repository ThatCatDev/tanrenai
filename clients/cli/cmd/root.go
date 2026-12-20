package cmd

import (
	"errors"
	"fmt"
	"net/url"
	"os"
	"strings"

	"github.com/spf13/cobra"
)

var (
	serverURL string
	// serverURLExplicit is true when the user pointed the CLI at a backend
	// themselves (--server-url flag or TANRENAI_SERVER_URL), as opposed to
	// the built-in default or a URL remembered from `tanrenai login`.
	serverURLExplicit bool
	authToken         string // populated from stored credentials
)

var rootCmd = &cobra.Command{
	Use:   "tanrenai",
	Short: "Tanrenai — AI assistant client",
	Long:  "Tanrenai (鍛錬AI) client — connects to the tanrenai backend for LLM inference, memory, and tool use.",
	// Runtime failures (auth, network, model load) are not usage errors —
	// dumping the flag list after them buries the actual message, and the
	// VS Code extension surfaces the stderr tail to the user verbatim.
	SilenceUsage: true,
	PersistentPreRun: func(cmd *cobra.Command, args []string) {
		// Environment variable fallback: flag wins if explicitly set
		flagSet := cmd.Flags().Changed("server-url")
		serverURLExplicit = flagSet
		if !flagSet {
			if v := os.Getenv("TANRENAI_SERVER_URL"); v != "" {
				serverURL = v
				serverURLExplicit = true
			}
		}

		// Load stored credentials (from `tanrenai login`). If the access
		// token is expired or nearly so, transparently refresh via the
		// platform's /api/auth/refresh endpoint before any command runs.
		// Credentials override server-url if the flag wasn't explicitly set.
		creds, err := loadCredentials()
		if err != nil {
			return
		}
		if !flagSet && creds.ServerURL != "" {
			// A stored login outranks the env var (unchanged precedence),
			// so the URL is no longer one the user named for this run.
			serverURL = creds.ServerURL
			serverURLExplicit = false
		}
		if flagSet && !sameBackend(serverURL, creds.ServerURL) {
			// --server-url names a different machine from the one the
			// stored login belongs to (a self-hosted `tanrenai serve`,
			// say). The login token is a credential for the platform that
			// issued it; it is not sent anywhere else.
			return
		}
		refreshed, rerr := maybeRefreshCredentials(creds)
		if rerr != nil {
			if errors.Is(rerr, errSessionExpired) {
				fmt.Fprintf(os.Stderr, "warning: %v\n", rerr)
			} else {
				fmt.Fprintf(os.Stderr, "warning: token refresh failed: %v (continuing with existing token)\n", rerr)
			}
		}
		if refreshed != nil {
			authToken = refreshed.AccessToken
		} else {
			authToken = creds.AccessToken
		}
	},
}

// sameBackend reports whether target is the backend a stored login was
// issued by, comparing scheme-less host and port. A login that recorded no
// URL is treated as matching, which keeps credentials files written before
// server_url existed working.
func sameBackend(target, loginURL string) bool {
	if loginURL == "" {
		return true
	}
	t, err1 := url.Parse(target)
	l, err2 := url.Parse(loginURL)
	if err1 != nil || err2 != nil || t.Host == "" || l.Host == "" {
		return strings.TrimRight(target, "/") == strings.TrimRight(loginURL, "/")
	}

	return strings.EqualFold(t.Host, l.Host)
}

func Execute() error {
	return rootCmd.Execute()
}

func init() {
	rootCmd.PersistentFlags().StringVar(&serverURL, "server-url", "http://127.0.0.1:8080", "backend server URL")
	rootCmd.PersistentFlags().Bool("local", false, "start embedded GPU + backend servers (single-binary mode)")
	rootCmd.PersistentFlags().Int("gpu-layers", -1, "GPU offload layers (-1 = all); only used with --local")
	rootCmd.PersistentFlags().Bool("flash-attn", true, "enable flash attention; only used with --local")
	rootCmd.PersistentFlags().Bool("cpu-moe", false, "keep MoE expert weights on CPU; only used with --local")
	rootCmd.PersistentFlags().Bool("no-kv-offload", false, "keep KV cache on CPU to save VRAM; only used with --local")
	rootCmd.PersistentFlags().Bool("fit", false, "auto-adjust to fit device memory; only used with --local")
}
