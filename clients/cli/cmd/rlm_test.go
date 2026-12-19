package cmd

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ThatCatDev/tanrenai/client/internal/chatctx"
	"github.com/ThatCatDev/tanrenai/shared/agent"
	"github.com/ThatCatDev/tanrenai/shared/apiclient"
	"github.com/ThatCatDev/tanrenai/shared/pkg/api"
	"github.com/ThatCatDev/tanrenai/shared/rlm"
	"github.com/ThatCatDev/tanrenai/shared/tools"
)

func newRLMTestRuntime() *rlm.Runtime {
	// 16k window → offload threshold of 2000 tokens.
	return rlm.New(rlm.Config{CtxSize: 16000, Estimator: chatctx.NewTokenEstimator()})
}

func writeTemp(t *testing.T, name, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}

	return path
}

func TestLoadContextFileRLM_SmallFileStaysPinned(t *testing.T) {
	mgr := chatctx.NewManager(chatctx.Config{CtxSize: 16000}, chatctx.NewTokenEstimator())
	rt := newRLMTestRuntime()
	path := writeTemp(t, "notes.md", "short notes\n")

	msg, err := loadContextFileRLM(mgr, rt, path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(msg, "Loaded context file: ") {
		t.Errorf("msg = %q", msg)
	}
	if len(mgr.ContextFiles()) != 1 || rt.Store.Len() != 0 {
		t.Errorf("small file should be pinned, not stored: pinned=%d stored=%d", len(mgr.ContextFiles()), rt.Store.Len())
	}
}

func TestLoadContextFileRLM_LargeFileGoesToStore(t *testing.T) {
	mgr := chatctx.NewManager(chatctx.Config{CtxSize: 16000}, chatctx.NewTokenEstimator())
	rt := newRLMTestRuntime()
	big := strings.Repeat("a line of log output that goes on for a while\n", 5000)
	path := writeTemp(t, "huge.log", big)

	msg, err := loadContextFileRLM(mgr, rt, path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(msg, "into RLM store") || !strings.Contains(msg, "5000 lines") {
		t.Errorf("msg = %q", msg)
	}
	if len(mgr.ContextFiles()) != 0 {
		t.Error("a large file must not be pinned into the prompt")
	}
	docs := rt.Store.List()
	if len(docs) != 1 || docs[0].Content != big {
		t.Fatal("large file should be stored intact")
	}
	// The prompt must stay small no matter how big the file was.
	if tokens := mgr.Estimator().EstimateMessages(mgr.Messages()); tokens > 100 {
		t.Errorf("prompt is %d tokens after loading a large file", tokens)
	}

	prompt := rlmSystemPrompt(rt)
	if !strings.Contains(prompt, "Contexts loaded by the user") || !strings.Contains(prompt, docs[0].Name) {
		t.Errorf("system prompt should list the loaded context:\n%s", prompt)
	}
}

func TestLoadContextFileRLM_NilRuntimeAndErrors(t *testing.T) {
	mgr := chatctx.NewManager(chatctx.Config{CtxSize: 16000}, chatctx.NewTokenEstimator())
	big := strings.Repeat("x\n", 50000)
	path := writeTemp(t, "big.txt", big)

	// RLM off: unchanged behaviour — the file is pinned whatever its size.
	if _, err := loadContextFileRLM(mgr, nil, path); err != nil {
		t.Fatal(err)
	}
	if len(mgr.ContextFiles()) != 1 {
		t.Error("with RLM off the file should be pinned as before")
	}
	if _, err := loadContextFileRLM(mgr, newRLMTestRuntime(), filepath.Join(t.TempDir(), "missing")); err == nil {
		t.Error("want an error for a missing file")
	}
}

func TestRLMSystemPromptWithoutContexts(t *testing.T) {
	prompt := rlmSystemPrompt(newRLMTestRuntime())
	if strings.Contains(prompt, "Contexts loaded by the user") {
		t.Error("should not list contexts when none are loaded")
	}
	if !strings.Contains(prompt, "rlm_query") {
		t.Error("prompt should explain the tools")
	}
}

func TestOffloadUserInput(t *testing.T) {
	if got := offloadUserInput(nil, "hello"); got != "hello" {
		t.Errorf("nil runtime changed input: %q", got)
	}
	rt := newRLMTestRuntime()
	if got := offloadUserInput(rt, "what does this do?"); got != "what does this do?" {
		t.Errorf("normal input changed: %q", got)
	}
	if rt.Store.Len() != 0 {
		t.Error("normal input must not be stored")
	}

	paste := strings.Repeat("pasted stack trace line\n", 4000) + "why did this crash?"
	got := offloadUserInput(rt, paste)
	if len(got) > 4000 {
		t.Errorf("stub is %d chars — the paste was not moved out", len(got))
	}
	for _, want := range []string{"too large for the context window", `"user-message"`, "why did this crash?", "rlm_query"} {
		if !strings.Contains(got, want) {
			t.Errorf("stub missing %q", want)
		}
	}
	if d, ok := rt.Store.Get("user-message"); !ok || d.Content != paste {
		t.Error("the full message must be stored intact")
	}
}

func deltaEvent(text string) apiclient.StreamEvent {
	return apiclient.StreamEvent{Chunk: &api.ChatCompletionChunk{
		Choices: []api.ChunkChoice{{Delta: api.MessageDelta{Content: text}}},
	}}
}

func TestRLMCompleteViaStream(t *testing.T) {
	var gotStream bool
	stream := func(_ context.Context, req *api.ChatCompletionRequest) (<-chan apiclient.StreamEvent, error) {
		gotStream = req.Stream
		ch := make(chan apiclient.StreamEvent, 4)
		ch <- deltaEvent("hello ")
		ch <- apiclient.StreamEvent{} // keep-alive with no chunk
		ch <- deltaEvent("world")
		ch <- apiclient.StreamEvent{Done: true}
		close(ch)

		return ch, nil
	}
	complete := rlmCompleteViaStream(func() agent.StreamingCompletionFunc { return stream })
	req := &api.ChatCompletionRequest{}
	resp, err := complete(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	if got := resp.Choices[0].Message.Content; got != "hello world" {
		t.Errorf("content = %q", got)
	}
	if !gotStream {
		t.Error("the backend request should be a streaming one")
	}
	if req.Stream {
		t.Error("the caller's request must not be mutated")
	}
}

func TestRLMCompleteViaStreamErrors(t *testing.T) {
	ctx := context.Background()
	if _, err := rlmCompleteViaStream(func() agent.StreamingCompletionFunc { return nil })(ctx, &api.ChatCompletionRequest{}); err == nil {
		t.Error("want an error when no backend is configured")
	}

	boom := errors.New("connection reset")
	startFails := func(context.Context, *api.ChatCompletionRequest) (<-chan apiclient.StreamEvent, error) {
		return nil, boom
	}
	if _, err := rlmCompleteViaStream(func() agent.StreamingCompletionFunc { return startFails })(ctx, &api.ChatCompletionRequest{}); !errors.Is(err, boom) {
		t.Errorf("err = %v", err)
	}

	midStream := func(context.Context, *api.ChatCompletionRequest) (<-chan apiclient.StreamEvent, error) {
		ch := make(chan apiclient.StreamEvent, 3)
		ch <- deltaEvent("partial")
		ch <- apiclient.StreamEvent{Err: boom}
		ch <- deltaEvent("ignored")
		close(ch)

		return ch, nil
	}
	if _, err := rlmCompleteViaStream(func() agent.StreamingCompletionFunc { return midStream })(ctx, &api.ChatCompletionRequest{}); !errors.Is(err, boom) {
		t.Errorf("a mid-stream error must fail the sub-call rather than return a partial answer, got %v", err)
	}
}

// TestCompactedTurnsStayRecoverable runs the whole path the session wires
// up: a detail the summary loses is still found by the model's own tool.
func TestCompactedTurnsStayRecoverable(t *testing.T) {
	est := chatctx.NewTokenEstimator()
	mgr := chatctx.NewManager(chatctx.Config{CtxSize: 1000, ResponseBudget: 100}, est)
	rt := rlm.New(rlm.Config{CtxSize: 1000, Estimator: est})
	mgr.SetArchiver(rt.ArchiveMessages)

	mgr.Append(api.Message{Role: "user", Content: "Remember: the rollback tag is v2.4.17-hotfix3."})
	mgr.Append(api.Message{Role: "assistant", Content: "Got it."})
	for i := 0; i < 12; i++ {
		mgr.Append(api.Message{Role: "user", Content: strings.Repeat("unrelated chatter ", 60)})
	}
	lossy := func(context.Context, *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
		return &api.ChatCompletionResponse{Choices: []api.Choice{{
			Message: api.Message{Role: "assistant", Content: "The user mentioned a rollback tag and then chatted."},
		}}}, nil
	}
	if err := mgr.Summarize(context.Background(), lossy); err != nil {
		t.Fatal(err)
	}

	var prompt strings.Builder
	for _, m := range mgr.Messages() {
		prompt.WriteString(m.Content)
	}
	if strings.Contains(prompt.String(), "v2.4.17-hotfix3") {
		t.Fatal("test setup: the exact tag should be gone from the prompt after compaction")
	}

	reg := tools.NewRegistry()
	rt.Register(reg)
	res, err := reg.Get(rlm.ToolGrep).Execute(context.Background(), `{"pattern":"rollback tag","name":"conversation"}`)
	if err != nil || res.IsError {
		t.Fatalf("grep failed: %v %v", err, res)
	}
	if !strings.Contains(res.Output, "v2.4.17-hotfix3") {
		t.Errorf("the exact detail should be recoverable from the archive, got %q", res.Output)
	}
}
