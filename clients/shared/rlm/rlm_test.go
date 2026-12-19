package rlm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/ThatCatDev/tanrenai/shared/pkg/api"
	"github.com/ThatCatDev/tanrenai/shared/tools"
)

// wordEstimator counts whitespace-separated words as tokens, so tests can
// reason about budgets exactly.
type wordEstimator struct{}

func (wordEstimator) Estimate(s string) int { return len(strings.Fields(s)) }

func reply(content string) *api.ChatCompletionResponse {
	return &api.ChatCompletionResponse{Choices: []api.Choice{{Message: api.Message{Role: "assistant", Content: content}}}}
}

// numberedDoc builds n lines of "line <i> filler filler".
func numberedDoc(n int) string {
	var b strings.Builder
	for i := 1; i <= n; i++ {
		fmt.Fprintf(&b, "line %d filler filler\n", i)
	}

	return b.String()
}

// ── Store ───────────────────────────────────────────────────────────────

func TestDocLines(t *testing.T) {
	d := newDoc("d", "test", "alpha\nbeta\ngamma")
	if d.LineCount() != 3 {
		t.Fatalf("LineCount = %d, want 3", d.LineCount())
	}
	if got := d.Lines(2, 3); got != "beta\ngamma" {
		t.Errorf("Lines(2,3) = %q", got)
	}
	if got := d.Lines(0, 0); got != "alpha\nbeta\ngamma" {
		t.Errorf("Lines(0,0) = %q", got)
	}
	if got := d.Lines(2, 99); got != "beta\ngamma" {
		t.Errorf("Lines(2,99) = %q", got)
	}
	if got := d.Lines(5, 6); got != "" {
		t.Errorf("out-of-range Lines = %q, want empty", got)
	}
	if got := d.Line(1); got != "alpha" {
		t.Errorf("Line(1) = %q", got)
	}
	if d.Bytes() != 16 {
		t.Errorf("Bytes = %d", d.Bytes())
	}
}

func TestDocTrailingNewlineAndEmpty(t *testing.T) {
	if n := newDoc("d", "", "a\nb\n").LineCount(); n != 2 {
		t.Errorf("trailing newline: LineCount = %d, want 2", n)
	}
	e := newDoc("e", "", "")
	if e.LineCount() != 0 || e.Lines(1, 1) != "" {
		t.Errorf("empty doc should have no lines")
	}
}

func TestLongLinesAreWrapped(t *testing.T) {
	// One physical line of multi-byte runes, far longer than MaxLineLen.
	long := strings.Repeat("é", MaxLineLen*2) // 2 bytes per rune
	d := newDoc("d", "", long)
	if d.LineCount() < 4 {
		t.Fatalf("LineCount = %d, want the long line wrapped into >=4", d.LineCount())
	}
	var rebuilt strings.Builder
	for i := 1; i <= d.LineCount(); i++ {
		seg := d.Lines(i, i)
		if len(seg) > MaxLineLen {
			t.Fatalf("segment %d is %d bytes, over MaxLineLen", i, len(seg))
		}
		if !strings.HasPrefix(seg, "é") {
			t.Fatalf("segment %d does not start on a rune boundary", i)
		}
		rebuilt.WriteString(seg)
	}
	if rebuilt.String() != long {
		t.Error("wrapped segments do not reassemble to the original")
	}
}

func TestStorePutUniqueNamesAndOrder(t *testing.T) {
	s := NewStore()
	a := s.Put("/var/log/app.log", "file", "one")
	b := s.Put("/var/log/app.log", "file", "two")
	if a.Name != "var-log-app.log" {
		t.Errorf("handle = %q", a.Name)
	}
	if b.Name != "var-log-app.log-2" {
		t.Errorf("second handle = %q", b.Name)
	}
	if s.Len() != 2 {
		t.Errorf("Len = %d", s.Len())
	}
	list := s.List()
	if list[0].Content != "one" || list[1].Content != "two" {
		t.Error("List not in insertion order")
	}
	if got, ok := s.Get(" var-log-app.log "); !ok || got.Content != "one" {
		t.Error("Get should trim whitespace and find the doc")
	}
	if _, ok := s.Get("missing"); ok {
		t.Error("Get(missing) should fail")
	}
}

func TestStoreAppend(t *testing.T) {
	s := NewStore()
	s.Append("conversation", "archive", "first")
	d := s.Append("conversation", "ignored", "second\n")
	if d.Content != "first\nsecond\n" {
		t.Errorf("Content = %q", d.Content)
	}
	if d.Source != "archive" {
		t.Errorf("Source = %q, want the original", d.Source)
	}
	if s.Len() != 1 || d.LineCount() != 2 {
		t.Errorf("Len = %d, lines = %d", s.Len(), d.LineCount())
	}
}

func TestSanitizeName(t *testing.T) {
	cases := map[string]string{
		"":                "context",
		"///":             "context",
		"My File (1).txt": "My-File-1-.txt",
		"tool-shell_exec": "tool-shell_exec",
		"../../etc/hosts": "etc-hosts",
	}
	for in, want := range cases {
		if got := sanitizeName(in); got != want {
			t.Errorf("sanitizeName(%q) = %q, want %q", in, got, want)
		}
	}
	if got := sanitizeName(strings.Repeat("a", 200)); len(got) > 60 {
		t.Errorf("long name not shortened: %d chars", len(got))
	}
}

// ── Engine ──────────────────────────────────────────────────────────────

func TestEngineDefaults(t *testing.T) {
	e := NewEngine(NewStore(), Config{})
	if e.cfg.CtxSize != defaultCtxSize || e.cfg.MaxAnswerTokens != defaultMaxAnswerTokens ||
		e.cfg.MaxSubCalls != defaultMaxSubCalls || e.cfg.Parallel != 1 || e.cfg.Estimator == nil {
		t.Errorf("unexpected defaults: %+v", e.cfg)
	}
	small := NewEngine(NewStore(), Config{CtxSize: 2000, MaxAnswerTokens: 1900})
	if small.cfg.MaxAnswerTokens != 500 {
		t.Errorf("MaxAnswerTokens = %d, want capped to a quarter of the window", small.cfg.MaxAnswerTokens)
	}
	if got := (charEstimator{}).Estimate(strings.Repeat("x", 700)); got < 190 || got > 210 {
		t.Errorf("charEstimator = %d, want ~200", got)
	}
}

func TestQuerySingleCall(t *testing.T) {
	store := NewStore()
	store.Put("doc", "test", "the secret is 42\n")
	var seen *api.ChatCompletionRequest
	e := NewEngine(store, Config{
		CtxSize: 8000, Estimator: wordEstimator{},
		Complete: func(_ context.Context, req *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
			seen = req

			return reply(" 42 "), nil
		},
	})
	ans, stats, err := e.Query(context.Background(), "doc", "what is the secret?", 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if ans != "42" {
		t.Errorf("answer = %q", ans)
	}
	if stats.Chunks != 1 || stats.SubCalls != 1 || stats.Depth != 0 || stats.StartLine != 1 || stats.EndLine != 1 {
		t.Errorf("stats = %+v", stats)
	}
	user := seen.Messages[1].Content
	if !strings.Contains(user, "the secret is 42") || !strings.Contains(user, "what is the secret?") {
		t.Errorf("sub-call prompt missing text or question: %q", user)
	}
	if seen.MaxTokens == nil || *seen.MaxTokens != defaultMaxAnswerTokens {
		t.Error("sub-call should cap max_tokens")
	}
	if len(seen.Tools) != 0 {
		t.Error("sub-calls must not carry tools")
	}
}

// TestQueryMapReduce checks the core RLM property: a document far larger
// than the window is answered correctly, no single call exceeds the window,
// and every line is read exactly once.
func TestQueryMapReduce(t *testing.T) {
	const ctxSize = 1000
	store := NewStore()
	lines := strings.Split(strings.TrimRight(numberedDoc(2000), "\n"), "\n")
	lines[1336] = "line 1337 the launch code is TANGERINE"
	store.Put("big", "test", strings.Join(lines, "\n")+"\n") // ~8000 "tokens"

	var mu sync.Mutex
	linesSeen := map[string]int{}
	var mapCalls, reduceCalls int
	e := NewEngine(store, Config{
		CtxSize: ctxSize, MaxAnswerTokens: 100, Estimator: wordEstimator{},
		Complete: func(_ context.Context, req *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
			mu.Lock()
			defer mu.Unlock()
			total := 0
			for _, m := range req.Messages {
				total += wordEstimator{}.Estimate(m.Content)
			}
			if total+*req.MaxTokens > ctxSize {
				t.Errorf("sub-call of %d tokens (+%d answer) overflows the %d window", total, *req.MaxTokens, ctxSize)
			}
			user := req.Messages[1].Content
			if strings.Contains(user, "<notes>") {
				reduceCalls++
				if strings.Contains(user, "TANGERINE") {
					return reply("The launch code is TANGERINE (lines 1337)."), nil
				}

				return reply("not found"), nil
			}
			mapCalls++
			body := user[strings.Index(user, "<excerpt>\n")+len("<excerpt>\n") : strings.Index(user, "\n</excerpt>")]
			for _, l := range strings.Split(strings.TrimRight(body, "\n"), "\n") {
				linesSeen[l]++
			}
			if strings.Contains(body, "TANGERINE") {
				return reply("launch code = TANGERINE"), nil
			}

			return reply("NONE"), nil
		},
	})

	ans, stats, err := e.Query(context.Background(), "big", "what is the launch code?", 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(ans, "TANGERINE") {
		t.Errorf("answer = %q", ans)
	}
	if stats.Chunks < 8 {
		t.Errorf("Chunks = %d, want the document split many times", stats.Chunks)
	}
	if mapCalls != stats.Chunks || reduceCalls != 1 || stats.SubCalls != mapCalls+reduceCalls {
		t.Errorf("map=%d reduce=%d stats=%+v", mapCalls, reduceCalls, stats)
	}
	if len(linesSeen) != 2000 {
		t.Errorf("sub-calls saw %d distinct lines, want all 2000", len(linesSeen))
	}
	for l, n := range linesSeen {
		if n != 1 {
			t.Fatalf("line %q was read %d times, want exactly once", l, n)
		}
	}
}

func TestQueryNothingRelevant(t *testing.T) {
	store := NewStore()
	store.Put("big", "test", numberedDoc(1000))
	var calls int32
	e := NewEngine(store, Config{
		CtxSize: 1000, MaxAnswerTokens: 100, Estimator: wordEstimator{},
		Complete: func(context.Context, *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
			atomic.AddInt32(&calls, 1)

			return reply("`NONE.`"), nil
		},
	})
	ans, stats, err := e.Query(context.Background(), "big", "anything about dragons?", 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(ans, "Nothing relevant") {
		t.Errorf("answer = %q", ans)
	}
	if int(calls) != stats.Chunks {
		t.Errorf("made %d calls for %d chunks — no reduce call should run when every chunk is NONE", calls, stats.Chunks)
	}
}

// TestQueryRecursiveReduce forces the notes themselves to overflow the
// window so they must be merged in more than one level.
func TestQueryRecursiveReduce(t *testing.T) {
	store := NewStore()
	store.Put("big", "test", numberedDoc(2000))
	bigNote := strings.TrimSpace(strings.Repeat("fact ", 100))
	var merges, finals int32
	e := NewEngine(store, Config{
		CtxSize: 1000, MaxAnswerTokens: 200, Estimator: wordEstimator{}, Parallel: 4,
		Complete: func(_ context.Context, req *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
			total := 0
			for _, m := range req.Messages {
				total += wordEstimator{}.Estimate(m.Content)
			}
			if total+*req.MaxTokens > 1000 {
				t.Errorf("call of %d tokens overflows the window", total)
			}
			switch req.Messages[0].Content {
			case mapSystemPrompt:
				return reply(bigNote), nil
			case mergeSystemPrompt:
				atomic.AddInt32(&merges, 1)

				return reply("merged facts"), nil
			default:
				atomic.AddInt32(&finals, 1)

				return reply("final answer"), nil
			}
		},
	})
	ans, stats, err := e.Query(context.Background(), "big", "summarise", 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if ans != "final answer" || finals != 1 {
		t.Errorf("answer = %q, finals = %d", ans, finals)
	}
	if stats.Depth < 1 || merges < 2 {
		t.Errorf("expected a multi-level reduce: depth=%d merges=%d", stats.Depth, merges)
	}
	if stats.SubCalls != stats.Chunks+int(merges)+1 {
		t.Errorf("SubCalls = %d, want %d", stats.SubCalls, stats.Chunks+int(merges)+1)
	}
}

// TestQueryReduceConverges covers notes that never shrink: the engine must
// still terminate by trimming them.
func TestQueryReduceConverges(t *testing.T) {
	store := NewStore()
	store.Put("big", "test", numberedDoc(600))
	huge := strings.TrimSpace(strings.Repeat("blah ", 900)) // bigger than the whole budget
	var calls int32
	e := NewEngine(store, Config{
		CtxSize: 1000, MaxAnswerTokens: 200, Estimator: wordEstimator{},
		Complete: func(_ context.Context, req *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
			if atomic.AddInt32(&calls, 1) > 200 {
				t.Fatal("reduce did not converge")
			}
			if req.Messages[0].Content == reduceSystemPrompt {
				return reply("done"), nil
			}

			return reply(huge), nil
		},
	})
	ans, _, err := e.Query(context.Background(), "big", "summarise", 0, 0)
	if err != nil || ans != "done" {
		t.Fatalf("ans=%q err=%v", ans, err)
	}
}

func TestQueryLineRange(t *testing.T) {
	store := NewStore()
	store.Put("doc", "test", numberedDoc(100))
	var user string
	e := NewEngine(store, Config{
		CtxSize: 8000, Estimator: wordEstimator{},
		Complete: func(_ context.Context, req *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
			user = req.Messages[1].Content

			return reply("ok"), nil
		},
	})
	_, stats, err := e.Query(context.Background(), "doc", "q", 10, 12)
	if err != nil {
		t.Fatal(err)
	}
	if stats.StartLine != 10 || stats.EndLine != 12 {
		t.Errorf("stats = %+v", stats)
	}
	if !strings.Contains(user, "line 10 ") || !strings.Contains(user, "line 12 ") ||
		strings.Contains(user, "line 9 ") || strings.Contains(user, "line 13 ") {
		t.Errorf("range not respected: %q", user)
	}
}

func TestQueryErrors(t *testing.T) {
	store := NewStore()
	store.Put("doc", "test", numberedDoc(50))
	ok := func(context.Context, *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
		return reply("x"), nil
	}
	ctx := context.Background()

	if _, _, err := NewEngine(store, Config{}).Query(ctx, "doc", "q", 0, 0); err == nil {
		t.Error("want error with no completion function")
	}
	e := NewEngine(store, Config{CtxSize: 8000, Estimator: wordEstimator{}, Complete: ok})
	if _, _, err := e.Query(ctx, "doc", "  ", 0, 0); err == nil {
		t.Error("want error for empty question")
	}
	if _, _, err := e.Query(ctx, "nope", "q", 0, 0); err == nil || !strings.Contains(err.Error(), "rlm_list") {
		t.Errorf("want unknown-context error, got %v", err)
	}
	if _, _, err := e.Query(ctx, "doc", "q", 40, 30); err == nil {
		t.Error("want error for empty range")
	}

	boom := errors.New("backend down")
	failing := NewEngine(store, Config{CtxSize: 8000, Estimator: wordEstimator{},
		Complete: func(context.Context, *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
			return nil, boom
		}})
	if _, _, err := failing.Query(ctx, "doc", "q", 0, 0); !errors.Is(err, boom) {
		t.Errorf("want wrapped backend error, got %v", err)
	}
	empty := NewEngine(store, Config{CtxSize: 8000, Estimator: wordEstimator{},
		Complete: func(context.Context, *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
			return &api.ChatCompletionResponse{}, nil
		}})
	if _, _, err := empty.Query(ctx, "doc", "q", 0, 0); err == nil {
		t.Error("want error for a response with no choices")
	}
}

func TestQuerySubCallLimit(t *testing.T) {
	store := NewStore()
	store.Put("big", "test", numberedDoc(2000))
	var calls int32
	e := NewEngine(store, Config{
		CtxSize: 1000, MaxAnswerTokens: 100, MaxSubCalls: 3, Estimator: wordEstimator{},
		Complete: func(context.Context, *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
			atomic.AddInt32(&calls, 1)

			return reply("x"), nil
		},
	})
	_, _, err := e.Query(context.Background(), "big", "q", 0, 0)
	if err == nil || !strings.Contains(err.Error(), "narrow the line range") {
		t.Fatalf("want sub-call limit error, got %v", err)
	}
	if calls != 0 {
		t.Errorf("made %d calls; the limit must be checked before any work", calls)
	}
}

func TestQueryMapErrorStopsAndPropagates(t *testing.T) {
	store := NewStore()
	store.Put("big", "test", numberedDoc(2000))
	boom := errors.New("gpu fell over")
	var calls int32
	e := NewEngine(store, Config{
		CtxSize: 1000, MaxAnswerTokens: 100, Estimator: wordEstimator{},
		Complete: func(context.Context, *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
			if atomic.AddInt32(&calls, 1) == 2 {
				return nil, boom
			}

			return reply("note"), nil
		},
	})
	_, stats, err := e.Query(context.Background(), "big", "q", 0, 0)
	if !errors.Is(err, boom) {
		t.Fatalf("err = %v", err)
	}
	if int(calls) >= stats.Chunks {
		t.Errorf("made %d calls of %d chunks; should stop after the failure", calls, stats.Chunks)
	}
}

func TestQueryCancelled(t *testing.T) {
	store := NewStore()
	store.Put("big", "test", numberedDoc(2000))
	ctx, cancel := context.WithCancel(context.Background())
	e := NewEngine(store, Config{
		CtxSize: 1000, MaxAnswerTokens: 100, Estimator: wordEstimator{},
		Complete: func(context.Context, *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
			cancel()

			return reply("note"), nil
		},
	})
	if _, _, err := e.Query(ctx, "big", "q", 0, 0); !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
}

func TestQueryParallelAndProgress(t *testing.T) {
	store := NewStore()
	store.Put("big", "test", numberedDoc(2000))
	var inFlight, peak, progress int32
	e := NewEngine(store, Config{
		CtxSize: 1000, MaxAnswerTokens: 100, Parallel: 3, Estimator: wordEstimator{},
		OnSubCall: func(done, total int) {
			atomic.AddInt32(&progress, 1)
			if done > total {
				t.Errorf("progress %d/%d", done, total)
			}
		},
		Complete: func(context.Context, *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
			n := atomic.AddInt32(&inFlight, 1)
			for {
				p := atomic.LoadInt32(&peak)
				if n <= p || atomic.CompareAndSwapInt32(&peak, p, n) {
					break
				}
			}
			defer atomic.AddInt32(&inFlight, -1)

			return reply("n"), nil
		},
	})
	_, stats, err := e.Query(context.Background(), "big", "q", 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if peak > 3 {
		t.Errorf("peak concurrency %d exceeds Parallel=3", peak)
	}
	if int(progress) != stats.SubCalls {
		t.Errorf("progress fired %d times for %d sub-calls", progress, stats.SubCalls)
	}
}

func TestHelpers(t *testing.T) {
	for _, s := range []string{"", "NONE", " none. ", "`NONE`", "**None**"} {
		if !isNone(s) {
			t.Errorf("isNone(%q) = false", s)
		}
	}
	if isNone("none of the servers failed") {
		t.Error("a sentence starting with 'none' is not NONE")
	}
	got := truncateToTokens(strings.Repeat("é ", 100), 10, wordEstimator{})
	if (wordEstimator{}).Estimate(got) > 10 || !strings.HasSuffix(got, "[…]") {
		t.Errorf("truncateToTokens = %q", got)
	}
	if s := truncateToTokens("short", 10, wordEstimator{}); s != "short" {
		t.Errorf("short text changed: %q", s)
	}
	if s := truncateToTokens("a b c", 0, wordEstimator{}); s != "" {
		t.Errorf("zero budget should give empty, got %q", s)
	}
	groups := groupByBudget([]string{"a b", "c d", "e f g h i", "j"}, 4, wordEstimator{})
	if len(groups) != 3 || len(groups[0]) != 2 || len(groups[1]) != 1 || len(groups[2]) != 1 {
		t.Errorf("groupByBudget = %v", groups)
	}
}

// ── Runtime & tools ─────────────────────────────────────────────────────

func newTestRuntime(complete CompletionFunc) *Runtime {
	return New(Config{CtxSize: 16000, Estimator: wordEstimator{}, Complete: complete})
}

func exec(t *testing.T, reg *tools.Registry, name string, args any) *tools.ToolResult {
	t.Helper()
	raw, _ := json.Marshal(args)
	tool := reg.Get(name)
	if tool == nil {
		t.Fatalf("tool %s not registered", name)
	}
	if !json.Valid(tool.Parameters()) || tool.Description() == "" || tool.Name() != name {
		t.Fatalf("tool %s has bad metadata", name)
	}
	res, err := tool.Execute(context.Background(), string(raw))
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}

	return res
}

func TestRuntimeOffloadThreshold(t *testing.T) {
	r := newTestRuntime(nil)
	if r.OffloadTokens != 2000 {
		t.Errorf("OffloadTokens = %d, want ctx/8", r.OffloadTokens)
	}
	if tiny := New(Config{CtxSize: 4096}); tiny.OffloadTokens != minOffloadTokens {
		t.Errorf("small-window threshold = %d", tiny.OffloadTokens)
	}
	if out, moved := r.MaybeOffload("x", "test", "small"); moved || out != "small" {
		t.Error("small text must pass through untouched")
	}
	big := numberedDoc(1000)
	stub, moved := r.MaybeOffload("paste", "user message", big)
	if !moved {
		t.Fatal("large text should be offloaded")
	}
	if (wordEstimator{}).Estimate(stub) > 400 {
		t.Errorf("stub is %d tokens — too big to be a stub", (wordEstimator{}).Estimate(stub))
	}
	for _, want := range []string{`"paste"`, "1000 lines", "line 1 filler", "line 1000 filler", "rlm_query", "user message"} {
		if !strings.Contains(stub, want) {
			t.Errorf("stub missing %q:\n%s", want, stub)
		}
	}
	if d, ok := r.Store.Get("paste"); !ok || d.Content != big {
		t.Error("offloaded text must be stored intact")
	}
}

func TestHeadTail(t *testing.T) {
	if h, tl := headTail("short", 10, 10); h != "short" || tl != "" {
		t.Errorf("short: %q %q", h, tl)
	}
	s := strings.Repeat("é", 100)
	h, tl := headTail(s, 11, 11)
	if !strings.HasPrefix(s, h) || !strings.HasSuffix(s, tl) || len(h) > 11 || len(tl) > 11 || h == "" || tl == "" {
		t.Errorf("headTail split badly: %d %d", len(h), len(tl))
	}
}

func TestToolsListPeekGrep(t *testing.T) {
	r := newTestRuntime(nil)
	reg := tools.NewRegistry()
	r.Register(reg)

	if out := exec(t, reg, ToolList, map[string]any{}).Output; !strings.Contains(out, "No contexts") {
		t.Errorf("empty list = %q", out)
	}
	r.Store.Put("log", "file app.log", "boot ok\nERROR disk full\nretrying\nerror again\ndone\n")
	r.Store.Put("notes", "file notes.md", "nothing here\n")

	list := exec(t, reg, ToolList, map[string]any{}).Output
	if !strings.Contains(list, "log — 5 lines") || !strings.Contains(list, "preview: boot ok") || !strings.Contains(list, "notes") {
		t.Errorf("list = %q", list)
	}

	peek := exec(t, reg, ToolPeek, map[string]any{"name": "log", "start_line": 2, "num_lines": 2}).Output
	if peek != "[log lines 2-3 of 5]\nERROR disk full\nretrying\n[more: continue with start_line=4]" {
		t.Errorf("peek = %q", peek)
	}
	if out := exec(t, reg, ToolPeek, map[string]any{"name": "log"}).Output; !strings.Contains(out, "lines 1-5 of 5") || strings.Contains(out, "[more") {
		t.Errorf("default peek = %q", out)
	}
	if res := exec(t, reg, ToolPeek, map[string]any{"name": "log", "start_line": 99}); !res.IsError {
		t.Error("peek past the end should be an error")
	}
	if res := exec(t, reg, ToolPeek, map[string]any{"name": "zzz"}); !res.IsError {
		t.Error("peek of unknown context should be an error")
	}

	grep := exec(t, reg, ToolGrep, map[string]any{"pattern": "(?i)error", "name": "log"}).Output
	if grep != "log:2: ERROR disk full\nlog:4: error again" {
		t.Errorf("grep = %q", grep)
	}
	ctxGrep := exec(t, reg, ToolGrep, map[string]any{"pattern": "disk", "context_lines": 1}).Output
	if ctxGrep != "log:1- boot ok\nlog:2: ERROR disk full\nlog:3- retrying" {
		t.Errorf("grep with context = %q", ctxGrep)
	}
	limited := exec(t, reg, ToolGrep, map[string]any{"pattern": "(?i)error", "max_matches": 1}).Output
	if !strings.Contains(limited, "showing 1 of 2 matches") {
		t.Errorf("limited grep = %q", limited)
	}
	if out := exec(t, reg, ToolGrep, map[string]any{"pattern": "unicorn"}).Output; out != "No matches." {
		t.Errorf("no-match grep = %q", out)
	}
	for _, bad := range []map[string]any{{"pattern": ""}, {"pattern": "("}, {"pattern": "x", "name": "zzz"}} {
		if res := exec(t, reg, ToolGrep, bad); !res.IsError {
			t.Errorf("grep %v should be an error", bad)
		}
	}
	res, err := reg.Get(ToolGrep).Execute(context.Background(), "{not json")
	if err != nil || !res.IsError {
		t.Error("malformed arguments should be a tool-level error")
	}
}

func TestPeekRespectsOutputCap(t *testing.T) {
	r := newTestRuntime(nil)
	reg := tools.NewRegistry()
	r.Register(reg)
	r.Store.Put("wide", "test", strings.Repeat(strings.Repeat("x", 1000)+"\n", 100))
	out := exec(t, reg, ToolPeek, map[string]any{"name": "wide", "num_lines": 100}).Output
	if len(out) > peekMaxChars+200 {
		t.Errorf("peek returned %d chars, over the cap", len(out))
	}
	if !strings.Contains(out, "[more: continue with start_line=") {
		t.Error("capped peek should say how to continue")
	}
}

func TestGrepContextSeparatorsAndOverlap(t *testing.T) {
	r := newTestRuntime(nil)
	reg := tools.NewRegistry()
	r.Register(reg)
	r.Store.Put("d", "test", "a\nhit one\nb\nhit two\nc\nd\ne\nf\nhit three\n")
	out := exec(t, reg, ToolGrep, map[string]any{"pattern": "hit", "context_lines": 1, "max_matches": 500, "name": "d"}).Output
	want := "d:1- a\nd:2: hit one\nd:3- b\nd:4: hit two\nd:5- c\n--\nd:8- f\nd:9: hit three"
	if out != want {
		t.Errorf("grep =\n%s\nwant\n%s", out, want)
	}
}

func TestToolQuery(t *testing.T) {
	var lastQuestion string
	r := newTestRuntime(func(_ context.Context, req *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
		lastQuestion = req.Messages[1].Content

		return reply("It says hello."), nil
	})
	reg := tools.NewRegistry()
	r.Register(reg)
	r.Store.Put("doc", "test", "hello world\n")

	out := exec(t, reg, ToolQuery, map[string]any{"name": "doc", "question": "what does it say?"}).Output
	if !strings.HasPrefix(out, "It says hello.") || !strings.Contains(out, `read lines 1-1 of "doc" in 1 chunk(s), 1 sub-call(s)`) {
		t.Errorf("query = %q", out)
	}
	if !strings.Contains(lastQuestion, "what does it say?") {
		t.Error("question not forwarded")
	}
	for _, bad := range []map[string]any{{"question": "q"}, {"name": "doc"}, {"name": "zzz", "question": "q"}} {
		if res := exec(t, reg, ToolQuery, bad); !res.IsError {
			t.Errorf("query %v should be an error", bad)
		}
	}
}

func TestToolQueryEmptyAnswerAndCancel(t *testing.T) {
	r := newTestRuntime(func(context.Context, *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
		return reply(""), nil
	})
	reg := tools.NewRegistry()
	r.Register(reg)
	r.Store.Put("doc", "test", "x\n")
	if out := exec(t, reg, ToolQuery, map[string]any{"name": "doc", "question": "q"}).Output; !strings.Contains(out, "empty answer") {
		t.Errorf("empty answer not flagged: %q", out)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	r2 := newTestRuntime(func(ctx context.Context, _ *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
		return nil, ctx.Err()
	})
	reg2 := tools.NewRegistry()
	r2.Register(reg2)
	r2.Store.Put("doc", "test", "x\n")
	if _, err := reg2.Get(ToolQuery).Execute(ctx, `{"name":"doc","question":"q"}`); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled query should return the context error, got %v", err)
	}
}

func TestToolLoad(t *testing.T) {
	r := newTestRuntime(nil)
	reg := tools.NewRegistry()
	r.Register(reg)
	dir := t.TempDir()
	path := filepath.Join(dir, "big.log")
	content := numberedDoc(5000) + "bad\xffbyte\n"
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}

	out := exec(t, reg, ToolLoad, map[string]any{"path": path, "name": "biglog"}).Output
	if !strings.Contains(out, "biglog — 5001 lines") {
		t.Errorf("load = %q", out)
	}
	d, _ := r.Store.Get("biglog")
	if !strings.Contains(d.Line(5001), "bad\uFFFDbyte") {
		t.Errorf("invalid UTF-8 should be replaced, got %q", d.Line(5001))
	}
	// Default handle comes from the path.
	exec(t, reg, ToolLoad, map[string]any{"path": path})
	if r.Store.Len() != 2 {
		t.Errorf("Len = %d", r.Store.Len())
	}
	for _, bad := range []map[string]any{{}, {"path": filepath.Join(dir, "missing")}, {"path": dir}} {
		if res := exec(t, reg, ToolLoad, bad); !res.IsError {
			t.Errorf("load %v should be an error", bad)
		}
	}
}

// fakeTool returns a fixed result.
type fakeTool struct {
	name string
	res  *tools.ToolResult
}

func (f *fakeTool) Name() string                { return f.name }
func (f *fakeTool) Description() string         { return "fake" }
func (f *fakeTool) Parameters() json.RawMessage { return json.RawMessage(`{"type":"object"}`) }
func (f *fakeTool) Execute(context.Context, string) (*tools.ToolResult, error) {
	return f.res, nil
}

func TestPostProcessOffloadsToolOutput(t *testing.T) {
	r := newTestRuntime(nil)
	reg := tools.NewRegistry()
	r.Register(reg)
	if reg.PostProcess == nil {
		t.Fatal("Register must install the PostProcess hook")
	}
	big := numberedDoc(3000)

	orig := &tools.ToolResult{Output: big, Diff: "keep me"}
	got := reg.PostProcess("shell_exec", orig)
	if got == orig || !strings.Contains(got.Output, `stored as context "tool-shell_exec"`) || got.Diff != "keep me" {
		t.Errorf("large output not offloaded correctly: %q", got.Output[:120])
	}
	if orig.Output != big {
		t.Error("the original result must not be mutated")
	}
	if d, ok := r.Store.Get("tool-shell_exec"); !ok || d.Content != big {
		t.Error("full output must be in the store")
	}

	small := &tools.ToolResult{Output: "ok"}
	if reg.PostProcess("shell_exec", small) != small {
		t.Error("small results pass through")
	}
	failed := &tools.ToolResult{Output: big, IsError: true}
	if reg.PostProcess("shell_exec", failed) != failed {
		t.Error("error results pass through so the model sees the failure")
	}
	own := &tools.ToolResult{Output: big}
	if reg.PostProcess(ToolPeek, own) != own {
		t.Error("RLM tools' own output must never be re-offloaded")
	}
	if reg.PostProcess("x", nil) != nil {
		t.Error("nil result passes through")
	}
	if r.Store.Len() != 1 {
		t.Errorf("Len = %d, want only the one offloaded output", r.Store.Len())
	}
}

func TestRegisterToolSetAndPrompt(t *testing.T) {
	r := newTestRuntime(nil)
	reg := tools.NewRegistry()
	r.Register(reg)
	for _, name := range ToolNames() {
		if reg.Get(name) == nil {
			t.Errorf("%s not registered", name)
		}
		if tools.ToolRisk(name) != tools.RiskReadOnly {
			t.Errorf("%s should be read-only risk", name)
		}
		if !strings.Contains(r.SystemPrompt(), name) {
			t.Errorf("system prompt does not mention %s", name)
		}
	}
	sub := reg.Subset(ToolPeek, "file_read")
	if sub.PostProcess == nil || sub.Get(ToolPeek) == nil {
		t.Error("Subset must carry the RLM tools asked for and the offload hook")
	}
}

// ── Conversation archive ────────────────────────────────────────────────

func TestFormatTranscript(t *testing.T) {
	msgs := []api.Message{
		{Role: "system", Content: "pinned prompt — must not be archived"},
		{Role: "user", Content: "deploy key is ZX-99\n"},
		{Role: "assistant", ToolCalls: []api.ToolCall{{
			Function: api.ToolCallFunction{Name: "shell_exec", Arguments: `{"command":"ls"}`},
		}}},
		{Role: "tool", Name: "shell_exec", Content: "a.txt\nb.txt"},
		{Role: "assistant", Content: ""}, // nothing to keep
		{Role: "user", ContentParts: []api.ContentPart{
			{Type: "text", Text: "what is in this picture?"},
			{Type: "image_url", ImageURL: &api.ImageURL{URL: "data:image/png;base64,AAAA"}},
		}},
		{Role: "assistant", Content: "A cat."},
	}
	want := "[user]\ndeploy key is ZX-99\n\n" +
		"[assistant]\n(called tool shell_exec with {\"command\":\"ls\"})\n\n" +
		"[tool result: shell_exec]\na.txt\nb.txt\n\n" +
		"[user]\nwhat is in this picture?\n(image attachment — not archived)\n\n" +
		"[assistant]\nA cat.\n\n"
	if got := FormatTranscript(msgs); got != want {
		t.Errorf("transcript =\n%q\nwant\n%q", got, want)
	}
	if strings.Contains(FormatTranscript(msgs), "base64") {
		t.Error("image data must not be archived")
	}
	if FormatTranscript(nil) != "" || FormatTranscript([]api.Message{{Role: "system", Content: "x"}}) != "" {
		t.Error("nothing to archive should give an empty transcript")
	}
}

func TestArchiveMessagesAccumulatesAndIsSearchable(t *testing.T) {
	r := newTestRuntime(nil)
	reg := tools.NewRegistry()
	r.Register(reg)

	r.ArchiveMessages(nil)
	r.ArchiveMessages([]api.Message{{Role: "system", Content: "only pinned"}})
	if r.Store.Len() != 0 {
		t.Fatal("archiving nothing must not create the context")
	}

	r.ArchiveMessages([]api.Message{
		{Role: "user", Content: "the staging password hint is 'walrus'"},
		{Role: "assistant", Content: "Noted."},
	})
	first, _ := r.Store.Get(ConversationContext)
	firstLines := first.LineCount()
	r.ArchiveMessages([]api.Message{{Role: "user", Content: "second batch"}})

	d, ok := r.Store.Get(ConversationContext)
	if !ok || r.Store.Len() != 1 {
		t.Fatalf("want exactly one %q context, have %d", ConversationContext, r.Store.Len())
	}
	if d.Lines(1, firstLines) != first.Content {
		t.Error("earlier archived text (and its line numbers) must not change when more is appended")
	}
	if !strings.Contains(d.Content, "second batch") {
		t.Error("second batch not appended")
	}

	grep := exec(t, reg, ToolGrep, map[string]any{"pattern": "walrus", "name": ConversationContext, "context_lines": 1}).Output
	if !strings.Contains(grep, "conversation:1- [user]") || !strings.Contains(grep, "conversation:2: the staging password hint is 'walrus'") {
		t.Errorf("archived turn not found with its speaker: %q", grep)
	}
	if list := exec(t, reg, ToolList, map[string]any{}).Output; !strings.Contains(list, "conversation —") || !strings.Contains(list, "archived in full") {
		t.Errorf("list = %q", list)
	}
	if !strings.Contains(r.SystemPrompt(), `"conversation"`) {
		t.Error("system prompt should tell the model where compacted turns go")
	}
}
