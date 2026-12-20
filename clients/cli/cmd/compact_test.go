package cmd

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/ThatCatDev/tanrenai/client/internal/chatctx"
	"github.com/ThatCatDev/tanrenai/shared/agent"
	"github.com/ThatCatDev/tanrenai/shared/apiclient"
	"github.com/ThatCatDev/tanrenai/shared/pkg/api"
	"github.com/ThatCatDev/tanrenai/shared/tools"
)

// chattyTool returns a numbered block of text big enough that a handful of
// calls overflows a small context window.
type chattyTool struct{ calls int }

func (c *chattyTool) Name() string                { return "chatty" }
func (c *chattyTool) Description() string         { return "returns a lot of text" }
func (c *chattyTool) Parameters() json.RawMessage { return json.RawMessage(`{"type":"object"}`) }
func (c *chattyTool) Execute(context.Context, string) (*tools.ToolResult, error) {
	c.calls++

	return &tools.ToolResult{Output: fmt.Sprintf("result-%02d %s", c.calls, strings.Repeat("data ", 300))}, nil
}

func streamOf(chunks ...api.ChatCompletionChunk) <-chan apiclient.StreamEvent {
	ch := make(chan apiclient.StreamEvent, len(chunks)+1)
	for i := range chunks {
		ch <- apiclient.StreamEvent{Chunk: &chunks[i]}
	}
	ch <- apiclient.StreamEvent{Done: true}
	close(ch)

	return ch
}

func textChunk(text string) api.ChatCompletionChunk {
	stop := "stop"

	return api.ChatCompletionChunk{Choices: []api.ChunkChoice{{
		Delta: api.MessageDelta{Role: "assistant", Content: text}, FinishReason: &stop,
	}}}
}

func toolCallChunk(id string) api.ChatCompletionChunk {
	reason := "tool_calls"

	return api.ChatCompletionChunk{Choices: []api.ChunkChoice{{
		Delta: api.MessageDelta{Role: "assistant", ToolCalls: []api.ToolCallDelta{{
			Index: 0, ID: id, Type: "function",
			Function: &api.ToolCallFunction{Name: "chatty", Arguments: fmt.Sprintf(`{"n":%q}`, id)},
		}}},
		FinishReason: &reason,
	}}}
}

// fakeModel plays an agent turn: toolCalls tool calls, then a final answer.
// Summarisation requests (no tools attached) are answered separately. It
// records the size of every agent request it is sent.
type fakeModel struct {
	est        *chatctx.TokenEstimator
	toolCalls  int
	agentReqs  int
	summaries  int
	maxRequest int
	failAt     int // agent request number that errors (0 = never)
}

func (f *fakeModel) stream(_ context.Context, req *api.ChatCompletionRequest) (<-chan apiclient.StreamEvent, error) {
	if len(req.Tools) == 0 {
		f.summaries++

		return streamOf(textChunk(fmt.Sprintf("summary #%d", f.summaries))), nil
	}
	f.agentReqs++
	if size := f.est.EstimateMessages(req.Messages); size > f.maxRequest {
		f.maxRequest = size
	}
	if f.failAt == f.agentReqs {
		return nil, errors.New("backend fell over")
	}
	if f.agentReqs <= f.toolCalls {
		return streamOf(toolCallChunk(fmt.Sprintf("call-%02d", f.agentReqs))), nil
	}

	return streamOf(textChunk("All done: the final answer.")), nil
}

type compactHarness struct {
	mgr       *chatctx.Manager
	model     *fakeModel
	compactor *midTurnCompactor
	reg       *tools.Registry
	archived  []api.Message
	events    []string
}

const harnessCtx, harnessResponse, harnessTools = 4000, 300, 200

func newCompactHarness(toolCalls int) *compactHarness {
	est := chatctx.NewTokenEstimator()
	h := &compactHarness{
		mgr:   chatctx.NewManager(chatctx.Config{CtxSize: harnessCtx, ResponseBudget: harnessResponse, ToolsBudget: harnessTools}, est),
		model: &fakeModel{est: est, toolCalls: toolCalls},
		reg:   tools.NewRegistry(),
	}
	h.reg.Register(&chattyTool{})
	h.mgr.SetSystemPrompt("you are an agent")
	h.mgr.SetArchiver(func(msgs []api.Message) { h.archived = append(h.archived, msgs...) })
	h.compactor = &midTurnCompactor{
		mgr:      h.mgr,
		complete: chatctx.CompletionFunc(completeViaStream(func() agent.StreamingCompletionFunc { return h.model.stream })),
		onStart:  func() { h.events = append(h.events, "start") },
		onDone:   func(folded int, _ []api.Message) { h.events = append(h.events, fmt.Sprintf("done:%d", folded)) },
		onError:  func(err error) { h.events = append(h.events, "error:"+err.Error()) },
	}

	return h
}

// runTurn drives one agent turn the way pipe mode and the TUI do.
func (h *compactHarness) runTurn(input string, persist bool) ([]api.Message, error) {
	h.mgr.Append(api.Message{Role: "user", Content: input})
	windowed := h.mgr.Messages()
	h.compactor.reset(context.Background())
	result, err := agent.RunStreaming(context.Background(), h.model.stream, windowed, agent.StreamingConfig{
		Config:          agent.Config{Tools: h.reg, MaxIterations: 50},
		OnBeforeRequest: h.compactor.beforeRequest(persist),
	})

	return h.compactor.finishTurn(h.mgr, windowed, result), err
}

// toolResultsSeen lists the "result-NN" labels in msgs, in order.
func toolResultsSeen(msgs []api.Message) []string {
	var out []string
	for _, m := range msgs {
		if m.Role == "tool" {
			out = append(out, strings.SplitN(m.Content, " ", 2)[0])
		}
	}

	return out
}

// TestMidTurnCompactionKeepsALongTurnInsideTheWindow is the point of the
// feature: one turn whose tool output is several times the window must
// finish, with every request under the limit and nothing lost.
func TestMidTurnCompactionKeepsALongTurnInsideTheWindow(t *testing.T) {
	const calls = 30 // ~30 × 400 tokens of tool output against a 4000-token window
	h := newCompactHarness(calls)

	newMsgs, err := h.runTurn("do the long job", true)
	if err != nil {
		t.Fatal(err)
	}
	if h.model.summaries < 2 {
		t.Fatalf("expected several mid-turn folds, got %d", h.model.summaries)
	}
	if limit := harnessCtx - harnessResponse - harnessTools; h.model.maxRequest > limit {
		t.Errorf("largest request was %d tokens, over the %d the window allows", h.model.maxRequest, limit)
	}
	if !h.compactor.compacted.Load() {
		t.Error("compactor should record that it rewrote the Manager")
	}

	// Every tool result is either archived or still in history — once, in order.
	history := h.mgr.History()
	got := append(toolResultsSeen(h.archived), toolResultsSeen(history)...)
	if len(got) != calls {
		t.Fatalf("%d tool results accounted for, want %d: %v", len(got), calls, got)
	}
	for i, label := range got {
		if label != fmt.Sprintf("result-%02d", i+1) {
			t.Fatalf("tool results lost, duplicated or reordered: %v", got)
		}
	}
	if len(h.archived) == 0 || h.archived[0].Role != "user" || h.archived[0].Content != "do the long job" {
		t.Error("the user's message was folded and must be the first thing archived")
	}

	// The turn's output is what finishTurn returned and what history ends with.
	last := history[len(history)-1]
	if last.Role != "assistant" || last.Content != "All done: the final answer." {
		t.Errorf("history does not end with the final answer: %+v", last)
	}
	if len(newMsgs) == 0 || newMsgs[len(newMsgs)-1].Content != last.Content {
		t.Error("finishTurn should hand back the turn's messages, ending with the answer")
	}
	if !strings.HasPrefix(h.mgr.Summary(), "summary #") {
		t.Errorf("the fold's summary should persist on the Manager, got %q", h.mgr.Summary())
	}

	// What the next turn would send starts cleanly: no orphaned tool result.
	next := h.mgr.Messages()
	if next[0].Role != "system" || !strings.Contains(next[0].Content, "[Conversation summary] summary #") {
		t.Errorf("next turn's prompt should carry the summary:\n%s", next[0].Content)
	}
	if next[1].Role == "tool" {
		t.Error("history must not start with a tool result whose call was folded away")
	}
	if strings.Join(h.events[:2], ",") != "start,done:"+strings.TrimPrefix(h.events[1], "done:") || !strings.HasPrefix(h.events[1], "done:") {
		t.Errorf("progress callbacks = %v", h.events)
	}
}

// TestWithoutCompactionTheSameTurnOverflows shows the test above is
// measuring the compactor and not a turn that would have fit anyway.
func TestWithoutCompactionTheSameTurnOverflows(t *testing.T) {
	h := newCompactHarness(30)
	h.compactor = nil // a nil compactor is the "feature off" path

	if _, err := h.runTurn("do the long job", true); err != nil {
		t.Fatal(err)
	}
	if limit := harnessCtx - harnessResponse - harnessTools; h.model.maxRequest <= limit {
		t.Fatalf("test setup: without compaction the turn should exceed the window (max request %d, limit %d)", h.model.maxRequest, limit)
	}
	if h.model.summaries != 0 {
		t.Error("nil compactor must not summarise")
	}
}

func TestShortTurnIsAppendedUnchanged(t *testing.T) {
	h := newCompactHarness(2)
	newMsgs, err := h.runTurn("quick job", true)
	if err != nil {
		t.Fatal(err)
	}
	if h.model.summaries != 0 || h.compactor.compacted.Load() || len(h.events) != 0 || len(h.archived) != 0 {
		t.Errorf("a turn that fits must not be compacted (summaries=%d events=%v)", h.model.summaries, h.events)
	}
	// user + 2×(assistant call + tool result) + final answer
	if len(h.mgr.History()) != 6 || len(newMsgs) != 5 {
		t.Errorf("history=%d new=%d, want 6 and 5", len(h.mgr.History()), len(newMsgs))
	}
}

// TestCompactedFlagIsPerTurn: after a compacted turn, a short turn must go
// back to plain appending — a stale flag would replace history with the
// short turn's messages.
func TestCompactedFlagIsPerTurn(t *testing.T) {
	h := newCompactHarness(30)
	if _, err := h.runTurn("long job", true); err != nil {
		t.Fatal(err)
	}
	before := len(h.mgr.History())

	h.model.agentReqs, h.model.toolCalls = 0, 0
	if _, err := h.runTurn("and a quick follow-up", true); err != nil {
		t.Fatal(err)
	}
	if h.compactor.compacted.Load() {
		t.Fatal("test setup: the follow-up should not need compaction")
	}
	if got := len(h.mgr.History()); got != before+2 {
		t.Errorf("history went from %d to %d messages, want +2 (question and answer)", before, got)
	}
}

// TestUnpersistedFoldLeavesTheManagerAlone covers the swarm wiring: workers
// share the hook, and their folds must not rewrite the user's conversation.
func TestUnpersistedFoldLeavesTheManagerAlone(t *testing.T) {
	h := newCompactHarness(30)
	if _, err := h.runTurn("worker job", false); err != nil {
		t.Fatal(err)
	}
	if h.model.summaries == 0 {
		t.Fatal("test setup: expected folds")
	}
	if limit := harnessCtx - harnessResponse - harnessTools; h.model.maxRequest > limit {
		t.Errorf("an unpersisted fold must still keep requests under the limit (max %d)", h.model.maxRequest)
	}
	if h.compactor.compacted.Load() || h.mgr.Summary() != "" || len(h.archived) != 0 {
		t.Errorf("Manager was touched: summary=%q archived=%d", h.mgr.Summary(), len(h.archived))
	}
}

func TestSummarisationFailureDoesNotBreakTheTurn(t *testing.T) {
	h := newCompactHarness(8)
	boom := errors.New("summariser down")
	h.compactor.complete = func(context.Context, *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
		return nil, boom
	}
	if _, err := h.runTurn("job", true); err != nil {
		t.Fatalf("the turn should carry on uncompacted, got %v", err)
	}
	if h.compactor.compacted.Load() || len(h.archived) != 0 {
		t.Error("a failed fold must change nothing")
	}
	sawError := false
	for _, e := range h.events {
		sawError = sawError || strings.HasPrefix(e, "error:") && strings.Contains(e, "summariser down")
	}
	if !sawError {
		t.Errorf("the failure should be reported: %v", h.events)
	}
	if len(h.mgr.History()) != 1+8*2+1 {
		t.Errorf("history = %d messages, want the whole turn appended", len(h.mgr.History()))
	}
}

// TestTurnFailingAfterAFoldKeepsTheConversation: once a fold has been
// absorbed, an error later in the turn must not lose what came before it.
func TestTurnFailingAfterAFoldKeepsTheConversation(t *testing.T) {
	h := newCompactHarness(30)
	h.model.failAt = 20

	_, err := h.runTurn("long job", true)
	if err == nil {
		t.Fatal("want the backend error")
	}
	if !h.compactor.compacted.Load() {
		t.Fatal("test setup: a fold should have happened before the failure")
	}
	got := append(toolResultsSeen(h.archived), toolResultsSeen(h.mgr.History())...)
	if len(got) != 19 {
		t.Errorf("%d tool results kept, want all 19 produced before the failure: %v", len(got), got)
	}
}

func TestFinishTurnEdgeCases(t *testing.T) {
	est := chatctx.NewTokenEstimator()
	mgr := chatctx.NewManager(chatctx.Config{CtxSize: 4000}, est)
	mgr.Append(api.Message{Role: "user", Content: "hi"})
	windowed := mgr.Messages()

	var none *midTurnCompactor
	if got := none.finishTurn(mgr, windowed, windowed); got != nil || len(mgr.History()) != 1 {
		t.Error("a result with nothing new must change nothing")
	}
	if none.beforeRequest(true) != nil {
		t.Error("a nil compactor installs no hook")
	}
	none.reset(context.Background()) // must not panic

	c := &midTurnCompactor{mgr: mgr}
	if c.beforeRequest(true) != nil {
		t.Error("no completion function, no hook")
	}
	c.compacted.Store(true)
	if got := c.finishTurn(mgr, windowed, nil); got != nil || len(mgr.History()) != 1 {
		t.Error("a compacted turn that returned no messages must not erase history")
	}
}

// TestRequestsAfterAFoldCarryTheArchiveNote: from the first fold on, every
// request in the turn must tell the model where the folded messages went.
func TestRequestsAfterAFoldCarryTheArchiveNote(t *testing.T) {
	h := newCompactHarness(30)
	h.mgr.SetArchiveNote("[archived] look in the archive")

	var afterFold, withNote int
	inner := h.model.stream
	stream := func(ctx context.Context, req *api.ChatCompletionRequest) (<-chan apiclient.StreamEvent, error) {
		if len(req.Tools) > 0 && h.model.summaries > 0 {
			afterFold++
			if strings.Contains(req.Messages[0].Content, "[archived] look in the archive") {
				withNote++
			}
		}

		return inner(ctx, req)
	}

	h.mgr.Append(api.Message{Role: "user", Content: "long job"})
	windowed := h.mgr.Messages()
	if strings.Contains(windowed[0].Content, "[archived]") {
		t.Fatal("test setup: nothing is archived before the turn, so the note must not be there yet")
	}
	h.compactor.reset(context.Background())
	if _, err := agent.RunStreaming(context.Background(), stream, windowed, agent.StreamingConfig{
		Config:          agent.Config{Tools: h.reg, MaxIterations: 50},
		OnBeforeRequest: h.compactor.beforeRequest(true),
	}); err != nil {
		t.Fatal(err)
	}
	if afterFold == 0 || withNote != afterFold {
		t.Errorf("%d of %d requests after the first fold carried the archive note", withNote, afterFold)
	}
}
