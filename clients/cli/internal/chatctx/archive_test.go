package chatctx

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/ThatCatDev/tanrenai/shared/pkg/api"
)

func summaryReply(text string) CompletionFunc {
	return func(context.Context, *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
		return &api.ChatCompletionResponse{Choices: []api.Choice{{Message: api.Message{Role: "assistant", Content: text}}}}, nil
	}
}

// filler returns a message of roughly n tokens with a recognisable label.
func filler(role, label string, n int) api.Message {
	return api.Message{Role: role, Content: label + " " + strings.Repeat("word ", n)}
}

func contents(msgs []api.Message) []string {
	out := make([]string, len(msgs))
	for i, m := range msgs {
		out[i] = strings.SplitN(m.Content, " ", 2)[0]
	}

	return out
}

// TestSummarizeArchivesEverythingItDrops is the core guarantee: after
// automatic summarisation, every message is either still in history or was
// handed to the archiver — exactly once, in order.
func TestSummarizeArchivesEverythingItDrops(t *testing.T) {
	m := NewManager(Config{CtxSize: 1000, ResponseBudget: 100}, NewTokenEstimator())
	var archived []api.Message
	m.SetArchiver(func(msgs []api.Message) { archived = append(archived, msgs...) })

	var all []string
	for i := 0; i < 12; i++ {
		label := fmt.Sprintf("m%02d", i)
		all = append(all, label)
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		m.Append(filler(role, label, 120))
	}
	if !m.NeedsSummary() {
		t.Fatal("test setup: history should overflow the window")
	}
	if err := m.Summarize(context.Background(), summaryReply("the gist")); err != nil {
		t.Fatal(err)
	}
	if len(archived) == 0 {
		t.Fatal("nothing was archived")
	}
	got := append(contents(archived), contents(m.History())...)
	if strings.Join(got, ",") != strings.Join(all, ",") {
		t.Errorf("archived+kept = %v\nwant every message once, in order: %v", got, all)
	}
	if m.Summary() != "the gist" {
		t.Errorf("summary = %q", m.Summary())
	}
}

// TestSummarizeArchivesMessagesBeyondTheSummaryCap covers the case where
// more is evicted than the summariser is shown (its input is capped at half
// the window). Those messages never reach the summary, so the archive is
// their only copy.
func TestSummarizeArchivesMessagesBeyondTheSummaryCap(t *testing.T) {
	m := NewManager(Config{CtxSize: 1000, ResponseBudget: 100}, NewTokenEstimator())
	var archived []api.Message
	m.SetArchiver(func(msgs []api.Message) { archived = append(archived, msgs...) })
	for i := 0; i < 40; i++ {
		m.Append(filler("user", fmt.Sprintf("m%02d", i), 120))
	}

	var shown string
	complete := func(_ context.Context, req *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
		shown = req.Messages[len(req.Messages)-1].Content

		return summaryReply("gist")(context.Background(), req)
	}
	if err := m.Summarize(context.Background(), complete); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(shown, "m00 ") {
		t.Fatal("test setup: the oldest message should be outside the summariser's input")
	}
	if len(archived) == 0 || !strings.HasPrefix(archived[0].Content, "m00 ") {
		t.Error("the oldest message was dropped without being summarised — it must still be archived")
	}
	if len(archived)+len(m.History()) != 40 {
		t.Errorf("archived %d + kept %d != 40", len(archived), len(m.History()))
	}
}

func TestSummarizeFailureArchivesNothing(t *testing.T) {
	m := NewManager(Config{CtxSize: 1000, ResponseBudget: 100}, NewTokenEstimator())
	calls := 0
	m.SetArchiver(func([]api.Message) { calls++ })
	for i := 0; i < 12; i++ {
		m.Append(filler("user", fmt.Sprintf("m%02d", i), 120))
	}
	failing := func(context.Context, *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
		return nil, fmt.Errorf("backend down")
	}
	if err := m.Summarize(context.Background(), failing); err == nil {
		t.Fatal("want an error")
	}
	if calls != 0 || len(m.History()) != 12 {
		t.Errorf("a failed summarisation must leave history intact and archive nothing (calls=%d, history=%d)", calls, len(m.History()))
	}
}

func TestSummarizeNowArchivesFoldedMessages(t *testing.T) {
	m := NewManager(Config{CtxSize: 100000, ResponseBudget: 100}, NewTokenEstimator())
	var archived []api.Message
	m.SetArchiver(func(msgs []api.Message) { archived = append(archived, msgs...) })
	for i := 0; i < 10; i++ {
		m.Append(filler("user", fmt.Sprintf("m%02d", i), 10))
	}
	folded, err := m.SummarizeNow(context.Background(), summaryReply("gist"))
	if err != nil {
		t.Fatal(err)
	}
	if folded != 6 || len(archived) != 6 || len(m.History()) != manualKeepHistory {
		t.Errorf("folded=%d archived=%d kept=%d", folded, len(archived), len(m.History()))
	}
	if !strings.HasPrefix(archived[0].Content, "m00 ") || !strings.HasPrefix(archived[5].Content, "m05 ") {
		t.Errorf("archived the wrong messages: %v", contents(archived))
	}
}

func TestAbsorbMidTurnCompactionArchivesFoldedMessages(t *testing.T) {
	m := NewManager(Config{CtxSize: 1000, ResponseBudget: 100}, NewTokenEstimator())
	var archived []api.Message
	m.SetArchiver(func(msgs []api.Message) { archived = append(archived, msgs...) })

	before := []api.Message{{Role: "system", Content: "pinned"}}
	for i := 0; i < 10; i++ {
		before = append(before, filler("user", fmt.Sprintf("m%02d", i), 100))
	}
	rewritten, summary, folded, err := m.CompactInFlight(context.Background(), before, summaryReply("gist"))
	if err != nil || folded == 0 {
		t.Fatalf("test setup: expected a fold (folded=%d err=%v)", folded, err)
	}
	if len(archived) != 0 {
		t.Fatal("CompactInFlight itself must stay pure — swarm workers use it on throwaway contexts")
	}

	if out := m.AbsorbMidTurnCompaction(before, rewritten, summary); len(out) != len(rewritten) || out[0].Content != rewritten[0].Content {
		t.Error("with no archive note set, the slice must come back unchanged")
	}

	kept := m.History()
	if len(archived) == 0 || len(archived)+len(kept) != 10 {
		t.Fatalf("archived %d + kept %d != 10", len(archived), len(kept))
	}
	got := append(contents(archived), contents(kept)...)
	for i, label := range got {
		if label != fmt.Sprintf("m%02d", i) {
			t.Fatalf("archived+kept out of order or duplicated: %v", got)
		}
	}
	for _, a := range archived {
		if a.Role == "system" {
			t.Error("the pinned system block must not be archived")
		}
	}
}

// TestArchiverGetsItsOwnSlice guards against aliasing: the archived
// messages sit directly before the kept ones in the same backing array, so
// an archiver that appends to its argument would overwrite live history if
// it were handed a sub-slice.
func TestArchiverGetsItsOwnSlice(t *testing.T) {
	m := NewManager(Config{CtxSize: 100000, ResponseBudget: 100}, NewTokenEstimator())
	m.SetArchiver(func(msgs []api.Message) {
		_ = append(msgs, api.Message{Role: "user", Content: "CLOBBER"})
	})
	for i := 0; i < 10; i++ {
		m.Append(filler("user", fmt.Sprintf("m%02d", i), 10))
	}
	if _, err := m.SummarizeNow(context.Background(), summaryReply("gist")); err != nil {
		t.Fatal(err)
	}
	if got := contents(m.History()); strings.Join(got, ",") != "m06,m07,m08,m09" {
		t.Errorf("kept history was overwritten through the archiver's slice: %v", got)
	}
}

func TestArchiverCanBeDisabled(t *testing.T) {
	m := NewManager(Config{CtxSize: 100000, ResponseBudget: 100}, NewTokenEstimator())
	calls := 0
	m.SetArchiver(func([]api.Message) { calls++ })
	m.SetArchiver(nil)
	for i := 0; i < 10; i++ {
		m.Append(filler("user", "x", 10))
	}
	if _, err := m.SummarizeNow(context.Background(), summaryReply("gist")); err != nil {
		t.Errorf("summarising with no archiver must still work: %v", err)
	}
	if calls != 0 {
		t.Error("a removed archiver must not be called")
	}
}

// TestArchiveNoteAppearsOnlyAfterArchiving: the note must be absent in a
// fresh session (it would be a lie) and present once turns have gone.
func TestArchiveNoteAppearsOnlyAfterArchiving(t *testing.T) {
	m := NewManager(Config{CtxSize: 1000, ResponseBudget: 100}, NewTokenEstimator())
	m.SetSystemPrompt("you are helpful")
	m.SetArchiver(func([]api.Message) {})
	m.SetArchiveNote("[archived] look in the archive")

	system := func() string {
		msgs := m.Messages()
		if len(msgs) == 0 || msgs[0].Role != "system" {
			return ""
		}

		return msgs[0].Content
	}
	m.Append(filler("user", "m00", 10))
	if strings.Contains(system(), "[archived]") || m.ArchivedCount() != 0 {
		t.Fatal("note shown before anything was archived")
	}
	for i := 1; i < 12; i++ {
		m.Append(filler("user", fmt.Sprintf("m%02d", i), 120))
	}
	if err := m.Summarize(context.Background(), summaryReply("gist")); err != nil {
		t.Fatal(err)
	}
	if m.ArchivedCount() == 0 {
		t.Fatal("test setup: expected archiving")
	}
	sys := system()
	if !strings.Contains(sys, "[archived] look in the archive") {
		t.Errorf("note missing from system prompt after archiving:\n%s", sys)
	}
	if strings.Index(sys, "[archived]") > strings.Index(sys, "[Conversation summary]") {
		t.Error("the note belongs in the pinned block, before the summary section")
	}
}

// TestSummarizeUsesTheSameBudgetAsMessages: with a tools budget (agent
// mode), Summarize used to assume more room than Messages() had, so turns
// fell out of the prompt with no summary and no archive.
func TestSummarizeUsesTheSameBudgetAsMessages(t *testing.T) {
	m := NewManager(Config{CtxSize: 8000, ResponseBudget: 500, ToolsBudget: 5000}, NewTokenEstimator())
	var archived []api.Message
	m.SetArchiver(func(msgs []api.Message) { archived = append(archived, msgs...) })
	m.SetScrolls([]api.Message{filler("system", "scroll", 200)})
	m.SetMemories([]api.Message{filler("system", "memory", 200)})
	for i := 0; i < 8; i++ {
		m.Append(filler("user", fmt.Sprintf("m%02d", i), 400))
	}
	if !m.NeedsSummary() {
		t.Fatal("test setup: history should not fit")
	}
	if err := m.Summarize(context.Background(), summaryReply("gist")); err != nil {
		t.Fatal(err)
	}
	if m.Summary() == "" {
		t.Fatal("Summarize did nothing although NeedsSummary was true")
	}

	// Every message is now either visible to the model or archived.
	visible := 0
	for _, msg := range m.Messages() {
		if msg.Role != "system" {
			visible++
		}
	}
	if visible+len(archived) != 8 {
		t.Errorf("%d visible + %d archived != 8: some turns are neither shown nor archived", visible, len(archived))
	}
	if visible != len(m.History()) {
		t.Errorf("history holds %d messages but only %d are shown", len(m.History()), visible)
	}
}

// TestCompactInFlightWithALargePinnedPrompt: when the pinned block alone
// is over the fold target, CompactInFlight used to conclude that nothing
// could be kept and return without folding — so a turn could never be
// compacted. It must fold everything except the latest exchange.
func TestCompactInFlightWithALargePinnedPrompt(t *testing.T) {
	m := NewManager(Config{CtxSize: 4000, ResponseBudget: 300, ToolsBudget: 200}, NewTokenEstimator())
	pinned := filler("system", "pinned", 1800) // more than 35% of the 3500-token budget
	msgs := []api.Message{pinned, filler("user", "ask", 20)}
	for i := 0; i < 6; i++ {
		msgs = append(msgs,
			api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{ID: fmt.Sprintf("c%d", i), Function: api.ToolCallFunction{Name: "t", Arguments: "{}"}}}},
			api.Message{Role: "tool", ToolCallID: fmt.Sprintf("c%d", i), Content: fmt.Sprintf("out%d ", i) + strings.Repeat("data ", 200)},
		)
	}
	if !m.NeedsMidTurnCompact(msgs) {
		t.Fatal("test setup: should be over the high-water mark")
	}

	rewritten, summary, folded, err := m.CompactInFlight(context.Background(), msgs, summaryReply("gist"))
	if err != nil {
		t.Fatal(err)
	}
	if folded == 0 || summary != "gist" {
		t.Fatalf("nothing was folded (folded=%d) — the turn would grow without bound", folded)
	}
	if m.NeedsMidTurnCompact(rewritten) {
		t.Error("still over the high-water mark after folding")
	}
	// The latest exchange survives intact: the last tool result and the
	// assistant message whose call it answers.
	n := len(rewritten)
	if n != 3 || rewritten[0].Role != "system" ||
		rewritten[1].Role != "assistant" || len(rewritten[1].ToolCalls) != 1 || rewritten[1].ToolCalls[0].ID != "c5" ||
		rewritten[2].Role != "tool" || rewritten[2].ToolCallID != "c5" {
		t.Errorf("want [system, last tool call, its result], got %d messages: %v", n, roles(rewritten))
	}
	if !strings.Contains(rewritten[0].Content, "pinned") || !strings.Contains(rewritten[0].Content, "[Conversation summary] gist") {
		t.Error("the pinned prompt and the new summary must both be in the system block")
	}
}

// TestCompactInFlightNeverSplitsParallelToolResults: an assistant message
// with several tool calls and all of its results stay together.
func TestCompactInFlightNeverSplitsParallelToolResults(t *testing.T) {
	m := NewManager(Config{CtxSize: 4000, ResponseBudget: 300, ToolsBudget: 200}, NewTokenEstimator())
	msgs := []api.Message{filler("system", "pinned", 1800), filler("user", "ask", 600)}
	msgs = append(msgs, api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "a"}, {ID: "b"}, {ID: "c"}}})
	for _, id := range []string{"a", "b", "c"} {
		msgs = append(msgs, api.Message{Role: "tool", ToolCallID: id, Content: id + " " + strings.Repeat("data ", 150)})
	}
	rewritten, _, folded, err := m.CompactInFlight(context.Background(), msgs, summaryReply("gist"))
	if err != nil {
		t.Fatal(err)
	}
	if folded != 1 {
		t.Fatalf("folded = %d, want only the user message", folded)
	}
	if got := strings.Join(roles(rewritten), ","); got != "system,assistant,tool,tool,tool" {
		t.Errorf("roles = %s", got)
	}
}

// TestCompactInFlightSingleExchangeIsLeftAlone: with only one exchange in
// flight there is nothing older to fold.
func TestCompactInFlightSingleExchangeIsLeftAlone(t *testing.T) {
	m := NewManager(Config{CtxSize: 4000, ResponseBudget: 300, ToolsBudget: 200}, NewTokenEstimator())
	msgs := []api.Message{
		filler("system", "pinned", 1800),
		{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "a"}}},
		{Role: "tool", ToolCallID: "a", Content: strings.Repeat("data ", 1500)},
	}
	rewritten, _, folded, err := m.CompactInFlight(context.Background(), msgs, summaryReply("gist"))
	if err != nil || folded != 0 || len(rewritten) != len(msgs) {
		t.Errorf("want a no-op, got folded=%d len=%d err=%v", folded, len(rewritten), err)
	}
}

func roles(msgs []api.Message) []string {
	out := make([]string, len(msgs))
	for i, m := range msgs {
		out[i] = m.Role
	}

	return out
}

// TestAbsorbAddsTheArchiveNoteMidTurn: the first archive of a session can
// happen in the middle of a turn. The in-flight system message predates it,
// so the note has to be added there or the model spends the rest of the
// turn unaware that the folded messages can be looked up.
func TestAbsorbAddsTheArchiveNoteMidTurn(t *testing.T) {
	m := NewManager(Config{CtxSize: 1000, ResponseBudget: 100}, NewTokenEstimator())
	m.SetArchiver(func([]api.Message) {})
	m.SetArchiveNote("[archived] look in the archive")

	fold := func(before []api.Message) []api.Message {
		t.Helper()
		rewritten, summary, folded, err := m.CompactInFlight(context.Background(), before, summaryReply("gist"))
		if err != nil || folded == 0 {
			t.Fatalf("test setup: expected a fold (folded=%d err=%v)", folded, err)
		}
		if strings.Contains(rewritten[0].Content, "[archived]") != strings.Contains(before[0].Content, "[archived]") {
			t.Fatal("CompactInFlight must not add or drop the note itself")
		}

		return m.AbsorbMidTurnCompaction(before, rewritten, summary)
	}

	before := []api.Message{{Role: "system", Content: "pinned prompt"}}
	for i := 0; i < 10; i++ {
		before = append(before, filler("user", fmt.Sprintf("m%02d", i), 100))
	}
	out := fold(before)
	sys := out[0].Content
	if !strings.HasPrefix(sys, "pinned prompt\n\n[archived] look in the archive\n\n[Conversation summary] gist") {
		t.Fatalf("note should sit between the pinned prompt and the summary:\n%q", sys)
	}

	// A second fold later in the same turn: the note survives, once, and
	// is not swallowed into the text handed to the summariser.
	for i := 10; i < 20; i++ {
		out = append(out, filler("user", fmt.Sprintf("m%02d", i), 100))
	}
	var summariserSaw string
	rewritten, summary, folded, err := m.CompactInFlight(context.Background(), out, func(_ context.Context, req *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
		for _, msg := range req.Messages {
			summariserSaw += msg.Content
		}

		return summaryReply("gist two")(context.Background(), req)
	})
	if err != nil || folded == 0 {
		t.Fatalf("second fold failed: folded=%d err=%v", folded, err)
	}
	if strings.Contains(summariserSaw, "[archived]") {
		t.Error("the note leaked into the previous-summary text given to the summariser")
	}
	out = m.AbsorbMidTurnCompaction(out, rewritten, summary)
	if n := strings.Count(out[0].Content, "[archived] look in the archive"); n != 1 {
		t.Errorf("note appears %d times after a second fold, want 1:\n%q", n, out[0].Content)
	}
	if !strings.Contains(out[0].Content, "[Conversation summary] gist two") {
		t.Error("the new summary should have replaced the old one")
	}
}
