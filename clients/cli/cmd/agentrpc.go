package cmd

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"

	"github.com/spf13/cobra"

	"github.com/ThatCatDev/tanrenai/client/internal/chatctx"
	"github.com/ThatCatDev/tanrenai/shared/agent"
	"github.com/ThatCatDev/tanrenai/shared/apiclient"
	"github.com/ThatCatDev/tanrenai/shared/pkg/api"
	"github.com/ThatCatDev/tanrenai/shared/rlm"
	"github.com/ThatCatDev/tanrenai/shared/scrolls"
	"github.com/ThatCatDev/tanrenai/shared/tools"
)

// AgentRPCProtocolVersion is bumped on any breaking IPC change. The extension
// advertises the version it speaks in `init`; the CLI rejects mismatches.
const AgentRPCProtocolVersion = 1

// ── Inbound message types (extension → CLI) ────────────────────────────

type rpcInitMsg struct {
	Type             string   `json:"type"`
	ProtocolVersion  int      `json:"protocolVersion"`
	Model            string   `json:"model"`
	AgentMode        bool     `json:"agentMode"`
	SwarmMode        bool     `json:"swarmMode"`
	RLMMode          bool     `json:"rlmMode,omitempty"` // optional: same as the CLI's --rlm
	EnableMemory     bool     `json:"enableMemory"`
	EnableScrolls    bool     `json:"enableScrolls"`
	InterceptedTools []string `json:"interceptedTools"`
	WorkspaceRoot    string   `json:"workspaceRoot"`
	MaxIterations    int      `json:"maxIterations"`
	SystemPrompt     string   `json:"systemPrompt"`
}

type rpcUserMessageMsg struct {
	Type    string `json:"type"`
	Content string `json:"content"`
	// Optional per-turn mode override: "chat" | "agent" | "swarm".
	// Empty string = use whatever mode `init` configured.
	Mode string `json:"mode,omitempty"`
	// Optional image attachments. Each entry is a URL — typically a
	// `data:image/<type>;base64,…` data URL emitted by the webview.
	// Sent to the model as multimodal content_parts. Requires the
	// loaded model to be vision-capable.
	Images []string `json:"images,omitempty"`
}

type rpcClearHistoryMsg struct {
	Type string `json:"type"`
}

type rpcToolResultMsg struct {
	Type    string `json:"type"`
	ID      string `json:"id"`
	OK      bool   `json:"ok"`
	Content string `json:"content,omitempty"`
	Error   string `json:"error,omitempty"`
}

type rpcApprovalResponseMsg struct {
	Type   string `json:"type"`
	ID     string `json:"id"`
	Action string `json:"action"` // "allow" | "deny" | "always"
}

// ── Outbound message types (CLI → extension) ───────────────────────────

type rpcReadyMsg struct {
	Type            string    `json:"type"`
	ProtocolVersion int       `json:"protocolVersion"`
	Tools           []rpcTool `json:"tools"`
	Model           string    `json:"model"`
}

type rpcConnectingProgressMsg struct {
	Type    string `json:"type"`
	Level   string `json:"level"` // "info" | "warn"
	Message string `json:"message"`
}

type rpcToolCallStreamingMsg struct {
	Type      string `json:"type"`
	Index     int    `json:"index"`
	Name      string `json:"name"`
	ArgsDelta string `json:"argsDelta"`
}

type rpcHistoryClearedMsg struct {
	Type string `json:"type"`
}

type rpcTool struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Schema      json.RawMessage `json:"schema"`
}

type rpcContentDeltaMsg struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type rpcIterationStartMsg struct {
	Type          string `json:"type"`
	Iteration     int    `json:"iteration"`
	MaxIterations int    `json:"maxIterations"`
}

type rpcToolCallMsg struct {
	Type      string `json:"type"`
	ID        string `json:"id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type rpcToolResultLocalMsg struct {
	Type    string `json:"type"`
	ID      string `json:"id"`
	OK      bool   `json:"ok"`
	Content string `json:"content,omitempty"`
	Error   string `json:"error,omitempty"`
}

type rpcApprovalRequiredMsg struct {
	Type      string `json:"type"`
	ID        string `json:"id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type rpcTurnDoneMsg struct {
	Type   string `json:"type"`
	OK     bool   `json:"ok"`
	Reason string `json:"reason,omitempty"`
}

// ── Swarm events ───────────────────────────────────────────────────────
// Structured events for the swarm orchestrator's lifecycle. Previously
// these were folded into content_delta strings ("[swarm plan d=0] 1. …")
// which left the webview no way to render them as proper UI — the v1
// "swarm sucks" complaint. Each event carries enough state for the
// webview to render a depth-aware plan card with per-step status that
// updates as workers progress.
//
// `depth` is the swarm nesting level (0 = top-level orchestrator;
// children spawn at depth+1). One plan per depth per turn.

type rpcSwarmPlanStep struct {
	Index       int    `json:"index"`
	Description string `json:"description"`
}

type rpcSwarmArchitectMsg struct {
	Type  string `json:"type"`  // "swarm_architect"
	Depth int    `json:"depth"`
	Spec  string `json:"spec"`
}

type rpcSwarmPlanMsg struct {
	Type  string             `json:"type"` // "swarm_plan"
	Depth int                `json:"depth"`
	Steps []rpcSwarmPlanStep `json:"steps"`
}

type rpcSwarmWorkerStartMsg struct {
	Type        string `json:"type"` // "swarm_worker_start"
	Depth       int    `json:"depth"`
	StepIndex   int    `json:"stepIndex"`
	Description string `json:"description"`
}

type rpcSwarmWorkerDoneMsg struct {
	Type      string `json:"type"` // "swarm_worker_done"
	Depth     int    `json:"depth"`
	StepIndex int    `json:"stepIndex"`
	// Status is the agent.StepStatus string form: "done", "error", etc.
	Status string `json:"status"`
	Result string `json:"result,omitempty"`
	Error  string `json:"error,omitempty"`
}

type rpcSwarmVerifyMsg struct {
	Type  string `json:"type"` // "swarm_verify"
	Depth int    `json:"depth"`
}

// rpcTokenRateMsg reports current generation throughput. Emitted live
// during streaming (throttled to one message per ~500ms so the wire
// doesn't fill with redundant updates) and once more on turn end so the
// webview lands on a stable final number. `Tokens` is the count of
// streamed content+reasoning deltas; `Tps` is the rate computed over the
// window between the first and last delta (excludes prompt-eval latency).
type rpcTokenRateMsg struct {
	Type   string  `json:"type"`
	Tokens int     `json:"tokens"`
	Tps    float64 `json:"tps"`
}

type rpcErrorMsg struct {
	Type    string `json:"type"`
	Message string `json:"message"`
	Fatal   bool   `json:"fatal"`
}

// rpcContextUsageMsg reports current prompt-budget usage. Emitted on ready,
// after every turn, and after any input that mutates pinned context (clear
// history, context add/clear, compact). Mirrors chatctx.BudgetInfo.
type rpcContextUsageMsg struct {
	Type         string `json:"type"`
	Total        int    `json:"total"`
	System       int    `json:"system"`
	Scrolls      int    `json:"scrolls"`
	Memory       int    `json:"memory"`
	Summary      int    `json:"summary"`
	History      int    `json:"history"`
	Available    int    `json:"available"`
	HistoryCount int    `json:"historyCount"`
	TotalHistory int    `json:"totalHistory"`
}

// rpcCompactionMsg reports a context-compaction (summarisation) lifecycle
// event. Phase is "start" → "done" | "error". Messages is the number of
// history messages folded into the summary on success.
type rpcCompactionMsg struct {
	Type     string `json:"type"`
	Phase    string `json:"phase"`
	Messages int    `json:"messages,omitempty"`
	Error    string `json:"error,omitempty"`
}

// Reply envelopes for GUI-triggered ops. Each carries the requestId from
// the inbound message so the extension can match the reply back to its
// pending promise.

type rpcContextFilesMsg struct {
	Type      string   `json:"type"`
	RequestID string   `json:"requestId"`
	Files     []string `json:"files"`
}

type rpcMemoryListReplyMsg struct {
	Type      string         `json:"type"`
	RequestID string         `json:"requestId"`
	Entries   []rpcMemoryRow `json:"entries"`
	Total     int            `json:"total"`
}

type rpcMemorySearchReplyMsg struct {
	Type      string             `json:"type"`
	RequestID string             `json:"requestId"`
	Results   []rpcMemorySearchR `json:"results"`
}

type rpcMemoryRow struct {
	ID        string `json:"id"`
	UserMsg   string `json:"userMsg"`
	AssistMsg string `json:"assistMsg"`
	Timestamp string `json:"timestamp"`
}

type rpcMemorySearchR struct {
	Entry         rpcMemoryRow `json:"entry"`
	CombinedScore float32      `json:"combinedScore"`
}

type rpcScrollsListMsg struct {
	Type      string      `json:"type"`
	RequestID string      `json:"requestId"`
	Scrolls   []rpcScroll `json:"scrolls"`
}

type rpcScrollMsg struct {
	Type        string `json:"type"`
	RequestID   string `json:"requestId"`
	Name        string `json:"name"`
	Description string `json:"description"`
	Content     string `json:"content"`
	Source      string `json:"source,omitempty"`
}

type rpcScroll struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	Source      string `json:"source"`
}

// rpcAckMsg is the generic reply for actions that don't return data (clear
// context, forget memory, clear memories, compact-now). OK=false carries
// an Error string.
type rpcAckMsg struct {
	Type      string `json:"type"`
	RequestID string `json:"requestId"`
	Op        string `json:"op"`
	OK        bool   `json:"ok"`
	Error     string `json:"error,omitempty"`
}

// ── Inbound op messages (extension → CLI) ─────────────────────────────

type rpcCompactRequestMsg struct {
	Type      string `json:"type"`
	RequestID string `json:"requestId"`
}

type rpcContextListReqMsg struct {
	Type      string `json:"type"`
	RequestID string `json:"requestId"`
}

type rpcContextAddReqMsg struct {
	Type      string `json:"type"`
	RequestID string `json:"requestId"`
	Path      string `json:"path"`
}

type rpcContextClearReqMsg struct {
	Type      string `json:"type"`
	RequestID string `json:"requestId"`
}

type rpcMemoryListReqMsg struct {
	Type      string `json:"type"`
	RequestID string `json:"requestId"`
	Limit     int    `json:"limit"`
}

type rpcMemorySearchReqMsg struct {
	Type      string `json:"type"`
	RequestID string `json:"requestId"`
	Query     string `json:"query"`
	Limit     int    `json:"limit"`
}

type rpcMemoryForgetReqMsg struct {
	Type      string `json:"type"`
	RequestID string `json:"requestId"`
	ID        string `json:"id"`
}

type rpcMemoryClearReqMsg struct {
	Type      string `json:"type"`
	RequestID string `json:"requestId"`
}

type rpcScrollsListReqMsg struct {
	Type      string `json:"type"`
	RequestID string `json:"requestId"`
}

type rpcScrollsShowReqMsg struct {
	Type      string `json:"type"`
	RequestID string `json:"requestId"`
	Name      string `json:"name"`
}

// ── RPC server ────────────────────────────────────────────────────────

// rpcServer owns stdout writes (serialized) and the pending-tool-call map.
// Inbound messages are routed by the main loop; this type is the writer side
// plus the Tool-execution hand-off used by RPCTool and approval prompts.
type rpcServer struct {
	enc            *json.Encoder
	encMu          sync.Mutex
	pendingTools   sync.Map // id → chan rpcToolResultMsg
	pendingApprove sync.Map // id → chan rpcApprovalResponseMsg
	nextID         atomic.Uint64
	interceptedSet map[string]bool
	permissions    *tools.Permissions

	// genRate tracks generation throughput for the current turn. Reset by
	// resetTokenRate() at the start of each turn; Record()ed by
	// recordRateAndMaybeEmit() on every content/reasoning delta; flushed
	// by flushTokenRate() before turn_done so the webview lands on a
	// final value. Pointer keeps the mutex out of the rpcServer copy
	// (encMu is the only one we want here).
	genRate      *apiclient.TokenRateTracker
	rateMu       sync.Mutex
	lastRateEmit time.Time

	// midTurnCompacted flips true when maybeCompactInFlight has
	// reconciled Manager state during the current turn. runRPCTurn reads
	// it at turn-end to decide whether to use its windowedMsgs-based diff
	// (the normal path) or skip the diff entirely (the post-compaction
	// path — Manager state was already updated mid-flight, the result
	// slice is no longer an extension of the original windowedMsgs).
	// Reset by resetMidTurnCompacted() at the top of each turn.
	midTurnCompacted atomic.Bool
}

// tokenRateThrottle bounds how often token_rate messages go out during
// streaming. 500ms is short enough to feel live and long enough to keep
// the wire from being dominated by rate updates on fast generators.
const tokenRateThrottle = 500 * time.Millisecond

func newRPCServer(out io.Writer, intercepted []string, permissions *tools.Permissions) *rpcServer {
	set := make(map[string]bool, len(intercepted))
	for _, n := range intercepted {
		set[n] = true
	}

	return &rpcServer{
		enc:            json.NewEncoder(out),
		interceptedSet: set,
		permissions:    permissions,
		genRate:        &apiclient.TokenRateTracker{},
	}
}

// resetTokenRate clears the per-turn generation counters. Called at the
// start of runRPCTurn so back-to-back turns don't bleed their rates into
// each other.
func (s *rpcServer) resetTokenRate() {
	s.genRate.Reset()
	s.rateMu.Lock()
	s.lastRateEmit = time.Time{}
	s.rateMu.Unlock()
}

// resetMidTurnCompacted clears the per-turn "compaction reconciled" flag.
// Pair with resetTokenRate at the top of each turn so a prior turn's
// mid-flight fold doesn't make this turn skip its normal diff.
func (s *rpcServer) resetMidTurnCompacted() {
	s.midTurnCompacted.Store(false)
}

// recordRateAndMaybeEmit counts one streamed delta and, if more than
// tokenRateThrottle has elapsed since the last token_rate message, emits
// an updated snapshot. Called from every OnContentDelta and
// OnReasoningDelta hook on the RPC side.
func (s *rpcServer) recordRateAndMaybeEmit() {
	s.genRate.Record()

	s.rateMu.Lock()
	now := time.Now()
	if now.Sub(s.lastRateEmit) < tokenRateThrottle {
		s.rateMu.Unlock()
		return
	}
	s.lastRateEmit = now
	s.rateMu.Unlock()

	tokens, tps := s.genRate.Snapshot()
	if tps <= 0 {
		return
	}
	_ = s.write(rpcTokenRateMsg{Type: "token_rate", Tokens: tokens, Tps: tps})
}

// flushTokenRate emits a final token_rate before turn_done so the webview
// shows a stable final value rather than whatever fell out of the throttle.
// Silent when fewer than two tokens streamed or the window was too short
// to be meaningful (matches the TokenRateTracker contract).
func (s *rpcServer) flushTokenRate() {
	tokens, tps := s.genRate.Snapshot()
	if tps <= 0 {
		return
	}
	_ = s.write(rpcTokenRateMsg{Type: "token_rate", Tokens: tokens, Tps: tps})
}

func (s *rpcServer) write(msg any) error {
	s.encMu.Lock()
	defer s.encMu.Unlock()

	return s.enc.Encode(msg)
}

func (s *rpcServer) writeError(message string, fatal bool) {
	_ = s.write(rpcErrorMsg{Type: "error", Message: message, Fatal: fatal})
}

// emitContextUsage snapshots the current chatctx budget and pushes it to
// the extension. No-op if mgr is nil. Safe to call from any goroutine.
func (s *rpcServer) emitContextUsage(mgr *chatctx.Manager) {
	if mgr == nil {
		return
	}
	b := mgr.Budget()
	_ = s.write(rpcContextUsageMsg{
		Type:         "context_usage",
		Total:        b.Total,
		System:       b.System,
		Scrolls:      b.Scrolls,
		Memory:       b.Memory,
		Summary:      b.Summary,
		History:      b.History,
		Available:    b.Available,
		HistoryCount: b.HistoryCount,
		TotalHistory: b.TotalHistory,
	})
}

// emitLiveContextUsage pushes a mid-turn context_usage snapshot derived from
// the agent loop's in-flight messages slice (rather than the Manager's
// stored history) so the footer percentage tracks real-time growth from
// tool calls and assistant turns. No-op if mgr is nil.
func (s *rpcServer) emitLiveContextUsage(mgr *chatctx.Manager, msgs []api.Message) {
	if mgr == nil {
		return
	}
	b := mgr.LiveBudgetFromMessages(msgs)
	_ = s.write(rpcContextUsageMsg{
		Type:         "context_usage",
		Total:        b.Total,
		System:       b.System,
		Scrolls:      b.Scrolls,
		Memory:       b.Memory,
		Summary:      b.Summary,
		History:      b.History,
		Available:    b.Available,
		HistoryCount: b.HistoryCount,
		TotalHistory: b.TotalHistory,
	})
}

// maybeCompactInFlight is the OnBeforeRequest hook for the in-flight agent
// loop. CompactInFlight itself is pure on the msgs slice (doesn't touch
// Manager state), so this same wiring is safe for any subagent context —
// swarm workers, the verifier, sub-planning at depth — without one
// subagent's fold leaking into another's view.
//
// persistToManager controls whether a successful fold reconciles back to
// the Manager. The main agent path passes true so the new summary
// persists across turns and m.history is replaced with the post-fold tail
// (otherwise the turn-end diff at runRPCTurn would lose mid-fold messages
// or duplicate pre-fold ones). Swarm workers / verifier pass false:
// their msgs are throwaway and the fold's only job is to keep the
// subagent's own next-iteration request under the model's context limit.
func (s *rpcServer) maybeCompactInFlight(ctx context.Context, mgr *chatctx.Manager, complete agent.CompletionFunc, msgs []api.Message, persistToManager bool) []api.Message {
	if mgr == nil || complete == nil {
		return nil
	}
	if !mgr.NeedsMidTurnCompact(msgs) {
		return nil
	}
	_ = s.write(rpcCompactionMsg{Type: "compaction", Phase: "start"})
	rewritten, newSummary, folded, err := mgr.CompactInFlight(ctx, msgs, chatctx.CompletionFunc(complete))
	if err != nil {
		_ = s.write(rpcCompactionMsg{Type: "compaction", Phase: "error", Error: err.Error()})

		return nil
	}
	if folded == 0 {
		_ = s.write(rpcCompactionMsg{Type: "compaction", Phase: "noop"})

		return nil
	}
	if persistToManager {
		rewritten = mgr.AbsorbMidTurnCompaction(msgs, rewritten, newSummary)
		// Mark that this turn has already reconciled the Manager
		// mid-flight, so runRPCTurn skips its windowedMsgs-based diff
		// (which would either drop messages or double-append).
		s.midTurnCompacted.Store(true)
	}
	_ = s.write(rpcCompactionMsg{Type: "compaction", Phase: "done", Messages: folded})
	s.emitLiveContextUsage(mgr, rewritten)

	return rewritten
}

// summariseWithEvents runs a compaction bracketed by compaction events so
// the extension can show a banner + an inline transcript row. `force`
// controls which compaction path runs:
//
//   - force=false (the pre-turn auto-call): gates on NeedsSummary() — if
//     there's nothing pressing against the budget, we emit "noop" and
//     skip the LLM round-trip entirely.
//   - force=true (the manual "Compact now" button): always attempts to
//     fold via SummarizeNow, which keeps the last few messages intact
//     but doesn't require the context to be near its limit. Only emits
//     "noop" when history is too short to fold (≤ manualKeepHistory
//     messages), so clicking the button on a brand-new session still
//     gives an honest "nothing to compact" instead of doing nothing.
func (s *rpcServer) summariseWithEvents(ctx context.Context, mgr *chatctx.Manager, complete agent.CompletionFunc, force bool) error {
	if mgr == nil {
		return nil
	}
	if force {
		_ = s.write(rpcCompactionMsg{Type: "compaction", Phase: "start"})
		folded, err := mgr.SummarizeNow(ctx, chatctx.CompletionFunc(complete))
		if err != nil {
			_ = s.write(rpcCompactionMsg{Type: "compaction", Phase: "error", Error: err.Error()})

			return err
		}
		if folded == 0 {
			_ = s.write(rpcCompactionMsg{Type: "compaction", Phase: "noop"})

			return nil
		}
		_ = s.write(rpcCompactionMsg{Type: "compaction", Phase: "done", Messages: folded})

		return nil
	}
	// Skip the start banner when there's plainly nothing to do — the
	// pre-turn auto-call shouldn't flash a banner that immediately
	// resolves to "noop" on every turn.
	if !mgr.NeedsSummary() {
		_ = s.write(rpcCompactionMsg{Type: "compaction", Phase: "noop"})

		return nil
	}
	before := mgr.Budget().TotalHistory
	_ = s.write(rpcCompactionMsg{Type: "compaction", Phase: "start"})
	if err := mgr.Summarize(ctx, chatctx.CompletionFunc(complete)); err != nil {
		_ = s.write(rpcCompactionMsg{Type: "compaction", Phase: "error", Error: err.Error()})

		return err
	}
	after := mgr.Budget().TotalHistory
	folded := before - after
	if folded < 0 {
		folded = 0
	}
	if folded == 0 {
		// Summarize accepted the precondition but its inner cutoff found
		// nothing — race between NeedsSummary() and the eviction math.
		_ = s.write(rpcCompactionMsg{Type: "compaction", Phase: "noop"})

		return nil
	}
	_ = s.write(rpcCompactionMsg{Type: "compaction", Phase: "done", Messages: folded})

	return nil
}

// RequestTool implements tools.RPCRequester for intercepted tools.
func (s *rpcServer) RequestTool(ctx context.Context, name, arguments string) (*tools.ToolResult, error) {
	id := fmt.Sprintf("rpc_%d", s.nextID.Add(1))
	ch := make(chan rpcToolResultMsg, 1)
	s.pendingTools.Store(id, ch)
	defer s.pendingTools.Delete(id)

	if err := s.write(rpcToolCallMsg{
		Type:      "tool_call_request",
		ID:        id,
		Name:      name,
		Arguments: arguments,
	}); err != nil {
		return nil, fmt.Errorf("rpc: write tool_call_request: %w", err)
	}

	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case res := <-ch:
		if !res.OK {
			return tools.ErrorResult(res.Error), nil
		}

		return &tools.ToolResult{Output: res.Content}, nil
	}
}

func (s *rpcServer) handleToolResult(msg rpcToolResultMsg) {
	if v, ok := s.pendingTools.Load(msg.ID); ok {
		if ch, _ := v.(chan rpcToolResultMsg); ch != nil {
			ch <- msg
		}
	}
}

// requestApproval emits approval_required and blocks on approval_response.
// Skips the prompt entirely when the tool call matches an existing
// allow rule. On "always", persists a rule to .tanrenai/permissions.json
// so the user isn't asked again.
func (s *rpcServer) requestApproval(ctx context.Context, call api.ToolCall) agent.ApprovalAction {
	if s.permissions != nil && s.permissions.IsAllowed(call.Function.Name, call.Function.Arguments) {
		return agent.ApprovalAllow
	}

	id := fmt.Sprintf("appr_%d", s.nextID.Add(1))
	ch := make(chan rpcApprovalResponseMsg, 1)
	s.pendingApprove.Store(id, ch)
	defer s.pendingApprove.Delete(id)

	if err := s.write(rpcApprovalRequiredMsg{
		Type:      "approval_required",
		ID:        id,
		Name:      call.Function.Name,
		Arguments: call.Function.Arguments,
	}); err != nil {
		return agent.ApprovalBlock
	}

	select {
	case <-ctx.Done():
		return agent.ApprovalBlock
	case res := <-ch:
		switch res.Action {
		case "allow":
			return agent.ApprovalAllow
		case "always":
			s.persistAlwaysAllow(call)

			return agent.ApprovalAlwaysAllow
		default:
			return agent.ApprovalBlock
		}
	}
}

// persistAlwaysAllow writes a permission rule to .tanrenai/permissions.json
// so the user isn't asked again for this tool / args combination. Mirrors
// the TUI's logic: scope by argument value where it makes sense (path for
// file tools, command prefix for shell_exec), blanket-allow for
// read-only tools.
func (s *rpcServer) persistAlwaysAllow(call api.ToolCall) {
	if s.permissions == nil {
		return
	}
	name := call.Function.Name
	approvalKey := tools.ApprovalKey(name)
	keyValue := tools.ExtractArg(call.Function.Arguments, approvalKey)

	switch tools.ToolRisk(name) {
	case tools.RiskReadOnly, tools.RiskNetwork:
		// Blanket-allow for low/medium-risk tools.
		_ = s.permissions.AllowTool(name)
	case tools.RiskWrite:
		// Scope to the file path being touched.
		if keyValue != "" {
			_ = s.permissions.AllowToolWithArgs(name, map[string][]string{
				approvalKey: {keyValue},
			})
		} else {
			_ = s.permissions.AllowTool(name)
		}
	case tools.RiskExecute:
		// Scope to the command prefix (e.g. "git *", "npm *").
		if keyValue != "" {
			prefix := tools.CommandPrefix(keyValue)
			_ = s.permissions.AllowToolWithArgs(name, map[string][]string{
				approvalKey: {prefix + " *"},
			})
		} else {
			_ = s.permissions.AllowTool(name)
		}
	}
}

func (s *rpcServer) handleApprovalResponse(msg rpcApprovalResponseMsg) {
	if v, ok := s.pendingApprove.Load(msg.ID); ok {
		if ch, _ := v.(chan rpcApprovalResponseMsg); ch != nil {
			ch <- msg
		}
	}
}

// ── Cobra command ─────────────────────────────────────────────────────

var agentRPCCmd = &cobra.Command{
	Use:   "agent-rpc",
	Short: "Run the agent driven by an external client over JSON-stdio (used by editor extensions)",
	Long: `agent-rpc reads NDJSON messages from stdin and writes NDJSON to stdout,
exposing the agent loop and tools to an external UI such as a VS Code
extension. The first message must be 'init'; the response is 'ready' with the
tool catalogue. See clients/vscode for the consuming extension.`,
	Args: cobra.NoArgs,
	RunE: func(cmd *cobra.Command, args []string) error {
		return runAgentRPC(cmd.Context())
	},
}

func init() {
	rootCmd.AddCommand(agentRPCCmd)
}

// ── Main loop ─────────────────────────────────────────────────────────

func runAgentRPC(ctx context.Context) error {
	// File-only logging — stdout is reserved for NDJSON.
	logFile, logErr := openLogFile()
	if logErr != nil {
		slog.SetDefault(slog.New(slog.NewTextHandler(io.Discard, nil)))
	} else {
		defer logFile.Close()
		slog.SetDefault(slog.New(slog.NewTextHandler(logFile, &slog.HandlerOptions{Level: slog.LevelDebug})))
	}

	dec := json.NewDecoder(os.Stdin)

	// Phase 1: handshake.
	var initRaw json.RawMessage
	if err := dec.Decode(&initRaw); err != nil {
		return fmt.Errorf("agent-rpc: failed to read init: %w", err)
	}
	var init rpcInitMsg
	if err := json.Unmarshal(initRaw, &init); err != nil {
		return fmt.Errorf("agent-rpc: failed to parse init: %w", err)
	}
	if init.Type != "init" {
		return fmt.Errorf("agent-rpc: first message must be 'init', got %q", init.Type)
	}
	if init.ProtocolVersion != AgentRPCProtocolVersion {
		return fmt.Errorf("agent-rpc: protocol version mismatch (extension=%d, cli=%d) — update both", init.ProtocolVersion, AgentRPCProtocolVersion)
	}
	// init.Model may be empty — the hosted platform picks GPU_MODEL and
	// returns the resolved name on /api/load. deps.modelName below carries
	// the resolved name back into the ready handshake.

	// Honour workspaceRoot so relative paths in tool args resolve correctly.
	// `setupSession` will create `.tanrenai/` in the resulting cwd.
	if init.WorkspaceRoot != "" {
		if err := os.Chdir(init.WorkspaceRoot); err != nil {
			return fmt.Errorf("agent-rpc: chdir to workspaceRoot %q: %w", init.WorkspaceRoot, err)
		}
	}

	// Load permissions AFTER chdir so `.tanrenai/permissions.json` is read
	// from the workspace folder, not from wherever the binary was launched.
	permissions := tools.LoadPermissions()
	srv := newRPCServer(os.Stdout, init.InterceptedTools, permissions)

	// Build session deps via the same setup the TUI/pipe use. Route
	// startup progress through IPC so the extension can render it during
	// the "Connecting…" state — and so we don't corrupt stdout (reserved
	// for NDJSON).
	progressLog := &startupLog{emit: func(level, msg string) {
		_ = srv.write(rpcConnectingProgressMsg{
			Type:    "connecting_progress",
			Level:   level,
			Message: msg,
		})
	}}

	p := runParams{
		model:         init.Model,
		systemPrompt:  init.SystemPrompt,
		agentMode:     init.AgentMode || init.SwarmMode || init.RLMMode,
		swarmMode:     init.SwarmMode,
		rlmMode:       init.RLMMode,
		memoryEnabled: init.EnableMemory,
		maxIterations: init.MaxIterations,
		thinking:      true,
		noScrolls:     !init.EnableScrolls,
	}
	deps, err := setupSession(ctx, p, progressLog)
	if err != nil {
		srv.writeError(fmt.Sprintf("setup failed: %v", err), true)

		return err
	}
	if deps.cleanupFn != nil {
		defer deps.cleanupFn()
	}

	// Swap intercepted tools to RPCTool wrappers, preserving description+schema.
	if deps.registry != nil {
		for _, name := range init.InterceptedTools {
			orig := deps.registry.Get(name)
			if orig == nil {
				continue
			}
			rpcT := tools.NewRPCTool(name, orig.Description(), orig.Parameters(), srv)
			deps.registry.Replace(name, rpcT)
		}
	}

	// Send ready with the tool catalogue. Use the model name resolved by
	// setupSession — for hosted sessions init.Model is empty and the real
	// name only lands once /api/load returns the platform-picked GPU_MODEL.
	readyModel := deps.modelName
	if readyModel == "" {
		readyModel = init.Model
	}
	if err := srv.write(buildReadyMsg(deps, readyModel)); err != nil {
		return err
	}

	// First context-usage snapshot so the footer shows a percentage right
	// away — without this the indicator stays blank until the user sends
	// their first turn.
	srv.emitContextUsage(deps.mgr)

	// Phase 2: message loop.
	type turnState struct {
		cancel  context.CancelFunc
		running atomic.Bool
	}
	var turn turnState

	for {
		var raw json.RawMessage
		if err := dec.Decode(&raw); err != nil {
			if errors.Is(err, io.EOF) {
				return nil
			}

			return err
		}
		var env struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal(raw, &env); err != nil {
			srv.writeError(fmt.Sprintf("malformed message: %v", err), false)

			continue
		}

		switch env.Type {
		case "user_message":
			if turn.running.Load() {
				srv.writeError("a turn is already in progress", false)

				continue
			}
			var msg rpcUserMessageMsg
			if err := json.Unmarshal(raw, &msg); err != nil {
				srv.writeError(fmt.Sprintf("invalid user_message: %v", err), false)

				continue
			}
			// Apply per-turn mode override, if any. The dispatcher reads
			// deps.agentMode/swarmMode at the top of runRPCTurn so flipping
			// these here takes effect immediately.
			applyTurnMode(deps, msg.Mode)
			turnCtx, cancel := context.WithCancel(ctx)
			turn.cancel = cancel
			turn.running.Store(true)
			images := msg.Images
			go func(input string, imgs []string) {
				defer turn.running.Store(false)
				defer cancel()
				runRPCTurn(turnCtx, deps, srv, input, imgs)
			}(msg.Content, images)

		case "clear_history":
			if deps.mgr != nil {
				deps.mgr.Clear()
			}
			_ = srv.write(rpcHistoryClearedMsg{Type: "history_cleared"})
			srv.emitContextUsage(deps.mgr)

		case "tool_result":
			var msg rpcToolResultMsg
			if err := json.Unmarshal(raw, &msg); err != nil {
				srv.writeError(fmt.Sprintf("invalid tool_result: %v", err), false)

				continue
			}
			srv.handleToolResult(msg)

		case "approval_response":
			var msg rpcApprovalResponseMsg
			if err := json.Unmarshal(raw, &msg); err != nil {
				srv.writeError(fmt.Sprintf("invalid approval_response: %v", err), false)

				continue
			}
			srv.handleApprovalResponse(msg)

		case "cancel":
			if turn.cancel != nil {
				turn.cancel()
			}

		case "shutdown":
			if turn.cancel != nil {
				turn.cancel()
			}

			return nil

		case "compact_request":
			var msg rpcCompactRequestMsg
			if err := json.Unmarshal(raw, &msg); err != nil {
				srv.writeError(fmt.Sprintf("invalid compact_request: %v", err), false)

				continue
			}
			go handleCompactRequest(ctx, srv, deps, msg)

		case "context_list":
			var msg rpcContextListReqMsg
			_ = json.Unmarshal(raw, &msg)
			handleContextList(srv, deps, msg)

		case "context_add":
			var msg rpcContextAddReqMsg
			if err := json.Unmarshal(raw, &msg); err != nil {
				srv.writeError(fmt.Sprintf("invalid context_add: %v", err), false)

				continue
			}
			handleContextAdd(srv, deps, msg)

		case "context_clear":
			var msg rpcContextClearReqMsg
			_ = json.Unmarshal(raw, &msg)
			handleContextClear(srv, deps, msg)

		case "memory_list":
			var msg rpcMemoryListReqMsg
			_ = json.Unmarshal(raw, &msg)
			go handleMemoryList(ctx, srv, deps, msg)

		case "memory_search":
			var msg rpcMemorySearchReqMsg
			if err := json.Unmarshal(raw, &msg); err != nil {
				srv.writeError(fmt.Sprintf("invalid memory_search: %v", err), false)

				continue
			}
			go handleMemorySearch(ctx, srv, deps, msg)

		case "memory_forget":
			var msg rpcMemoryForgetReqMsg
			if err := json.Unmarshal(raw, &msg); err != nil {
				srv.writeError(fmt.Sprintf("invalid memory_forget: %v", err), false)

				continue
			}
			go handleMemoryForget(ctx, srv, deps, msg)

		case "memory_clear":
			var msg rpcMemoryClearReqMsg
			_ = json.Unmarshal(raw, &msg)
			go handleMemoryClear(ctx, srv, deps, msg)

		case "scrolls_list":
			var msg rpcScrollsListReqMsg
			_ = json.Unmarshal(raw, &msg)
			handleScrollsList(srv, deps, msg)

		case "scrolls_show":
			var msg rpcScrollsShowReqMsg
			if err := json.Unmarshal(raw, &msg); err != nil {
				srv.writeError(fmt.Sprintf("invalid scrolls_show: %v", err), false)

				continue
			}
			handleScrollsShow(srv, deps, msg)

		default:
			srv.writeError(fmt.Sprintf("unknown message type %q", env.Type), false)
		}
	}
}

// applyTurnMode mutates deps.agentMode/swarmMode based on the optional
// per-turn override carried in user_message. Empty mode = no change.
func applyTurnMode(deps *sessionDeps, mode string) {
	switch mode {
	case "":
		return
	case "chat":
		deps.agentMode = false
		deps.swarmMode = false
	case "agent":
		deps.agentMode = true
		deps.swarmMode = false
	case "swarm":
		deps.agentMode = true
		deps.swarmMode = true
	}
}

// buildReadyMsg builds the handshake response advertising every tool the
// agent has access to (with its JSON schema).
func buildReadyMsg(deps *sessionDeps, model string) rpcReadyMsg {
	out := rpcReadyMsg{
		Type:            "ready",
		ProtocolVersion: AgentRPCProtocolVersion,
		Model:           model,
	}
	if deps.registry == nil {
		return out
	}
	for _, t := range deps.registry.APITools() {
		out.Tools = append(out.Tools, rpcTool{
			Name:        t.Function.Name,
			Description: t.Function.Description,
			Schema:      t.Function.Parameters,
		})
	}

	return out
}

// runRPCTurn runs a single turn: scrolls + memory + agent loop, emitting
// IPC events as the turn progresses. Errors are reported via turn_done.
// `images` is a list of data: or http(s) URLs to attach to the user message
// as multimodal content (vision-capable models only).
func runRPCTurn(ctx context.Context, deps *sessionDeps, srv *rpcServer, input string, images []string) {
	srv.resetTokenRate()
	srv.resetMidTurnCompacted()
	defer srv.flushTokenRate()

	if len(images) > 0 {
		deps.mgr.Append(api.NewMultimodalMessage("user", input, images))
	} else {
		// Only move a large message out of the prompt when this turn has
		// tools: a chat-mode turn (per-turn override) could not read it back.
		rt := deps.rlm
		if !deps.agentMode {
			rt = nil
		}
		deps.mgr.Append(api.Message{Role: "user", Content: offloadUserInput(rt, input)})
	}

	if deps.scrollsEnabled {
		matched := scrolls.Match(deps.allScrolls, input, 3)
		if len(matched) > 0 {
			var scrollMsgs []api.Message
			for _, s := range matched {
				content := fmt.Sprintf("[Scroll: %s]\n%s", s.Name, s.Content)
				scrollMsgs = append(scrollMsgs, api.Message{Role: "system", Content: content})
			}
			deps.mgr.SetScrolls(scrollMsgs)
		} else {
			deps.mgr.ClearScrolls()
		}
	}

	if deps.memoryEnabled {
		if results, err := deps.client.MemorySearch(ctx, input, 3); err == nil && len(results.Results) > 0 {
			var memMsgs []api.Message
			for _, r := range results.Results {
				userMsg := truncate(r.Entry.UserMsg, 200)
				assistMsg := truncate(r.Entry.AssistMsg, 500)
				memContent := fmt.Sprintf("[Memory from %s] User asked: %s\nAssistant replied: %s",
					r.Entry.Timestamp.Format("2006-01-02"), userMsg, assistMsg)
				memMsgs = append(memMsgs, api.Message{Role: "system", Content: memContent})
			}
			deps.mgr.SetMemories(memMsgs)
		} else {
			deps.mgr.ClearMemories()
		}
	}

	if deps.mgr.NeedsSummary() {
		_ = srv.summariseWithEvents(ctx, deps.mgr, deps.completeFn, false)
	}

	windowedMsgs := deps.mgr.Messages()

	var result []api.Message
	var err error
	switch {
	case !deps.agentMode:
		// Plain streaming chat — no agent, no tools.
		result, err = runRPCSimpleTurn(ctx, deps, srv, windowedMsgs)
	case deps.swarmMode:
		cfg := buildRPCSwarmConfig(ctx, deps, srv)
		result, err = agent.RunSwarm(ctx, deps.streamFn, windowedMsgs, cfg)
	default:
		cfg := buildRPCAgentConfig(ctx, deps, srv)
		result, err = agent.RunPlannedStreaming(ctx, deps.streamFn, windowedMsgs, cfg)
	}

	if err != nil {
		_ = srv.write(rpcTurnDoneMsg{Type: "turn_done", OK: false, Reason: err.Error()})
		srv.emitContextUsage(deps.mgr)

		return
	}

	if srv.midTurnCompacted.Load() {
		// Mid-turn compaction reconciled the Manager mid-flight, so the
		// post-windowedMsgs diff doesn't represent "new messages this
		// turn" anymore — the result slice is the new authoritative
		// history. Replace m.history with the post-system tail and let
		// persistRPCMemory pick the latest exchange out of it.
		tail := historyTailOf(result)
		deps.mgr.SetHistory(tail)
		persistRPCMemory(ctx, deps, tail)
	} else if len(result) > len(windowedMsgs) {
		newMsgs := result[len(windowedMsgs):]
		deps.mgr.AppendMany(newMsgs)
		persistRPCMemory(ctx, deps, newMsgs)
	}

	_ = srv.write(rpcTurnDoneMsg{Type: "turn_done", OK: true})
	srv.emitContextUsage(deps.mgr)
}

// historyTailOf returns the post-system-block portion of an agent-loop
// result slice. Used at turn-end after a mid-flight compaction has
// reconciled Manager state — the rewritten slice's tail is the new
// authoritative history.
func historyTailOf(msgs []api.Message) []api.Message {
	start := 0
	for start < len(msgs) && msgs[start].Role == "system" {
		start++
	}
	tail := make([]api.Message, len(msgs)-start)
	copy(tail, msgs[start:])

	return tail
}

// runRPCSimpleTurn is the non-agent path: one streaming completion, content
// goes out as content_delta events.
func runRPCSimpleTurn(ctx context.Context, deps *sessionDeps, srv *rpcServer, messages []api.Message) ([]api.Message, error) {
	req := &api.ChatCompletionRequest{
		Model:    deps.modelName,
		Messages: messages,
		Stream:   true,
	}
	events, err := deps.client.StreamCompletion(ctx, req)
	if err != nil {
		return messages, err
	}

	content, err := streamSimpleChat(events, chatStreamHooks{
		OnContentDelta: func(delta string) {
			srv.recordRateAndMaybeEmit()
			_ = srv.write(rpcContentDeltaMsg{Type: "content_delta", Text: delta})
		},
	})
	if err != nil {
		return messages, err
	}

	if content != "" {
		return append(messages, api.Message{Role: "assistant", Content: content}), nil
	}

	return messages, nil
}

// buildRPCAgentConfig wires the streaming agent's hooks to IPC events.
// Mirror of buildPipeAgentConfig but emitting NDJSON instead of stderr lines.
// ctx is the per-turn context — used by hooks that may need to fire
// downstream completion requests (mid-turn compaction) so they cancel
// when the user aborts the turn.
func buildRPCAgentConfig(ctx context.Context, deps *sessionDeps, srv *rpcServer) agent.PlanAgentConfig {
	return agent.PlanAgentConfig{
		StreamingConfig: agent.StreamingConfig{
			Config: agent.Config{
				MaxIterations:     deps.maxIterations,
				MaxResponseTokens: deps.maxTokens,
				EnableThinking:    deps.enableThinking,
				Tools:             deps.registry,
				Hooks: agent.Hooks{
					OnToolCall: func(call api.ToolCall) {
						// For intercepted tools, RPCTool emits tool_call_request
						// itself — skip the informational tool_call to avoid
						// duplicate events.
						if srv.interceptedSet[call.Function.Name] {
							return
						}
						_ = srv.write(rpcToolCallMsg{
							Type:      "tool_call",
							ID:        call.ID,
							Name:      call.Function.Name,
							Arguments: call.Function.Arguments,
						})
					},
					OnToolResult: func(call api.ToolCall, result *tools.ToolResult) {
						if srv.interceptedSet[call.Function.Name] {
							return
						}
						_ = srv.write(rpcToolResultLocalMsg{
							Type:    "tool_result_local",
							ID:      call.ID,
							OK:      !result.IsError,
							Content: result.Output,
						})
					},
					OnToolApproval: func(call api.ToolCall) agent.ApprovalAction {
						return srv.requestApproval(context.Background(), call)
					},
					OnAssistantMessage: func(content string) {},
				},
			},
			OnIterationStart: func(iteration, maxIter int, msgs []api.Message) {
				_ = srv.write(rpcIterationStartMsg{
					Type:          "iteration_start",
					Iteration:     iteration + 1,
					MaxIterations: maxIter,
				})
				// Push a live budget snapshot so the footer percentage
				// tracks growth from tool results during the turn instead
				// of staying frozen at the pre-turn value.
				srv.emitLiveContextUsage(deps.mgr, msgs)
			},
			OnBeforeRequest: func(msgs []api.Message) []api.Message {
				// Main agent path: persist the fold's new summary onto
				// the Manager so it survives across turns.
				return srv.maybeCompactInFlight(ctx, deps.mgr, deps.completeFn, msgs, true)
			},
			OnContentDelta: func(delta string) {
				srv.recordRateAndMaybeEmit()
				_ = srv.write(rpcContentDeltaMsg{Type: "content_delta", Text: delta})
			},
			OnReasoningDelta: func(delta string) {
				srv.recordRateAndMaybeEmit()
				_ = srv.write(rpcContentDeltaMsg{Type: "reasoning_delta", Text: delta})
			},
			OnToolCallDelta: func(idx int, name, argsDelta string) {
				_ = srv.write(rpcToolCallStreamingMsg{
					Type:      "tool_call_streaming",
					Index:     idx,
					Name:      name,
					ArgsDelta: argsDelta,
				})
			},
		},
	}
}

// buildRPCSwarmConfig is the swarm equivalent. Swarm-specific events
// (architect spec, plan, worker start/done, verify) get their own
// typed messages so the webview can render a structured activity card
// per depth with per-step status that updates as workers progress —
// replaces the v1 approach of folding everything into content_delta
// strings, which left no rendering hook on the UI side. ctx is the
// per-turn context, threaded through for the same reason as in
// buildRPCAgentConfig.
func buildRPCSwarmConfig(ctx context.Context, deps *sessionDeps, srv *rpcServer) agent.SwarmConfig {
	var workerTools *tools.Registry
	if deps.registry != nil {
		workerTools = deps.registry.Subset(
			"file_read", "file_write", "patch_file",
			"list_dir", "grep_search", "shell_exec",
			// RLM tools — present only when --rlm is on (Subset skips unknown names).
			rlm.ToolList, rlm.ToolPeek, rlm.ToolGrep, rlm.ToolQuery, rlm.ToolLoad,
		)
	}

	return agent.SwarmConfig{
		StreamingConfig: agent.StreamingConfig{
			Config: agent.Config{
				MaxIterations:     deps.maxIterations,
				MaxResponseTokens: deps.maxTokens,
				EnableThinking:    deps.enableThinking,
				Tools:             deps.registry,
				Hooks: agent.Hooks{
					OnToolCall: func(call api.ToolCall) {
						if srv.interceptedSet[call.Function.Name] {
							return
						}
						_ = srv.write(rpcToolCallMsg{
							Type:      "tool_call",
							ID:        call.ID,
							Name:      call.Function.Name,
							Arguments: call.Function.Arguments,
						})
					},
					OnToolResult: func(call api.ToolCall, result *tools.ToolResult) {
						if srv.interceptedSet[call.Function.Name] {
							return
						}
						_ = srv.write(rpcToolResultLocalMsg{
							Type:    "tool_result_local",
							ID:      call.ID,
							OK:      !result.IsError,
							Content: result.Output,
						})
					},
					OnToolApproval: func(call api.ToolCall) agent.ApprovalAction {
						return srv.requestApproval(context.Background(), call)
					},
					OnAssistantMessage: func(content string) {},
				},
			},
			OnIterationStart: func(iteration, maxIter int, msgs []api.Message) {
				_ = srv.write(rpcIterationStartMsg{
					Type:          "iteration_start",
					Iteration:     iteration + 1,
					MaxIterations: maxIter,
				})
				srv.emitLiveContextUsage(deps.mgr, msgs)
			},
			OnBeforeRequest: func(msgs []api.Message) []api.Message {
				// Swarm path: this hook fires inside every subagent —
				// the orchestrator's degrade-to-RunStreaming branches,
				// per-step workers, sub-planned children, and the
				// verifier — each with their own msgs slice. Fold the
				// subagent's own context only; do NOT persist back to
				// the Manager. Each subagent's preamble (and any
				// transient summary it accumulated) evaporates when its
				// msgs are discarded, which keeps each subagent's
				// compaction isolated from every other.
				return srv.maybeCompactInFlight(ctx, deps.mgr, deps.completeFn, msgs, false)
			},
			OnContentDelta: func(delta string) {
				srv.recordRateAndMaybeEmit()
				_ = srv.write(rpcContentDeltaMsg{Type: "content_delta", Text: delta})
			},
			OnReasoningDelta: func(delta string) {
				srv.recordRateAndMaybeEmit()
				_ = srv.write(rpcContentDeltaMsg{Type: "reasoning_delta", Text: delta})
			},
			OnToolCallDelta: func(idx int, name, argsDelta string) {
				_ = srv.write(rpcToolCallStreamingMsg{
					Type:      "tool_call_streaming",
					Index:     idx,
					Name:      name,
					ArgsDelta: argsDelta,
				})
			},
		},
		WorkerTools:   workerTools,
		ArchitectFile: filepath.Join(".tanrenai", "architect.md"),
		OnArchitectSpec: func(depth int, spec string) {
			_ = srv.write(rpcSwarmArchitectMsg{
				Type:  "swarm_architect",
				Depth: depth,
				Spec:  spec,
			})
		},
		OnPlanGenerated: func(depth int, plan *agent.Plan) {
			steps := make([]rpcSwarmPlanStep, len(plan.Steps))
			for i, s := range plan.Steps {
				steps[i] = rpcSwarmPlanStep{Index: s.Index, Description: s.Description}
			}
			_ = srv.write(rpcSwarmPlanMsg{
				Type:  "swarm_plan",
				Depth: depth,
				Steps: steps,
			})
		},
		OnWorkerStart: func(depth, _ int, step *agent.PlanStep) {
			_ = srv.write(rpcSwarmWorkerStartMsg{
				Type:        "swarm_worker_start",
				Depth:       depth,
				StepIndex:   step.Index,
				Description: step.Description,
			})
		},
		OnWorkerDone: func(depth, _ int, step *agent.PlanStep) {
			_ = srv.write(rpcSwarmWorkerDoneMsg{
				Type:      "swarm_worker_done",
				Depth:     depth,
				StepIndex: step.Index,
				Status:    step.Status.String(),
				Result:    step.Result,
				Error:     step.Error,
			})
		},
		OnVerifyStart: func() {
			// Verify runs at depth 0 (top-level orchestrator double-checks
			// the worker outputs); the agent doesn't pass depth here so
			// we encode that assumption in the message.
			_ = srv.write(rpcSwarmVerifyMsg{Type: "swarm_verify", Depth: 0})
		},
	}
}

// persistRPCMemory mirrors persistPipeMemory.
func persistRPCMemory(ctx context.Context, deps *sessionDeps, newMsgs []api.Message) {
	if !deps.memoryEnabled {
		return
	}

	var assistContent string
	for _, msg := range newMsgs {
		if msg.Role == "assistant" && msg.Content != "" {
			if assistContent != "" {
				assistContent += "\n"
			}
			assistContent += msg.Content
		}
	}
	if len(assistContent) > 2000 {
		assistContent = assistContent[:2000]
	}

	var userInput string
	for i := len(newMsgs) - 1; i >= 0; i-- {
		if newMsgs[i].Role == "user" {
			userInput = newMsgs[i].Content

			break
		}
	}

	if assistContent == "" || userInput == "" {
		return
	}

	storeCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	if _, err := deps.client.MemoryStore(storeCtx, userInput, assistContent); err != nil {
		slog.Error("agent-rpc: failed to store memory", "error", err)
	}
}

// ── GUI op handlers ───────────────────────────────────────────────────
// Synchronous request/reply ops triggered by the VS Code Footer menu.
// Each replies with a typed message that carries the same requestId so
// the extension can resolve the right pending promise.

func handleCompactRequest(ctx context.Context, srv *rpcServer, deps *sessionDeps, msg rpcCompactRequestMsg) {
	if deps.mgr == nil || deps.completeFn == nil {
		_ = srv.write(rpcAckMsg{Type: "ack", RequestID: msg.RequestID, Op: "compact", OK: false, Error: "compaction unavailable"})

		return
	}
	if err := srv.summariseWithEvents(ctx, deps.mgr, deps.completeFn, true); err != nil {
		_ = srv.write(rpcAckMsg{Type: "ack", RequestID: msg.RequestID, Op: "compact", OK: false, Error: err.Error()})

		return
	}
	_ = srv.write(rpcAckMsg{Type: "ack", RequestID: msg.RequestID, Op: "compact", OK: true})
	srv.emitContextUsage(deps.mgr)
}

func handleContextList(srv *rpcServer, deps *sessionDeps, msg rpcContextListReqMsg) {
	files := []string{}
	if deps.mgr != nil {
		files = deps.mgr.ContextFiles()
	}
	_ = srv.write(rpcContextFilesMsg{Type: "context_files", RequestID: msg.RequestID, Files: files})
}

func handleContextAdd(srv *rpcServer, deps *sessionDeps, msg rpcContextAddReqMsg) {
	if deps.mgr == nil {
		_ = srv.write(rpcAckMsg{Type: "ack", RequestID: msg.RequestID, Op: "context_add", OK: false, Error: "context manager unavailable"})

		return
	}
	if _, err := loadContextFileRLM(deps.mgr, deps.rlm, msg.Path); err != nil {
		_ = srv.write(rpcAckMsg{Type: "ack", RequestID: msg.RequestID, Op: "context_add", OK: false, Error: err.Error()})

		return
	}
	_ = srv.write(rpcAckMsg{Type: "ack", RequestID: msg.RequestID, Op: "context_add", OK: true})
	srv.emitContextUsage(deps.mgr)
}

func handleContextClear(srv *rpcServer, deps *sessionDeps, msg rpcContextClearReqMsg) {
	if deps.mgr != nil {
		deps.mgr.ClearContextFiles()
	}
	_ = srv.write(rpcAckMsg{Type: "ack", RequestID: msg.RequestID, Op: "context_clear", OK: true})
	srv.emitContextUsage(deps.mgr)
}

func handleMemoryList(ctx context.Context, srv *rpcServer, deps *sessionDeps, msg rpcMemoryListReqMsg) {
	if !deps.memoryEnabled || deps.client == nil {
		_ = srv.write(rpcMemoryListReplyMsg{Type: "memory_list_reply", RequestID: msg.RequestID, Entries: []rpcMemoryRow{}})

		return
	}
	limit := msg.Limit
	if limit <= 0 {
		limit = 20
	}
	reqCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	resp, err := deps.client.MemoryList(reqCtx, limit)
	if err != nil {
		_ = srv.write(rpcAckMsg{Type: "ack", RequestID: msg.RequestID, Op: "memory_list", OK: false, Error: err.Error()})

		return
	}
	rows := make([]rpcMemoryRow, 0, len(resp.Entries))
	for _, e := range resp.Entries {
		rows = append(rows, rpcMemoryRow{
			ID:        e.ID,
			UserMsg:   e.UserMsg,
			AssistMsg: e.AssistMsg,
			Timestamp: e.Timestamp.Format(time.RFC3339),
		})
	}
	_ = srv.write(rpcMemoryListReplyMsg{Type: "memory_list_reply", RequestID: msg.RequestID, Entries: rows, Total: resp.Total})
}

func handleMemorySearch(ctx context.Context, srv *rpcServer, deps *sessionDeps, msg rpcMemorySearchReqMsg) {
	if !deps.memoryEnabled || deps.client == nil {
		_ = srv.write(rpcMemorySearchReplyMsg{Type: "memory_search_reply", RequestID: msg.RequestID, Results: []rpcMemorySearchR{}})

		return
	}
	limit := msg.Limit
	if limit <= 0 {
		limit = 5
	}
	reqCtx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	resp, err := deps.client.MemorySearch(reqCtx, msg.Query, limit)
	if err != nil {
		_ = srv.write(rpcAckMsg{Type: "ack", RequestID: msg.RequestID, Op: "memory_search", OK: false, Error: err.Error()})

		return
	}
	results := make([]rpcMemorySearchR, 0, len(resp.Results))
	for _, r := range resp.Results {
		results = append(results, rpcMemorySearchR{
			Entry: rpcMemoryRow{
				ID:        r.Entry.ID,
				UserMsg:   r.Entry.UserMsg,
				AssistMsg: r.Entry.AssistMsg,
				Timestamp: r.Entry.Timestamp.Format(time.RFC3339),
			},
			CombinedScore: r.CombinedScore,
		})
	}
	_ = srv.write(rpcMemorySearchReplyMsg{Type: "memory_search_reply", RequestID: msg.RequestID, Results: results})
}

func handleMemoryForget(ctx context.Context, srv *rpcServer, deps *sessionDeps, msg rpcMemoryForgetReqMsg) {
	if !deps.memoryEnabled || deps.client == nil {
		_ = srv.write(rpcAckMsg{Type: "ack", RequestID: msg.RequestID, Op: "memory_forget", OK: false, Error: "memory disabled"})

		return
	}
	reqCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	if err := deps.client.MemoryDelete(reqCtx, msg.ID); err != nil {
		_ = srv.write(rpcAckMsg{Type: "ack", RequestID: msg.RequestID, Op: "memory_forget", OK: false, Error: err.Error()})

		return
	}
	_ = srv.write(rpcAckMsg{Type: "ack", RequestID: msg.RequestID, Op: "memory_forget", OK: true})
}

func handleMemoryClear(ctx context.Context, srv *rpcServer, deps *sessionDeps, msg rpcMemoryClearReqMsg) {
	if !deps.memoryEnabled || deps.client == nil {
		_ = srv.write(rpcAckMsg{Type: "ack", RequestID: msg.RequestID, Op: "memory_clear", OK: false, Error: "memory disabled"})

		return
	}
	reqCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	if err := deps.client.MemoryClear(reqCtx); err != nil {
		_ = srv.write(rpcAckMsg{Type: "ack", RequestID: msg.RequestID, Op: "memory_clear", OK: false, Error: err.Error()})

		return
	}
	_ = srv.write(rpcAckMsg{Type: "ack", RequestID: msg.RequestID, Op: "memory_clear", OK: true})
}

func handleScrollsList(srv *rpcServer, deps *sessionDeps, msg rpcScrollsListReqMsg) {
	out := make([]rpcScroll, 0, len(deps.allScrolls))
	for _, s := range deps.allScrolls {
		out = append(out, rpcScroll{
			Name:        s.Name,
			Description: s.Description,
			Source:      s.Source,
		})
	}
	_ = srv.write(rpcScrollsListMsg{Type: "scrolls_list_reply", RequestID: msg.RequestID, Scrolls: out})
}

func handleScrollsShow(srv *rpcServer, deps *sessionDeps, msg rpcScrollsShowReqMsg) {
	for _, s := range deps.allScrolls {
		if s.Name == msg.Name {
			_ = srv.write(rpcScrollMsg{
				Type:        "scroll_reply",
				RequestID:   msg.RequestID,
				Name:        s.Name,
				Description: s.Description,
				Content:     s.Content,
				Source:      s.Source,
			})

			return
		}
	}
	_ = srv.write(rpcAckMsg{Type: "ack", RequestID: msg.RequestID, Op: "scrolls_show", OK: false, Error: fmt.Sprintf("scroll %q not found", msg.Name)})
}
