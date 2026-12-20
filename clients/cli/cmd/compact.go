package cmd

import (
	"context"
	"sync/atomic"

	"github.com/ThatCatDev/tanrenai/client/internal/chatctx"
	"github.com/ThatCatDev/tanrenai/shared/pkg/api"
)

// midTurnCompactor keeps one agent turn inside the context window. A turn
// with many tool calls can grow past the window on its own, long before the
// between-turn Summarize gets a chance to run; this folds the oldest
// in-flight messages into the summary whenever the next request would cross
// the high-water mark.
//
// It is the TUI/pipe counterpart of rpcServer.maybeCompactInFlight. One
// compactor serves one frontend; call reset at the top of every turn.
type midTurnCompactor struct {
	mgr      *chatctx.Manager
	complete chatctx.CompletionFunc

	// onStart / onDone / onError report progress to the frontend. Any may
	// be nil. They are called from the agent goroutine.
	onStart func()
	onDone  func(folded int, rewritten []api.Message)
	onError func(err error)

	// sync, if set, runs the Manager mutation. The TUI points it at the UI
	// goroutine, which also reads the Manager while a turn is running.
	sync func(f func())

	// ctx is the running turn's context, set by reset. Cancelling the turn
	// cancels an in-progress summarisation too.
	ctx context.Context

	// compacted is true once a fold has been written back to the Manager
	// during the current turn. From then on the agent loop's result slice
	// is no longer "windowed messages + new ones", so the turn must be
	// finished with finishTurn rather than by slicing.
	compacted atomic.Bool
}

// reset starts a new turn: it clears per-turn state and records the turn's
// context. Call it before the agent loop runs.
func (c *midTurnCompactor) reset(ctx context.Context) {
	if c != nil {
		c.ctx = ctx
		c.compacted.Store(false)
	}
}

// beforeRequest returns an agent.StreamingConfig.OnBeforeRequest hook.
//
// persist says whether a fold is written back to the Manager. The main
// agent loop passes true: the new summary must outlive the turn and the
// folded messages go to the archiver. Swarm configs pass false, because the
// same hook also runs inside workers and the verifier, whose message slices
// are throwaway — their folds only need to keep that one sub-agent under
// the limit.
func (c *midTurnCompactor) beforeRequest(persist bool) func([]api.Message) []api.Message {
	if c == nil || c.mgr == nil || c.complete == nil {
		return nil
	}

	return func(msgs []api.Message) []api.Message {
		if !c.mgr.NeedsMidTurnCompact(msgs) {
			return nil
		}
		ctx := c.ctx
		if ctx == nil {
			ctx = context.Background()
		}
		if c.onStart != nil {
			c.onStart()
		}
		rewritten, summary, folded, err := c.mgr.CompactInFlight(ctx, msgs, c.complete)
		if err != nil {
			if c.onError != nil {
				c.onError(err)
			}

			return nil
		}
		if folded == 0 {
			if c.onDone != nil {
				c.onDone(0, msgs)
			}

			return nil
		}
		if persist {
			absorb := func() { rewritten = c.mgr.AbsorbMidTurnCompaction(msgs, rewritten, summary) }
			if c.sync != nil {
				c.sync(absorb)
			} else {
				absorb()
			}
			c.compacted.Store(true)
		}
		if c.onDone != nil {
			c.onDone(folded, rewritten)
		}

		return rewritten
	}
}

// finishTurn writes the outcome of an agent turn into the Manager and
// returns the messages to treat as this turn's output (for display and
// long-term memory).
//
// Normally result extends windowed and the extension is appended. After a
// mid-turn fold the Manager was already rewritten in flight, so result's
// post-system tail simply becomes the history. A nil compactor behaves like
// the normal case, so callers need no special-casing.
func (c *midTurnCompactor) finishTurn(mgr *chatctx.Manager, windowed, result []api.Message) []api.Message {
	if c != nil && c.compacted.Load() {
		tail := historyTailOf(result)
		if len(tail) == 0 {
			// The loop failed without handing its messages back. The
			// Manager still holds what the last fold absorbed; replacing
			// that with nothing would erase the conversation.
			return nil
		}
		mgr.SetHistory(tail)

		return tail
	}
	if len(result) > len(windowed) {
		newMsgs := result[len(windowed):]
		mgr.AppendMany(newMsgs)

		return newMsgs
	}

	return nil
}
