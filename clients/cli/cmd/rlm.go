package cmd

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"

	"github.com/ThatCatDev/tanrenai/client/internal/chatctx"
	"github.com/ThatCatDev/tanrenai/shared/agent"
	"github.com/ThatCatDev/tanrenai/shared/pkg/api"
	"github.com/ThatCatDev/tanrenai/shared/rlm"
)

// rlmToolsBudget is the extra prompt space reserved for the RLM tool
// definitions on top of the regular agent tools budget.
const rlmToolsBudget = 900

// loadContextFileRLM loads a context file for a session. With RLM on, a
// file too large to pin comfortably goes into the RLM store instead of the
// system prompt, so its size is no longer limited by the context window.
// With rt nil (RLM off) it behaves exactly like loadContextFile.
func loadContextFileRLM(mgr *chatctx.Manager, rt *rlm.Runtime, path string) (string, error) {
	if rt == nil {
		return loadContextFile(mgr, path)
	}
	data, err := os.ReadFile(path) // #nosec G304 -- path comes from the user's own --context-file flag
	if err != nil {
		return "", err
	}
	if !rt.ShouldOffload(string(data)) {
		mgr.AddContextFile(path, string(data))

		return fmt.Sprintf("Loaded context file: %s (%d bytes)", path, len(data)), nil
	}
	d, err := rt.LoadFile(path, "")
	if err != nil {
		return "", err
	}

	return fmt.Sprintf("Loaded context file into RLM store: %s → %q (%d bytes, %d lines — outside the context window)",
		path, d.Name, d.Bytes(), d.LineCount()), nil
}

// rlmSystemPrompt returns the system-prompt section for an RLM session,
// including the contexts loaded at startup so the model knows they exist
// without having to call rlm_list first.
func rlmSystemPrompt(rt *rlm.Runtime) string {
	var b strings.Builder
	b.WriteString(rt.SystemPrompt())
	if docs := rt.Store.List(); len(docs) > 0 {
		b.WriteString("\n\nContexts loaded by the user for this session:\n")
		for _, d := range docs {
			b.WriteString("- " + rt.Describe(d) + "\n")
		}
	}

	return strings.TrimRight(b.String(), "\n")
}

// offloadUserInput moves an oversized user message (a huge paste, or a big
// document piped in) into the RLM store and returns the short stub that
// goes into the conversation instead. With rt nil, or for input of normal
// size, it returns input unchanged.
func offloadUserInput(rt *rlm.Runtime, input string) string {
	if rt == nil {
		return input
	}
	stub, moved := rt.MaybeOffload("user-message", "a message the user sent", input)
	if !moved {
		return input
	}

	return "The user sent a message too large for the context window. Treat the stored context as their message and act on it.\n\n" + stub
}

// completeViaStream adapts a streaming completion function to a blocking
// one. Long single requests — an RLM sub-call reading a whole window, or a
// summarisation of half of one — can take longer than the 2-minute timeout
// on the client's non-streaming requests; the streaming path has no such
// limit. stream is called lazily so the caller may assign it after
// construction.
func completeViaStream(stream func() agent.StreamingCompletionFunc) rlm.CompletionFunc {
	return func(ctx context.Context, req *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error) {
		fn := stream()
		if fn == nil {
			return nil, errors.New("no completion backend configured")
		}
		streamReq := *req
		streamReq.Stream = true
		events, err := fn(ctx, &streamReq)
		if err != nil {
			return nil, err
		}
		var content strings.Builder
		var streamErr error
		// Range to the end even after an error so the producer is drained.
		for ev := range events {
			if ev.Err != nil && streamErr == nil {
				streamErr = ev.Err
			}
			if ev.Chunk == nil || streamErr != nil {
				continue
			}
			for _, c := range ev.Chunk.Choices {
				content.WriteString(c.Delta.Content)
			}
		}
		if streamErr != nil {
			return nil, streamErr
		}

		return &api.ChatCompletionResponse{
			Object: "chat.completion",
			Choices: []api.Choice{{
				Message:      api.Message{Role: "assistant", Content: content.String()},
				FinishReason: "stop",
			}},
		}, nil
	}
}
