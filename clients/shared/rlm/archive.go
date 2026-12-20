package rlm

import (
	"fmt"
	"strings"

	"github.com/ThatCatDev/tanrenai/shared/pkg/api"
)

// ConversationContext is the handle of the context that accumulates the
// full text of conversation turns once they have been compacted out of the
// prompt.
const ConversationContext = "conversation"

// ConversationNote is pinned into the prompt once turns have been archived.
// It sits where the loss happens: the system prompt explains the mechanism
// up front, but a model that simply cannot see an earlier turn tends to
// conclude it never existed.
const ConversationNote = `[Earlier conversation archived] Older turns of this conversation are no longer shown here. Their full text is stored in the RLM context "conversation". If the user refers to something you cannot see above, or you need a detail the summary lacks, it is there: search it with rlm_grep (or ask rlm_query) BEFORE saying you don't have it and before looking anywhere else.`

const conversationSource = "earlier turns of this conversation, archived in full when they were compacted out of the prompt"

// ArchiveMessages appends msgs, rendered as a readable transcript, to the
// "conversation" context. It is meant to be called with messages that are
// about to be folded into a summary, so that nothing said in a session
// becomes unrecoverable: the summary stays in the prompt and the exact
// text stays reachable through rlm_grep / rlm_peek / rlm_query.
//
// It has the signature chatctx.Manager.SetArchiver expects. Line numbers of
// previously archived text never change.
func (r *Runtime) ArchiveMessages(msgs []api.Message) {
	text := FormatTranscript(msgs)
	if text == "" {
		return
	}
	r.Store.Append(ConversationContext, conversationSource, text)
}

// FormatTranscript renders messages as plain text, one block per message,
// each starting with a "[role]" tag on its own line so the archive is easy
// to grep by speaker. System messages are skipped: they are pinned prompt
// material, not conversation.
func FormatTranscript(msgs []api.Message) string {
	var b strings.Builder
	for _, m := range msgs {
		if m.Role == "system" {
			continue
		}
		body := messageText(m)
		if body == "" && len(m.ToolCalls) == 0 {
			continue
		}
		tag := m.Role
		if m.Role == "tool" && m.Name != "" {
			tag = "tool result: " + m.Name
		}
		fmt.Fprintf(&b, "[%s]\n", tag)
		if body != "" {
			b.WriteString(body)
			b.WriteByte('\n')
		}
		for _, tc := range m.ToolCalls {
			fmt.Fprintf(&b, "(called tool %s with %s)\n", tc.Function.Name, tc.Function.Arguments)
		}
		b.WriteByte('\n')
	}

	return b.String()
}

// messageText returns a message's text, including the text parts of a
// multimodal message. Images are noted but not stored.
func messageText(m api.Message) string {
	if len(m.ContentParts) == 0 {
		return strings.TrimRight(m.Content, "\n")
	}
	var parts []string
	for _, p := range m.ContentParts {
		switch {
		case p.Type == "text" && p.Text != "":
			parts = append(parts, p.Text)
		case p.Type == "image_url":
			parts = append(parts, "(image attachment — not archived)")
		}
	}

	return strings.TrimRight(strings.Join(parts, "\n"), "\n")
}
