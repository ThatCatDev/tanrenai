package rlm

import (
	"fmt"
	"strings"

	"github.com/ThatCatDev/tanrenai/shared/tools"
)

const (
	minOffloadTokens = 1500
	stubHeadChars    = 1200
	stubTailChars    = 400
)

// Runtime bundles a Store and an Engine with the policy for moving
// oversized text out of the prompt. One Runtime serves one session.
type Runtime struct {
	Store  *Store
	Engine *Engine

	// OffloadTokens is the size above which text is moved into the Store
	// and replaced by a short stub.
	OffloadTokens int

	est Estimator
}

// New creates a Runtime. The offload threshold defaults to an eighth of the
// context window (never below 1500 tokens), so a single file or tool result
// cannot crowd out the rest of the conversation.
func New(cfg Config) *Runtime {
	store := NewStore()
	engine := NewEngine(store, cfg)
	threshold := engine.cfg.CtxSize / 8
	if threshold < minOffloadTokens {
		threshold = minOffloadTokens
	}

	return &Runtime{Store: store, Engine: engine, OffloadTokens: threshold, est: engine.cfg.Estimator}
}

// ShouldOffload reports whether text is large enough to live in the Store.
func (r *Runtime) ShouldOffload(text string) bool {
	return r.est.Estimate(text) > r.OffloadTokens
}

// Offload stores text unconditionally and returns the stub that should
// take its place in the prompt.
func (r *Runtime) Offload(name, source, text string) string {
	d := r.Store.Put(name, source, text)

	return r.stub(d)
}

// MaybeOffload stores text and returns a stub if it is over the threshold;
// otherwise it returns text unchanged and false.
func (r *Runtime) MaybeOffload(name, source, text string) (string, bool) {
	if !r.ShouldOffload(text) {
		return text, false
	}

	return r.Offload(name, source, text), true
}

// stub is what the model sees in place of offloaded text.
func (r *Runtime) stub(d *Doc) string {
	var b strings.Builder
	fmt.Fprintf(&b, "[RLM: this content was too large for the context window and is stored as context %q — %d lines, %d bytes, ~%d tokens. Source: %s.]\n",
		d.Name, d.LineCount(), d.Bytes(), r.est.Estimate(d.Content), d.Source)
	head, tail := headTail(d.Content, stubHeadChars, stubTailChars)
	fmt.Fprintf(&b, "--- beginning ---\n%s\n", head)
	if tail != "" {
		fmt.Fprintf(&b, "--- … ---\n--- end ---\n%s\n", tail)
	}
	fmt.Fprintf(&b, "[Use rlm_grep to search it, rlm_peek to read exact lines, or rlm_query to have a sub-model read it and answer a question. name=%q]", d.Name)

	return b.String()
}

// headTail returns the first and last parts of s on rune boundaries. tail is
// empty when the head already covers everything.
func headTail(s string, headN, tailN int) (head, tail string) {
	if len(s) <= headN+tailN {
		return s, ""
	}
	h := headN
	for h > 0 && !isRuneStart(s[h]) {
		h--
	}
	t := len(s) - tailN
	for t < len(s) && !isRuneStart(s[t]) {
		t++
	}

	return strings.TrimRight(s[:h], "\n"), strings.TrimLeft(s[t:], "\n")
}

// Register adds the RLM tools to reg and installs the tool-result offload
// hook, so any tool's oversized output is stored instead of flooding the
// context. Registries derived from reg via Subset inherit the hook.
func (r *Runtime) Register(reg *tools.Registry) {
	reg.Register(&listTool{r})
	reg.Register(&peekTool{r})
	reg.Register(&grepTool{r})
	reg.Register(&queryTool{r})
	reg.Register(&loadTool{r})
	reg.PostProcess = r.postProcess
}

// postProcess is the tools.Registry hook: oversized successful results from
// non-RLM tools are moved into the Store.
func (r *Runtime) postProcess(toolName string, result *tools.ToolResult) *tools.ToolResult {
	if result == nil || result.IsError || strings.HasPrefix(toolName, "rlm_") {
		return result
	}
	stub, moved := r.MaybeOffload("tool-"+toolName, "output of tool "+toolName, result.Output)
	if !moved {
		return result
	}
	out := *result
	out.Output = stub

	return &out
}

// SystemPrompt is appended to the agent's system prompt when RLM is on.
func (r *Runtime) SystemPrompt() string {
	return systemPrompt
}

const systemPrompt = `# Large contexts (RLM)
Material too big for your context window is stored outside it as named "contexts". You never see their full text — you work on them with tools, so their size does not matter:
- rlm_list — see what is stored (handle, size, preview).
- rlm_grep — regex search; cheap, use it first to locate things.
- rlm_peek — read exact lines once you know where to look.
- rlm_query — hand a question to a sub-model that reads the context (splitting it recursively if needed) and returns a distilled answer. Use it for summaries and questions that need real reading. Give it a complete, self-contained question and narrow the line range when you can — it is slow on large ranges, and each call re-reads the range, so ask for everything you need from it in one call.
- rlm_load — load a large file as a context instead of file_read.

When a message or tool result is replaced by an "[RLM: … stored as context …]" notice, the full text is safe in that context — fetch what you need with the tools above. Never assume the preview is the whole content, and never ask the user to paste it again.

Long conversations: when earlier turns are compacted into a "[Conversation summary]", their full text is kept in the context "conversation" (it appears in rlm_list once something has been archived). The summary is lossy. If you need an exact detail from earlier — wording, a value, a path, a command's output — and the summary does not have it, search "conversation" with rlm_grep before answering or asking the user to repeat it.`
