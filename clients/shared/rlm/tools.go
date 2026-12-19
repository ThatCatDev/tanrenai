package rlm

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"strings"

	"github.com/ThatCatDev/tanrenai/shared/tools"
)

// Tool names. Kept as constants so callers (permission tables, swarm worker
// tool subsets) can refer to them without typos.
const (
	ToolList  = "rlm_list"
	ToolPeek  = "rlm_peek"
	ToolGrep  = "rlm_grep"
	ToolQuery = "rlm_query"
	ToolLoad  = "rlm_load"
)

// ToolNames lists every RLM tool.
func ToolNames() []string {
	return []string{ToolList, ToolPeek, ToolGrep, ToolQuery, ToolLoad}
}

const (
	peekDefaultLines = 100
	peekMaxChars     = 16000
	grepDefaultMax   = 50
	grepHardMax      = 200
	grepMaxContext   = 5
	grepLineChars    = 300
	previewChars     = 160
)

func parseArgs(arguments string, v any) *tools.ToolResult {
	if strings.TrimSpace(arguments) == "" {
		arguments = "{}"
	}
	if err := json.Unmarshal([]byte(arguments), v); err != nil {
		return tools.ErrorResult(fmt.Sprintf("invalid arguments: %v", err))
	}

	return nil
}

func oneLine(s string, max int) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) > max {
		cut := max
		for cut > 0 && !isRuneStart(s[cut]) {
			cut--
		}
		s = s[:cut] + "…"
	}

	return s
}

// Describe renders one context for rlm_list and offload stubs.
func (r *Runtime) Describe(d *Doc) string {
	return fmt.Sprintf("%s — %d lines, %d bytes, ~%d tokens (%s)",
		d.Name, d.LineCount(), d.Bytes(), r.est.Estimate(d.Content), d.Source)
}

// ── rlm_list ────────────────────────────────────────────────────────────

type listTool struct{ r *Runtime }

func (t *listTool) Name() string { return ToolList }

func (t *listTool) Description() string {
	return "List the contexts held outside your context window (large files, oversized tool outputs, archived conversation). Shows each handle with its size and a preview. Start here when a task refers to material you cannot see."
}

func (t *listTool) Parameters() json.RawMessage {
	return tools.Schema{Type: "object", Properties: map[string]tools.SchemaProperty{}}.MustMarshal()
}

func (t *listTool) Execute(_ context.Context, _ string) (*tools.ToolResult, error) {
	docs := t.r.Store.List()
	if len(docs) == 0 {
		return &tools.ToolResult{Output: "No contexts are stored. Use rlm_load to load a large file."}, nil
	}
	var b strings.Builder
	for _, d := range docs {
		fmt.Fprintf(&b, "%s\n    preview: %s\n", t.r.Describe(d), oneLine(d.Lines(1, 5), previewChars))
	}

	return &tools.ToolResult{Output: strings.TrimRight(b.String(), "\n")}, nil
}

// ── rlm_peek ────────────────────────────────────────────────────────────

type peekTool struct{ r *Runtime }

type peekArgs struct {
	Name      string `json:"name"`
	StartLine int    `json:"start_line"`
	NumLines  int    `json:"num_lines"`
}

func (t *peekTool) Name() string { return ToolPeek }

func (t *peekTool) Description() string {
	return "Read a slice of a stored context verbatim, by line number. Use for exact text once you know where to look (e.g. after rlm_grep). Output is capped, so read in pieces."
}

func (t *peekTool) Parameters() json.RawMessage {
	return tools.Schema{
		Type: "object",
		Properties: map[string]tools.SchemaProperty{
			"name":       {Type: "string", Description: "Context handle from rlm_list"},
			"start_line": {Type: "integer", Description: "First line to read, 1-based (default 1)"},
			"num_lines":  {Type: "integer", Description: "How many lines to read (default 100)"},
		},
		Required: []string{"name"},
	}.MustMarshal()
}

func (t *peekTool) Execute(_ context.Context, arguments string) (*tools.ToolResult, error) {
	var args peekArgs
	if res := parseArgs(arguments, &args); res != nil {
		return res, nil
	}
	d, ok := t.r.Store.Get(args.Name)
	if !ok {
		return tools.ErrorResult(fmt.Sprintf("no context named %q (use rlm_list)", args.Name)), nil
	}
	if args.NumLines <= 0 {
		args.NumLines = peekDefaultLines
	}
	if args.StartLine < 1 {
		args.StartLine = 1
	}
	start, end, ok := d.clamp(args.StartLine, args.StartLine+args.NumLines-1)
	if !ok {
		return tools.ErrorResult(fmt.Sprintf("start_line %d is past the end (context %q has %d lines)", args.StartLine, d.Name, d.LineCount())), nil
	}
	// Shrink the range until it fits the output cap.
	for end > start {
		from, to := d.offsets(start, end)
		if to-from <= peekMaxChars {
			break
		}
		end--
	}
	text := strings.TrimRight(d.Lines(start, end), "\n")
	header := fmt.Sprintf("[%s lines %d-%d of %d]", d.Name, start, end, d.LineCount())
	footer := ""
	if end < d.LineCount() {
		footer = fmt.Sprintf("\n[more: continue with start_line=%d]", end+1)
	}

	return &tools.ToolResult{Output: header + "\n" + text + footer}, nil
}

// ── rlm_grep ────────────────────────────────────────────────────────────

type grepTool struct{ r *Runtime }

type grepArgs struct {
	Name         string `json:"name"`
	Pattern      string `json:"pattern"`
	ContextLines int    `json:"context_lines"`
	MaxMatches   int    `json:"max_matches"`
}

func (t *grepTool) Name() string { return ToolGrep }

func (t *grepTool) Description() string {
	return "Search stored contexts with a regular expression (RE2 syntax; prefix with (?i) for case-insensitive). Returns matching lines with line numbers. Fast and free — use it to locate the relevant region before rlm_peek or rlm_query."
}

func (t *grepTool) Parameters() json.RawMessage {
	return tools.Schema{
		Type: "object",
		Properties: map[string]tools.SchemaProperty{
			"pattern":       {Type: "string", Description: "Regular expression to search for"},
			"name":          {Type: "string", Description: "Context handle to search (omit to search all contexts)"},
			"context_lines": {Type: "integer", Description: "Lines of context around each match, 0-5 (default 0)"},
			"max_matches":   {Type: "integer", Description: "Maximum matches to return (default 50)"},
		},
		Required: []string{"pattern"},
	}.MustMarshal()
}

func (t *grepTool) Execute(_ context.Context, arguments string) (*tools.ToolResult, error) {
	var args grepArgs
	if res := parseArgs(arguments, &args); res != nil {
		return res, nil
	}
	if args.Pattern == "" {
		return tools.ErrorResult("pattern is required"), nil
	}
	re, err := regexp.Compile(args.Pattern)
	if err != nil {
		return tools.ErrorResult(fmt.Sprintf("invalid pattern: %v", err)), nil
	}
	if args.MaxMatches <= 0 {
		args.MaxMatches = grepDefaultMax
	}
	if args.MaxMatches > grepHardMax {
		args.MaxMatches = grepHardMax
	}
	if args.ContextLines < 0 {
		args.ContextLines = 0
	}
	if args.ContextLines > grepMaxContext {
		args.ContextLines = grepMaxContext
	}

	var docs []*Doc
	if strings.TrimSpace(args.Name) != "" {
		d, ok := t.r.Store.Get(args.Name)
		if !ok {
			return tools.ErrorResult(fmt.Sprintf("no context named %q (use rlm_list)", args.Name)), nil
		}
		docs = []*Doc{d}
	} else {
		docs = t.r.Store.List()
	}

	var b strings.Builder
	shown, total := 0, 0
	for _, d := range docs {
		lastPrinted := 0
		for n := 1; n <= d.LineCount(); n++ {
			if !re.MatchString(d.Line(n)) {
				continue
			}
			total++
			if shown >= args.MaxMatches {
				continue
			}
			shown++
			from, to := n-args.ContextLines, n+args.ContextLines
			if from <= lastPrinted {
				from = lastPrinted + 1
			}
			if to > d.LineCount() {
				to = d.LineCount()
			}
			if args.ContextLines > 0 && lastPrinted > 0 && from > lastPrinted+1 {
				b.WriteString("--\n")
			}
			for i := from; i <= to; i++ {
				sep := "-"
				if i == n {
					sep = ":"
				}
				fmt.Fprintf(&b, "%s:%d%s %s\n", d.Name, i, sep, oneLine(d.Line(i), grepLineChars))
			}
			if to > lastPrinted {
				lastPrinted = to
			}
		}
	}
	if total == 0 {
		return &tools.ToolResult{Output: "No matches."}, nil
	}
	out := strings.TrimRight(b.String(), "\n")
	if total > shown {
		out += fmt.Sprintf("\n[showing %d of %d matches — refine the pattern or raise max_matches]", shown, total)
	}

	return &tools.ToolResult{Output: out}, nil
}

// ── rlm_query ───────────────────────────────────────────────────────────

type queryTool struct{ r *Runtime }

type queryArgs struct {
	Name      string `json:"name"`
	Question  string `json:"question"`
	StartLine int    `json:"start_line"`
	EndLine   int    `json:"end_line"`
}

func (t *queryTool) Name() string { return ToolQuery }

func (t *queryTool) Description() string {
	return "Ask a question about a stored context of ANY size. A sub-model reads it for you — in pieces, recursively, if it does not fit one context window — and returns a distilled answer. Use for summarising, extracting, or answering questions that need reading rather than keyword search. Slow on large ranges — every call re-reads the range — so narrow with start_line/end_line when you know where to look, and put everything you need from the same range into ONE question rather than several calls. Write a complete, self-contained question: the sub-model sees only the document and your question."
}

func (t *queryTool) Parameters() json.RawMessage {
	return tools.Schema{
		Type: "object",
		Properties: map[string]tools.SchemaProperty{
			"name":       {Type: "string", Description: "Context handle from rlm_list"},
			"question":   {Type: "string", Description: "Self-contained question or instruction for the sub-model"},
			"start_line": {Type: "integer", Description: "First line of the range (default: start of context)"},
			"end_line":   {Type: "integer", Description: "Last line of the range (default: end of context)"},
		},
		Required: []string{"name", "question"},
	}.MustMarshal()
}

func (t *queryTool) Execute(ctx context.Context, arguments string) (*tools.ToolResult, error) {
	var args queryArgs
	if res := parseArgs(arguments, &args); res != nil {
		return res, nil
	}
	if strings.TrimSpace(args.Name) == "" {
		return tools.ErrorResult("name is required"), nil
	}
	answer, stats, err := t.r.Engine.Query(ctx, args.Name, args.Question, args.StartLine, args.EndLine)
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}

		return tools.ErrorResult(err.Error()), nil
	}
	if answer == "" {
		answer = "(the sub-model returned an empty answer)"
	}

	return &tools.ToolResult{Output: fmt.Sprintf("%s\n\n[rlm_query: read lines %d-%d of %q in %d chunk(s), %d sub-call(s)]",
		answer, stats.StartLine, stats.EndLine, args.Name, stats.Chunks, stats.SubCalls)}, nil
}

// ── rlm_load ────────────────────────────────────────────────────────────

type loadTool struct{ r *Runtime }

type loadArgs struct {
	Path string `json:"path"`
	Name string `json:"name"`
}

func (t *loadTool) Name() string { return ToolLoad }

func (t *loadTool) Description() string {
	return "Load a file of any size into a stored context WITHOUT putting it in your context window, so you can rlm_grep / rlm_peek / rlm_query it. Use this instead of file_read for files too large to read whole (logs, dumps, long documents, big source files)."
}

func (t *loadTool) Parameters() json.RawMessage {
	return tools.Schema{
		Type: "object",
		Properties: map[string]tools.SchemaProperty{
			"path": {Type: "string", Description: "Absolute or relative path of the file to load"},
			"name": {Type: "string", Description: "Optional handle for the context (default: derived from the path)"},
		},
		Required: []string{"path"},
	}.MustMarshal()
}

func (t *loadTool) Execute(_ context.Context, arguments string) (*tools.ToolResult, error) {
	var args loadArgs
	if res := parseArgs(arguments, &args); res != nil {
		return res, nil
	}
	if args.Path == "" {
		return tools.ErrorResult("path is required"), nil
	}
	d, err := t.r.LoadFile(args.Path, args.Name)
	if err != nil {
		return tools.ErrorResult(fmt.Sprintf("failed to load file: %v", err)), nil
	}

	return &tools.ToolResult{Output: "Loaded as context: " + t.r.Describe(d)}, nil
}

// LoadFile reads a file from disk into the store. name may be empty.
func (r *Runtime) LoadFile(path, name string) (*Doc, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if info.IsDir() {
		return nil, fmt.Errorf("%s is a directory", path)
	}
	data, err := os.ReadFile(path) // #nosec G304 -- path is an explicit user/agent request, same as file_read
	if err != nil {
		return nil, err
	}
	if name == "" {
		name = path
	}

	return r.Store.Put(name, "file "+path, strings.ToValidUTF8(string(data), "�")), nil
}
