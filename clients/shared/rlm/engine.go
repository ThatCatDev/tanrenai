package rlm

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"

	"github.com/ThatCatDev/tanrenai/shared/pkg/api"
)

// CompletionFunc sends one non-streaming chat completion. It has the same
// shape as agent.CompletionFunc so callers can pass theirs straight through.
type CompletionFunc func(ctx context.Context, req *api.ChatCompletionRequest) (*api.ChatCompletionResponse, error)

// Estimator estimates token counts. chatctx.TokenEstimator satisfies it.
type Estimator interface {
	Estimate(text string) int
}

// charEstimator is the fallback when no Estimator is supplied: a
// conservative ~3.5 characters per token.
type charEstimator struct{}

func (charEstimator) Estimate(text string) int { return (len(text)*2 + 6) / 7 }

const (
	defaultCtxSize         = 4096
	defaultMaxAnswerTokens = 1024
	defaultMaxSubCalls     = 64
	promptOverheadTokens   = 400  // system prompt, framing, chat template
	chunkFill              = 0.75 // fraction of the usable window given to document text
	minChunkTokens         = 256
	noneMarker             = "NONE"
)

// Config configures the recursive query engine.
type Config struct {
	// Complete performs sub-model calls. Required.
	Complete CompletionFunc
	// Estimator sizes chunks. Nil falls back to a character heuristic.
	Estimator Estimator
	// CtxSize is the model's context window in tokens.
	CtxSize int
	// MaxAnswerTokens caps each sub-call's response (default 1024).
	MaxAnswerTokens int
	// MaxSubCalls bounds the sub-model calls one query may make
	// (default 64). Queries that would need more are rejected with advice
	// to narrow the range, so a careless call cannot run for hours.
	MaxSubCalls int
	// Parallel is the number of concurrent sub-calls (default 1 — most
	// local servers have a single inference slot).
	Parallel int
	// EnableThinking turns on reasoning for sub-calls. Off by default:
	// extraction over a chunk rarely benefits and it is much slower.
	EnableThinking bool
	// OnSubCall, if set, is invoked after each sub-call completes with the
	// number done and the total planned so far. May be called concurrently.
	OnSubCall func(done, total int)
}

// Engine answers questions about stored contexts by recursive decomposition.
type Engine struct {
	store *Store
	cfg   Config
}

// NewEngine creates an Engine over store.
func NewEngine(store *Store, cfg Config) *Engine {
	if cfg.Estimator == nil {
		cfg.Estimator = charEstimator{}
	}
	if cfg.CtxSize <= 0 {
		cfg.CtxSize = defaultCtxSize
	}
	if cfg.MaxAnswerTokens <= 0 {
		cfg.MaxAnswerTokens = defaultMaxAnswerTokens
	}
	// Never let the answer reservation eat most of a small window.
	if cfg.MaxAnswerTokens > cfg.CtxSize/4 {
		cfg.MaxAnswerTokens = cfg.CtxSize / 4
	}
	if cfg.MaxSubCalls <= 0 {
		cfg.MaxSubCalls = defaultMaxSubCalls
	}
	if cfg.Parallel <= 0 {
		cfg.Parallel = 1
	}

	return &Engine{store: store, cfg: cfg}
}

// Stats describes the work one Query did.
type Stats struct {
	StartLine, EndLine int // range actually covered
	Chunks             int // leaf chunks the range was split into
	SubCalls           int // total sub-model calls (map + reduce)
	Depth              int // reduce levels (0 = answered in a single call)
}

// chunk is a contiguous slice of a document.
type chunk struct {
	start, end int // 1-based inclusive lines
	text       string
}

// chunkTokens returns how many tokens of document text fit in one sub-call
// alongside the question.
func (e *Engine) chunkTokens(question string) int {
	usable := e.cfg.CtxSize - e.cfg.MaxAnswerTokens - promptOverheadTokens - e.cfg.Estimator.Estimate(question)
	budget := int(float64(usable) * chunkFill)
	if budget < minChunkTokens {
		budget = minChunkTokens
	}

	return budget
}

// split divides lines start..end of d into chunks of at most maxTokens
// (estimated), always breaking on line boundaries.
func (e *Engine) split(d *Doc, start, end, maxTokens int) []chunk {
	var chunks []chunk
	cur := start
	for cur <= end {
		// Grow the chunk line by line. Estimating the running byte
		// length keeps this linear in the document size.
		from, _ := d.offsets(cur, cur)
		last := cur
		for last < end {
			_, to := d.offsets(cur, last+1)
			if e.cfg.Estimator.Estimate(d.Content[from:to]) > maxTokens {
				break
			}
			last++
		}
		chunks = append(chunks, chunk{start: cur, end: last, text: d.Lines(cur, last)})
		cur = last + 1
	}

	return chunks
}

// Query answers question using lines startLine..endLine of the named
// context (0, 0 = the whole thing). If the range fits in one sub-call it is
// answered directly; otherwise each chunk is mined for relevant notes and
// the notes are merged recursively until they fit, then answered.
func (e *Engine) Query(ctx context.Context, name, question string, startLine, endLine int) (string, Stats, error) {
	var stats Stats
	if e.cfg.Complete == nil {
		return "", stats, errors.New("rlm: no completion function configured")
	}
	question = strings.TrimSpace(question)
	if question == "" {
		return "", stats, errors.New("question is required")
	}
	d, ok := e.store.Get(name)
	if !ok {
		return "", stats, fmt.Errorf("no context named %q (use rlm_list to see what is stored)", name)
	}
	s, en, ok := d.clamp(startLine, endLine)
	if !ok {
		return "", stats, fmt.Errorf("empty line range %d-%d (context %q has %d lines)", startLine, endLine, d.Name, d.LineCount())
	}
	stats.StartLine, stats.EndLine = s, en

	budget := e.chunkTokens(question)
	chunks := e.split(d, s, en, budget)
	stats.Chunks = len(chunks)

	// Each map call plus a worst-case reduce tree; the tree is small next
	// to the leaves, so bounding the leaves bounds the query.
	if len(chunks) > e.cfg.MaxSubCalls {
		return "", stats, fmt.Errorf(
			"lines %d-%d of %q need %d sub-calls, over the limit of %d — narrow the line range, or use rlm_grep to find the relevant region first",
			s, en, d.Name, len(chunks), e.cfg.MaxSubCalls)
	}

	counter := &callCounter{total: len(chunks), onCall: e.cfg.OnSubCall}

	// Fits in one call: answer directly from the text.
	if len(chunks) == 1 {
		ans, err := e.call(ctx, counter, directSystemPrompt,
			fmt.Sprintf("Document %q, lines %d-%d of %d:\n<excerpt>\n%s\n</excerpt>\n\nTask: %s",
				d.Name, s, en, d.LineCount(), chunks[0].text, question))
		stats.SubCalls = counter.done

		return ans, stats, err
	}

	// Map: mine each chunk for notes relevant to the task.
	notes, err := e.mapChunks(ctx, counter, d, chunks, question)
	if err != nil {
		stats.SubCalls = counter.done

		return "", stats, err
	}
	if len(notes) == 0 {
		stats.SubCalls = counter.done

		return fmt.Sprintf("Nothing relevant to the task was found in lines %d-%d of %q.", s, en, d.Name), stats, nil
	}

	// Reduce: merge notes level by level until they fit one call.
	for {
		joined := strings.Join(notes, "\n\n")
		if e.cfg.Estimator.Estimate(joined) <= budget {
			counter.add(1)
			ans, callErr := e.call(ctx, counter, reduceSystemPrompt,
				fmt.Sprintf("Notes extracted from consecutive parts of document %q (lines %d-%d):\n<notes>\n%s\n</notes>\n\nTask: %s",
					d.Name, s, en, joined, question))
			stats.SubCalls = counter.done

			return ans, stats, callErr
		}
		stats.Depth++
		groups := groupByBudget(notes, budget, e.cfg.Estimator)
		if len(groups) >= len(notes) {
			// Merging cannot shrink the set (each note already fills a
			// call on its own). Cut the notes down to one call's worth
			// so the next pass answers — guaranteeing termination.
			share := budget / len(notes)
			for i := range notes {
				notes[i] = truncateToTokens(notes[i], share, e.cfg.Estimator)
			}
			notes = []string{truncateToTokens(strings.Join(notes, "\n\n"), budget, e.cfg.Estimator)}

			continue
		}
		counter.add(len(groups))
		merged, mergeErr := e.mergeGroups(ctx, counter, d, groups, question)
		if mergeErr != nil {
			stats.SubCalls = counter.done

			return "", stats, mergeErr
		}
		if len(merged) == 0 {
			stats.SubCalls = counter.done

			return fmt.Sprintf("Nothing relevant to the task was found in lines %d-%d of %q.", s, en, d.Name), stats, nil
		}
		notes = merged
	}
}

// callCounter tracks sub-call progress across goroutines.
type callCounter struct {
	mu     sync.Mutex
	done   int
	total  int
	onCall func(done, total int)
}

func (c *callCounter) add(n int) {
	c.mu.Lock()
	c.total += n
	c.mu.Unlock()
}

func (c *callCounter) tick() {
	c.mu.Lock()
	c.done++
	done, total := c.done, c.total
	c.mu.Unlock()
	if c.onCall != nil {
		c.onCall(done, total)
	}
}

// call performs one sub-model completion.
func (e *Engine) call(ctx context.Context, counter *callCounter, system, user string) (string, error) {
	maxTokens := e.cfg.MaxAnswerTokens
	resp, err := e.cfg.Complete(ctx, &api.ChatCompletionRequest{
		Messages: []api.Message{
			{Role: "system", Content: system},
			{Role: "user", Content: user},
		},
		MaxTokens:      &maxTokens,
		EnableThinking: e.cfg.EnableThinking,
	})
	counter.tick()
	if err != nil {
		return "", fmt.Errorf("sub-call failed: %w", err)
	}
	if len(resp.Choices) == 0 {
		return "", errors.New("sub-call returned no choices")
	}

	// Enforce the answer cap ourselves too: the reduce step relies on
	// notes being bounded, and not every backend honours max_tokens.
	out := strings.TrimSpace(resp.Choices[0].Message.Content)

	return truncateToTokens(out, e.cfg.MaxAnswerTokens, e.cfg.Estimator), nil
}

// runParallel runs fn for i in [0,n) with at most e.cfg.Parallel in flight,
// stopping at the first error.
func (e *Engine) runParallel(ctx context.Context, n int, fn func(ctx context.Context, i int) error) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	sem := make(chan struct{}, e.cfg.Parallel)
	var wg sync.WaitGroup
	var once sync.Once
	var firstErr error

	for i := 0; i < n; i++ {
		if ctx.Err() != nil {
			break
		}
		sem <- struct{}{}
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			defer func() { <-sem }()
			if ctx.Err() != nil {
				return
			}
			if err := fn(ctx, i); err != nil {
				once.Do(func() {
					firstErr = err
					cancel()
				})
			}
		}(i)
	}
	wg.Wait()
	if firstErr != nil {
		return firstErr
	}

	return ctx.Err()
}

// mapChunks extracts task-relevant notes from each chunk. Chunks with
// nothing relevant are dropped; the rest come back in document order, each
// labelled with its line range.
func (e *Engine) mapChunks(ctx context.Context, counter *callCounter, d *Doc, chunks []chunk, question string) ([]string, error) {
	results := make([]string, len(chunks))
	err := e.runParallel(ctx, len(chunks), func(ctx context.Context, i int) error {
		c := chunks[i]
		out, callErr := e.call(ctx, counter, mapSystemPrompt,
			fmt.Sprintf("Part %d of %d of document %q (lines %d-%d of %d):\n<excerpt>\n%s\n</excerpt>\n\nTask the notes are for: %s",
				i+1, len(chunks), d.Name, c.start, c.end, d.LineCount(), c.text, question))
		if callErr != nil {
			return callErr
		}
		if !isNone(out) {
			results[i] = fmt.Sprintf("[lines %d-%d]\n%s", c.start, c.end, out)
		}

		return nil
	})
	if err != nil {
		return nil, err
	}

	return compact(results), nil
}

// mergeGroups condenses each group of notes into one set of notes.
func (e *Engine) mergeGroups(ctx context.Context, counter *callCounter, d *Doc, groups [][]string, question string) ([]string, error) {
	results := make([]string, len(groups))
	err := e.runParallel(ctx, len(groups), func(ctx context.Context, i int) error {
		out, callErr := e.call(ctx, counter, mergeSystemPrompt,
			fmt.Sprintf("Notes from document %q:\n<notes>\n%s\n</notes>\n\nTask the notes are for: %s",
				d.Name, strings.Join(groups[i], "\n\n"), question))
		if callErr != nil {
			return callErr
		}
		if !isNone(out) {
			results[i] = out
		}

		return nil
	})
	if err != nil {
		return nil, err
	}

	return compact(results), nil
}

// groupByBudget packs consecutive notes into groups whose estimated size
// stays within budget. A note larger than the budget gets its own group.
func groupByBudget(notes []string, budget int, est Estimator) [][]string {
	var groups [][]string
	var cur []string
	used := 0
	for _, n := range notes {
		t := est.Estimate(n)
		if len(cur) > 0 && used+t > budget {
			groups = append(groups, cur)
			cur, used = nil, 0
		}
		cur = append(cur, n)
		used += t
	}
	if len(cur) > 0 {
		groups = append(groups, cur)
	}

	return groups
}

// truncateToTokens cuts s so its estimate is at most maxTokens, on a rune
// boundary.
func truncateToTokens(s string, maxTokens int, est Estimator) string {
	total := est.Estimate(s)
	if total <= maxTokens || total == 0 {
		return s
	}
	if maxTokens <= 0 {
		return ""
	}
	cut := len(s) * maxTokens / total
	for {
		for cut > 0 && !isRuneStart(s[cut]) {
			cut--
		}
		if cut == 0 {
			return ""
		}
		out := strings.TrimSpace(s[:cut]) + "[…]"
		if est.Estimate(out) <= maxTokens {
			return out
		}
		cut = cut * 9 / 10
	}
}

func isRuneStart(b byte) bool { return b&0xC0 != 0x80 }

// isNone reports whether a sub-call said the chunk held nothing relevant.
func isNone(s string) bool {
	t := strings.Trim(strings.TrimSpace(s), ".`\"'*")

	return t == "" || strings.EqualFold(t, noneMarker)
}

// compact removes empty strings, preserving order.
func compact(in []string) []string {
	out := in[:0]
	for _, s := range in {
		if s != "" {
			out = append(out, s)
		}
	}

	return out
}

const directSystemPrompt = `You are answering a question on behalf of another AI model that cannot see this document — it only sees your reply. Work only from the excerpt provided. Be precise and complete: give exact names, numbers, and short quotes, and cite line numbers when you can infer them. If the excerpt does not contain what is asked, say so plainly instead of guessing.`

const mapSystemPrompt = `You are reading ONE PART of a larger document on behalf of another AI model that cannot see it. Other parts are being read separately and all notes will be combined afterwards.

Write notes capturing everything in this part that is relevant to the task: facts, figures, names, definitions, and short exact quotes. Keep the notes dense and self-contained. Do not try to give a final answer for the whole document and do not speculate about parts you cannot see.

If this part contains nothing relevant to the task, reply with exactly: NONE`

const mergeSystemPrompt = `You are condensing notes that were extracted from different parts of a document, on behalf of another AI model. Merge them into a single, shorter set of notes that keeps every fact, figure, name, and quote relevant to the task, along with the [lines a-b] references. Remove repetition. Do not add anything that is not in the notes. If nothing in the notes is relevant, reply with exactly: NONE`

const reduceSystemPrompt = `You are answering a question on behalf of another AI model. You are given notes extracted from every part of a document too large to read at once. Using only these notes, complete the task. Be precise, keep exact values and quotes, and mention the line ranges the evidence came from. If the notes do not contain what is asked, say so plainly instead of guessing.`
