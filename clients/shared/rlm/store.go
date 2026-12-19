// Package rlm implements Recursive Language Model (RLM) support: large
// inputs are kept OUTSIDE the model's context window in a Store, and the
// model works on them through tools — listing, peeking, searching, and
// asking recursive sub-model questions over slices that are themselves
// split and merged until every individual call fits the window.
//
// The effect is that the amount of text a session can work with is bounded
// by time, not by the context size: the root model only ever sees short
// handles, excerpts, and distilled answers.
package rlm

import (
	"fmt"
	"strings"
	"sync"
	"unicode/utf8"
)

// MaxLineLen is the longest "line" the store will address. Physical lines
// longer than this (minified JSON, logs without newlines) are wrapped into
// several addressable lines so peek/grep/query can always make progress.
const MaxLineLen = 2000

// Doc is an immutable snapshot of one stored context.
type Doc struct {
	Name    string // unique handle the model uses
	Source  string // human description of where it came from
	Content string

	lineStarts []int // byte offset of each addressable line
}

// newDoc builds a Doc and its line index.
func newDoc(name, source, content string) *Doc {
	return &Doc{Name: name, Source: source, Content: content, lineStarts: indexLines(content)}
}

// indexLines returns the byte offset of every addressable line: one per
// physical line, plus extra break points inside lines longer than MaxLineLen
// (always on a rune boundary).
func indexLines(s string) []int {
	if s == "" {
		return nil
	}
	starts := []int{0}
	lineStart := 0
	for i := 0; i < len(s); {
		if s[i] == '\n' {
			i++
			if i < len(s) {
				starts = append(starts, i)
			}
			lineStart = i

			continue
		}
		_, size := utf8.DecodeRuneInString(s[i:])
		if i-lineStart+size > MaxLineLen {
			starts = append(starts, i)
			lineStart = i
		}
		i += size
	}

	return starts
}

// LineCount returns the number of addressable lines.
func (d *Doc) LineCount() int { return len(d.lineStarts) }

// Bytes returns the content size in bytes.
func (d *Doc) Bytes() int { return len(d.Content) }

// clamp normalises a 1-based inclusive line range to the document. An end
// of 0 (or beyond the last line) means "to the end". ok is false when the
// range is empty.
func (d *Doc) clamp(start, end int) (s, e int, ok bool) {
	n := d.LineCount()
	if n == 0 {
		return 0, 0, false
	}
	if start < 1 {
		start = 1
	}
	if end <= 0 || end > n {
		end = n
	}
	if start > end {
		return 0, 0, false
	}

	return start, end, true
}

// offsets returns the byte span covering lines start..end (1-based, inclusive,
// already clamped).
func (d *Doc) offsets(start, end int) (from, to int) {
	from = d.lineStarts[start-1]
	to = len(d.Content)
	if end < len(d.lineStarts) {
		to = d.lineStarts[end]
	}

	return from, to
}

// Lines returns the text of lines start..end (1-based, inclusive). Out of
// range bounds are clamped; an empty range returns "".
func (d *Doc) Lines(start, end int) string {
	s, e, ok := d.clamp(start, end)
	if !ok {
		return ""
	}
	from, to := d.offsets(s, e)

	return d.Content[from:to]
}

// Line returns a single line without its trailing newline.
func (d *Doc) Line(n int) string {
	return strings.TrimRight(d.Lines(n, n), "\r\n")
}

// Store holds named contexts outside the model's prompt. Safe for
// concurrent use.
type Store struct {
	mu    sync.RWMutex
	docs  map[string]*Doc
	order []string
}

// NewStore creates an empty Store.
func NewStore() *Store {
	return &Store{docs: make(map[string]*Doc)}
}

// Put stores content under a handle derived from name and returns the Doc.
// If the handle is taken, a numeric suffix is added, so Put never overwrites.
func (s *Store) Put(name, source, content string) *Doc {
	s.mu.Lock()
	defer s.mu.Unlock()

	base := sanitizeName(name)
	handle := base
	for i := 2; ; i++ {
		if _, taken := s.docs[handle]; !taken {
			break
		}
		handle = fmt.Sprintf("%s-%d", base, i)
	}
	d := newDoc(handle, source, content)
	s.docs[handle] = d
	s.order = append(s.order, handle)

	return d
}

// Append adds content to the end of the named context, creating it if
// needed. Used for contexts that grow over a session (e.g. archived
// conversation). Existing line numbers stay valid.
func (s *Store) Append(name, source, content string) *Doc {
	s.mu.Lock()
	defer s.mu.Unlock()

	handle := sanitizeName(name)
	old, exists := s.docs[handle]
	if !exists {
		s.order = append(s.order, handle)
		d := newDoc(handle, source, content)
		s.docs[handle] = d

		return d
	}
	joined := old.Content
	if joined != "" && !strings.HasSuffix(joined, "\n") {
		joined += "\n"
	}
	d := newDoc(handle, old.Source, joined+content)
	s.docs[handle] = d

	return d
}

// Get returns the named context.
func (s *Store) Get(name string) (*Doc, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	d, ok := s.docs[strings.TrimSpace(name)]

	return d, ok
}

// List returns all contexts in insertion order.
func (s *Store) List() []*Doc {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]*Doc, 0, len(s.order))
	for _, name := range s.order {
		out = append(out, s.docs[name])
	}

	return out
}

// Len returns the number of stored contexts.
func (s *Store) Len() int {
	s.mu.RLock()
	defer s.mu.RUnlock()

	return len(s.order)
}

// sanitizeName turns an arbitrary label (often a file path) into a short
// handle that is easy for a model to repeat exactly.
func sanitizeName(name string) string {
	var b strings.Builder
	lastDash := false
	for _, r := range strings.TrimSpace(name) {
		ok := r == '.' || r == '_' || (r >= '0' && r <= '9') || (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z')
		if ok {
			b.WriteRune(r)
			lastDash = false

			continue
		}
		if !lastDash && b.Len() > 0 {
			b.WriteByte('-')
			lastDash = true
		}
	}
	out := strings.Trim(b.String(), "-.")
	if len(out) > 60 {
		out = strings.TrimLeft(out[len(out)-60:], "-.")
	}
	if out == "" {
		out = "context"
	}

	return out
}
