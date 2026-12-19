package tools

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/ThatCatDev/tanrenai/shared/pkg/api"
)

// Tool is the interface that all built-in tools implement.
type Tool interface {
	Name() string
	Description() string
	Parameters() json.RawMessage
	Execute(ctx context.Context, arguments string) (*ToolResult, error)
}

// Registry holds a set of tools keyed by name.
type Registry struct {
	tools map[string]Tool
	order []string

	// PostProcess, if set, is applied by the agent loop to every tool
	// result before it is shown to the model or the UI. It lets a session
	// rewrite results uniformly (e.g. RLM moving oversized output out of the
	// context window) no matter how the tool is implemented or whether it
	// was swapped via Replace. Subset copies it.
	PostProcess func(toolName string, result *ToolResult) *ToolResult
}

// NewRegistry creates an empty Registry.
func NewRegistry() *Registry {
	return &Registry{
		tools: make(map[string]Tool),
	}
}

// Register adds a tool to the registry. Panics on duplicate names.
func (r *Registry) Register(t Tool) {
	name := t.Name()
	if _, exists := r.tools[name]; exists {
		panic(fmt.Sprintf("tools: duplicate tool name %q", name))
	}
	r.tools[name] = t
	r.order = append(r.order, name)
}

// Get looks up a tool by name. Returns nil if not found.
func (r *Registry) Get(name string) Tool {
	return r.tools[name]
}

// Replace swaps the tool registered under `name`. Returns false if the name
// isn't already registered (so callers don't accidentally Replace a typo).
func (r *Registry) Replace(name string, t Tool) bool {
	if _, exists := r.tools[name]; !exists {
		return false
	}
	r.tools[name] = t

	return true
}

// APITools returns the tools in OpenAI API format for inclusion in requests.
func (r *Registry) APITools() []api.Tool {
	out := make([]api.Tool, 0, len(r.order))
	for _, name := range r.order {
		t := r.tools[name]
		out = append(out, api.Tool{
			Type: "function",
			Function: api.ToolFunction{
				Name:        t.Name(),
				Description: t.Description(),
				Parameters:  t.Parameters(),
			},
		})
	}

	return out
}

// Subset creates a new registry containing only the named tools.
// Unknown names are silently skipped.
func (r *Registry) Subset(names ...string) *Registry {
	sub := NewRegistry()
	sub.PostProcess = r.PostProcess
	for _, name := range names {
		if t := r.tools[name]; t != nil {
			sub.Register(t)
		}
	}
	return sub
}

// DefaultRegistry returns a registry pre-loaded with all built-in tools.
func DefaultRegistry() *Registry {
	r := NewRegistry()
	r.Register(&FileReadTool{})
	r.Register(&FileWriteTool{})
	r.Register(&PatchFileTool{})
	r.Register(&ListDirTool{})
	r.Register(&FindFilesTool{})
	r.Register(&GrepSearchTool{})
	r.Register(&GitInfoTool{})
	r.Register(&ShellExecTool{})
	r.Register(&WebSearchTool{})

	return r
}
