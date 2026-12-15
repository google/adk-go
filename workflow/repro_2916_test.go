package workflow

import (
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

func TestParallelWorkerNodePanicRepro(t *testing.T) {
	docs := NewFunctionNode("docs", func(agent.Context, any) ([]map[string]any, error) {
		// The second document has no title.
		return []map[string]any{{"title": "ADK"}, {}}, nil
	}, NodeConfig{})
	title := NewFunctionNode("title", func(_ agent.Context, doc map[string]any) (string, error) {
		return doc["title"].(string), nil
	}, NodeConfig{})
	titles, err := NewParallelWorker("titles", title, 0, NodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	wf, err := workflowagent.New(workflowagent.Config{Name: "wf", Edges: Chain(Start, docs, titles)})
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: wf, SessionService: session.InMemoryService(), AutoCreateSession: true})
	if err != nil {
		t.Fatal(err)
	}
	for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Logf("run error: %v", err)
		}
	}
}
