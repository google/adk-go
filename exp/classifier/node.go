// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package classifier

import (
	"cmp"
	"errors"
	"fmt"
	"iter"
	"maps"
	"math"
	"reflect"
	"slices"
	"strconv"
	"strings"

	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/workflowroute"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

// DefaultThreshold is the probability cutoff used by [Node] for [Binary]
// questions when [NodeConfig.Threshold] is nil.
const DefaultThreshold = 0.5

const routeQuestionName = "route"

func init() {
	workflowroute.Register(func(node any, out workflowroute.OutgoingSummary) error {
		if n, ok := node.(*Node); ok {
			return n.validateOutgoingEdges(out)
		}
		return nil
	})
}

var _ workflow.Node = (*Node)(nil)

// QuestionsProvider returns the named [Question] map to evaluate on a single
// [Node] activation. It receives a read-only view of the invocation context.
type QuestionsProvider func(ctx agent.ReadonlyContext) (map[string]Question, error)

// RouteSelector selects zero or more concrete workflow routes
// ([workflow.StringRoute], [workflow.BoolRoute], or [workflow.IntRoute]) from a
// classifier [Response]. Returning nil or an empty slice emits no route. Only
// answers for the requested question names are validated and saved to
// AnswerKey; ignore any extra keys in resp.Answers.
type RouteSelector func(ctx agent.ReadonlyContext, resp *Response) ([]workflow.Route, error)

// NodeConfig configures a workflow routing [Node] constructed with [NewNode].
// Set exactly one of Question, Questions, or QuestionsProvider.
type NodeConfig struct {
	// Name identifies the node within the workflow graph. Required.
	Name string
	// Description is an optional human-readable description of the node.
	Description string
	// NodeConfig holds workflow-level node settings such as Timeout and RetryConfig.
	NodeConfig workflow.NodeConfig
	// Classifier answers the node's question or questions on each activation. Required.
	Classifier Classifier
	// Question is a single [Choice] or [Binary] question whose answer selects
	// the route. [Score] questions are rejected because scores are continuous
	// rather than discrete route labels. Mutually exclusive with Questions and
	// QuestionsProvider, and cannot be combined with RouteQuestion or RouteFunc.
	Question Question
	// Threshold is the probability in [0, 1] at or above which a [Binary] route
	// question routes to workflow.BoolRoute(true). Nil defaults to
	// [DefaultThreshold] (0.5). Setting Threshold when routing is not driven by
	// a [Binary] question fails with [ErrInvalidQuestion].
	Threshold *float64
	// AnswerKey, when non-empty, stores the serialized answer map under this key
	// in session state via EventActions.StateDelta. For Question it stores the
	// single answer map; for Questions and QuestionsProvider it stores a map
	// keyed by question name containing each present requested answer.
	AnswerKey string
	// InputSchema and OutputSchema optionally validate and coerce the node's
	// input and output, matching [workflow.BaseNode].
	InputSchema  *jsonschema.Schema
	OutputSchema *jsonschema.Schema
	// Questions is a non-empty static map of named questions evaluated in a
	// single [Classifier.Classify] call. Mutually exclusive with Question and
	// QuestionsProvider. Empty question keys are rejected; [Score] questions are
	// allowed when not selected by RouteQuestion.
	Questions map[string]Question
	// QuestionsProvider dynamically produces the named questions evaluated on
	// each activation. Mutually exclusive with Question and Questions.
	QuestionsProvider QuestionsProvider
	// RouteQuestion names the [Choice] or [Binary] entry in Questions or the map
	// returned by QuestionsProvider whose answer selects the route. Empty means
	// unset. Mutually exclusive with RouteFunc and invalid with Question.
	RouteQuestion string
	// RouteFunc inspects the full classifier [Response] (including any
	// [RefusalAnswer]) to select zero or more concrete routes. Mutually
	// exclusive with RouteQuestion and invalid with Question.
	RouteFunc RouteSelector
	// Routes declares the concrete routes the node may emit when RouteFunc is
	// set or when RouteQuestion is paired with QuestionsProvider. Nil leaves the
	// routes undeclared (graph validation then requires workflow.Default or an
	// unconditional outgoing edge whenever routed edges exist). When non-nil,
	// Routes must be non-empty, contain only [workflow.StringRoute],
	// [workflow.BoolRoute], or [workflow.IntRoute], and have no cross-kind wire
	// collisions (such as IntRoute(1) with StringRoute("1")).
	Routes []workflow.Route
}

// Node is a [workflow.Node] that runs a [Classifier] over a single question or
// a named set of questions (static or returned by [QuestionsProvider]) in one
// call, optionally routing the workflow and saving answers to session state.
//
// For a [Choice] route question, the node emits the chosen label (matched by
// [workflow.StringRoute] or [workflow.MultiRoute]). For a [Binary] route
// question, it emits "true" when the probability is at or above Threshold and
// "false" otherwise (matched by [workflow.BoolRoute] or [workflow.MultiRoute]).
// For a [RouteSelector], it emits the unique wire strings of the returned
// concrete routes (or none when nil/empty). When neither RouteQuestion nor
// RouteFunc is set on a multi-question node, no route is emitted. The node
// always forwards the input it received as Event.Output so downstream nodes
// receive what the classifier evaluated.
//
// When the node has routed outgoing edges, [workflow.New] validates those edges
// against the node's known or declared routes using kind-aware matching. Routes
// are matched by kind even though the engine compares emitted routes as strings
// at run time, so cross-kind wire collisions (such as IntRoute(1) and
// StringRoute("1")) are rejected in Routes and on outgoing edges when Routes is
// nil. If the node emits no routes, any routed outgoing edge is rejected. If
// routes are dynamic and Routes is nil, [workflow.Default] or an unconditional
// edge is required. Otherwise every routed edge must match a valid route, and
// every valid route must be covered unless [workflow.Default] or an
// unconditional edge is present.
//
// The zero value is not usable; construct one with [NewNode]. A Node
// constructed with [NewNode] is safe for concurrent use across workflow runs.
type Node struct {
	workflow.BaseNode
	classifier        Classifier
	singleQuestion    bool
	question          Question            // normalized non-pointer Choice (with cloned Criteria) or Binary
	questions         map[string]Question // normalized cloned map for static multi-question nodes
	questionsProvider QuestionsProvider
	routeQuestion     string
	routeFunc         RouteSelector
	routesDeclared    bool
	routes            []workflowroute.Value
	routeSet          map[workflowroute.Value]struct{}
	threshold         float64
	thresholdSet      bool
	answerKey         string
}

// NewNode validates cfg and returns a workflow routing [Node], mirroring
// adk-python's ClassifierNode.
//
// Unlike adk-python, which raises ValidationError, GraphValidationError, or
// WorkflowDataError, Go returns [ErrInvalidNodeConfig] (wrapping
// [ErrInvalidQuestion] when a question or threshold applicability check fails),
// [ErrInvalidRoute] during [workflow.New] or when runtime routing produces an
// invalid or undeclared route, and [ErrInvalidInput], [ErrInvalidQuestion]
// (when [QuestionsProvider] returns invalid questions), or [ErrInvalidAnswer]
// at runtime.
func NewNode(cfg NodeConfig) (*Node, error) {
	if strings.TrimSpace(cfg.Name) == "" {
		return nil, fmt.Errorf("%w: Name must not be empty", ErrInvalidNodeConfig)
	}
	if cfg.Classifier == nil {
		return nil, fmt.Errorf("%w: Classifier must not be nil", ErrInvalidNodeConfig)
	}

	sourceCount := 0
	if cfg.Question != nil {
		sourceCount++
	}
	if cfg.Questions != nil {
		sourceCount++
	}
	if cfg.QuestionsProvider != nil {
		sourceCount++
	}
	if sourceCount == 0 {
		return nil, fmt.Errorf("%w: %w: set exactly one of Question, Questions, or QuestionsProvider", ErrInvalidNodeConfig, ErrInvalidQuestion)
	}
	if sourceCount > 1 {
		return nil, fmt.Errorf("%w: set only one of Question, Questions, or QuestionsProvider", ErrInvalidNodeConfig)
	}
	if cfg.RouteQuestion != "" && cfg.RouteFunc != nil {
		return nil, fmt.Errorf("%w: set at most one of RouteQuestion and RouteFunc", ErrInvalidNodeConfig)
	}
	if cfg.Question != nil && (cfg.RouteQuestion != "" || cfg.RouteFunc != nil) {
		return nil, fmt.Errorf("%w: RouteQuestion and RouteFunc only apply to Questions or QuestionsProvider", ErrInvalidNodeConfig)
	}

	var (
		singleNormalized Question
		clonedQuestions  map[string]Question
		staticRouteQ     Question
	)
	switch {
	case cfg.Question != nil:
		// Reject Score questions before per-field criteria checks so Score{} reports
		// an unsupported routing question type rather than a level-count error.
		if isScoreQuestion(cfg.Question) {
			return nil, fmt.Errorf(
				"%w: %w: Score questions cannot select a workflow route; use Choice or Binary",
				ErrInvalidNodeConfig, ErrInvalidQuestion,
			)
		}
		if err := ValidateQuestion(cfg.Question); err != nil {
			return nil, fmt.Errorf("%w: %w", ErrInvalidNodeConfig, err)
		}
		singleNormalized = cloneNodeQuestion(derefQuestion(cfg.Question))

	case cfg.Questions != nil:
		if len(cfg.Questions) == 0 {
			return nil, fmt.Errorf("%w: %w: Questions must contain at least one question", ErrInvalidNodeConfig, ErrInvalidQuestion)
		}
		clonedQuestions = make(map[string]Question, len(cfg.Questions))
		for _, name := range slices.Sorted(maps.Keys(cfg.Questions)) {
			if name == "" {
				return nil, fmt.Errorf("%w: %w: question name must not be empty", ErrInvalidNodeConfig, ErrInvalidQuestion)
			}
			if err := ValidateQuestion(cfg.Questions[name]); err != nil {
				return nil, fmt.Errorf("%w: question %q: %w", ErrInvalidNodeConfig, name, err)
			}
			clonedQuestions[name] = cloneNodeQuestion(derefQuestion(cfg.Questions[name]))
		}
		if cfg.RouteQuestion != "" {
			rq, ok := clonedQuestions[cfg.RouteQuestion]
			if !ok {
				return nil, fmt.Errorf("%w: %w: RouteQuestion %q is not in Questions", ErrInvalidNodeConfig, ErrInvalidQuestion, cfg.RouteQuestion)
			}
			if isScoreQuestion(rq) {
				return nil, fmt.Errorf(
					"%w: %w: Score questions cannot select a workflow route; use Choice or Binary",
					ErrInvalidNodeConfig, ErrInvalidQuestion,
				)
			}
			staticRouteQ = rq
		}
	}

	routesAreDeclared := cfg.RouteFunc != nil || (cfg.RouteQuestion != "" && cfg.QuestionsProvider != nil)
	var (
		declaredRoutes []workflowroute.Value
		routeSet       map[workflowroute.Value]struct{}
	)
	if cfg.Routes != nil {
		if !routesAreDeclared {
			return nil, fmt.Errorf("%w: Routes only applies with RouteFunc or with RouteQuestion on QuestionsProvider", ErrInvalidNodeConfig)
		}
		if len(cfg.Routes) == 0 {
			return nil, fmt.Errorf("%w: Routes must not be empty when non-nil", ErrInvalidNodeConfig)
		}
		routeSet = make(map[workflowroute.Value]struct{}, len(cfg.Routes))
		seenWire := make(map[string]workflowroute.Kind, len(cfg.Routes))
		for _, r := range cfg.Routes {
			val, wire, err := normalizeConcreteRoute(r, ErrInvalidNodeConfig)
			if err != nil {
				return nil, err
			}
			if prevKind, exists := seenWire[wire]; exists && prevKind != val.Kind {
				return nil, fmt.Errorf("%w: Routes contains colliding wire values of different kinds (%s)", ErrInvalidNodeConfig, val.Label)
			}
			seenWire[wire] = val.Kind
			routeSet[val] = struct{}{}
		}
		declaredRoutes = slices.SortedFunc(maps.Keys(routeSet), compareRouteValue)
	}

	var thresholdApplies bool
	switch {
	case cfg.RouteFunc != nil:
		thresholdApplies = false
	case cfg.Question != nil:
		_, thresholdApplies = singleNormalized.(Binary)
	case cfg.Questions != nil:
		_, thresholdApplies = staticRouteQ.(Binary)
	case cfg.QuestionsProvider != nil:
		thresholdApplies = cfg.RouteQuestion != ""
	}

	threshold := DefaultThreshold
	thresholdSet := false
	if cfg.Threshold != nil {
		if !thresholdApplies {
			return nil, fmt.Errorf(
				"%w: %w: Threshold only applies to Binary route questions",
				ErrInvalidNodeConfig, ErrInvalidQuestion,
			)
		}
		t := *cfg.Threshold
		if math.IsNaN(t) || t < 0 || t > 1 {
			return nil, fmt.Errorf("%w: Threshold must be a finite number in [0, 1]", ErrInvalidNodeConfig)
		}
		threshold = t
		thresholdSet = true
	}

	if cfg.AnswerKey != "" && strings.TrimSpace(cfg.AnswerKey) == "" {
		return nil, fmt.Errorf("%w: AnswerKey must not be whitespace-only", ErrInvalidNodeConfig)
	}

	var inputResolved *jsonschema.Resolved
	if cfg.InputSchema != nil {
		r, err := cfg.InputSchema.Resolve(nil)
		if err != nil {
			return nil, fmt.Errorf("%w: resolving InputSchema: %w", ErrInvalidNodeConfig, err)
		}
		inputResolved = r
	}
	var outputResolved *jsonschema.Resolved
	if cfg.OutputSchema != nil {
		r, err := cfg.OutputSchema.Resolve(nil)
		if err != nil {
			return nil, fmt.Errorf("%w: resolving OutputSchema: %w", ErrInvalidNodeConfig, err)
		}
		outputResolved = r
	}

	return &Node{
		BaseNode:          workflow.NewBaseNodeWithSchemas(cfg.Name, cfg.Description, cfg.NodeConfig, inputResolved, outputResolved),
		classifier:        cfg.Classifier,
		singleQuestion:    cfg.Question != nil,
		question:          singleNormalized,
		questions:         clonedQuestions,
		questionsProvider: cfg.QuestionsProvider,
		routeQuestion:     cfg.RouteQuestion,
		routeFunc:         cfg.RouteFunc,
		routesDeclared:    routesAreDeclared,
		routes:            declaredRoutes,
		routeSet:          routeSet,
		threshold:         threshold,
		thresholdSet:      thresholdSet,
		answerKey:         cfg.AnswerKey,
	}, nil
}

// ValidateInput checks that input is a valid non-nil classifier input (see
// [ValidateInput]) and, when InputSchema is set, validates and coerces it
// against the schema. Under InputSchema, a [genai.Content] or [*genai.Content]
// input is validated using its non-thought text, parsed as JSON when the
// schema expects a non-string shape and the text parses, as adk-python's
// validate_node_data does for typed schemas; the classifier then receives that
// text or JSON rather than the Content. A Content with a nil or non-text part
// fails with [ErrInvalidInput] under InputSchema, whereas adk-python drops
// such parts. Without InputSchema, the Content is passed through unchanged.
//
// Like [workflow.BaseNode], ValidateInput returns the underlying error; the
// workflow engine wraps it in [workflow.ErrInputValidation] so
// [workflow.DefaultRetryConfig] does not retry it.
func (n *Node) ValidateInput(input any) (any, error) {
	if n == nil || n.classifier == nil {
		return nil, fmt.Errorf("%w: Node must be constructed with NewNode", ErrInvalidNodeConfig)
	}
	if input == nil {
		return nil, fmt.Errorf("%w: no input to classify", ErrInvalidInput)
	}
	// Check the raw input before schema coercion: coercion JSON-round-trips
	// values into plain maps and slices, which would carry a []*genai.Content
	// history or the thought parts of a Content past ValidateInput.
	if err := ValidateInput(input); err != nil {
		return nil, err
	}
	if n.InputSchema() == nil {
		return input, nil
	}
	toValidate := input
	if content := contentInput(input); content != nil {
		payload, err := contentSchemaPayload(content)
		if err != nil {
			return nil, err
		}
		toValidate = payload
	}
	validated, err := n.BaseNode.ValidateInput(toValidate)
	if err != nil {
		return nil, err
	}
	// Coercion can produce nil, a bare number, or a boolean, none of which is
	// classifier input.
	if err := ValidateInput(validated); err != nil {
		return nil, err
	}
	return validated, nil
}

// contentInput returns input as a *genai.Content when it is one, by value or
// pointer, and nil otherwise.
func contentInput(input any) *genai.Content {
	switch v := input.(type) {
	case *genai.Content:
		return v
	case genai.Content:
		return &v
	default:
		return nil
	}
}

// contentSchemaPayload returns the text a Content contributes to InputSchema
// validation: its non-thought text parts joined, as adk-python's
// extract_text_from_content does. Unlike adk-python, which drops non-text
// parts silently, contentSchemaPayload fails with [ErrInvalidInput] if any
// part (thought or not) carries a non-text field, so an InputSchema never
// discards multimodal input unnoticed. The field check matches isNonTextPart
// in exp/classifier/typesafe.
func contentSchemaPayload(content *genai.Content) (string, error) {
	var b strings.Builder
	for _, part := range content.Parts {
		if part == nil {
			return "", fmt.Errorf("%w: InputSchema applies to text and JSON input; the Content has a nil part", ErrInvalidInput)
		}
		rest := *part
		rest.Text = ""
		rest.Thought = false
		rest.PartMetadata = nil
		rest.ThoughtSignature = nil
		if !reflect.ValueOf(rest).IsZero() {
			return "", fmt.Errorf("%w: InputSchema applies to text and JSON input; the Content has a non-text part", ErrInvalidInput)
		}
		if part.Thought {
			continue
		}
		b.WriteString(part.Text)
	}
	return b.String(), nil
}

// Run classifies input against the node's configured question, static Questions
// map, or dynamically supplied [QuestionsProvider] map and yields a single
// event whose Output is input. Run expects input that the workflow scheduler
// has already passed through [Node.ValidateInput] and does not apply
// InputSchema itself, since coercing a string through the schema a second time
// can change it; a caller that invokes Run directly therefore gets no
// InputSchema validation. Run still checks that input is a non-nil classifier
// input (see [ValidateInput]) and wraps a failure in
// [workflow.ErrInputValidation].
//
// Errors returned by [QuestionsProvider] pass through unwrapped from
// [workflow.ErrInputValidation] so transient failures remain retryable under
// [workflow.DefaultRetryConfig]. Invalid provider output (empty maps, empty
// keys, invalid questions, missing or Score RouteQuestion, or a Threshold on a
// non-Binary RouteQuestion) and classifier errors satisfying [ErrInvalidInput]
// or [ErrInvalidQuestion] are wrapped in [workflow.ErrInputValidation] so they
// are not retried.
func (n *Node) Run(ctx agent.Context, input any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		if n == nil || n.classifier == nil {
			yield(nil, fmt.Errorf("%w: Node must be constructed with NewNode", ErrInvalidNodeConfig))
			return
		}
		if ctx == nil {
			yield(nil, fmt.Errorf("classifier.Node.Run: nil context for node %q", n.Name()))
			return
		}
		if err := ValidateInput(input); err != nil {
			yield(nil, fmt.Errorf("%w for node %q: %w", workflow.ErrInputValidation, n.Name(), err))
			return
		}

		roCtx := icontext.NewReadonlyContext(ctx)
		names, normalizedQuestions, callQuestions, err := n.prepareQuestions(roCtx)
		if err != nil {
			yield(nil, err)
			return
		}

		// A Classify invocation counts as one model call against the
		// invocation's MaxLLMCalls budget, charged before Classify runs.
		// The unit is per Classify call for every Classifier implementation:
		// LLMClassifier makes exactly one model request per Classify, while
		// typesafe may make up to its MaxAttempts and a custom Classifier
		// may make none. Without this charge, a classifier that keeps
		// routing back to itself would loop forever within one invocation.
		if err := runconfig.FromContext(ctx).IncrementAndEnforceLLMCallsLimit(); err != nil {
			yield(nil, fmt.Errorf("node %q: %w", n.Name(), err))
			return
		}

		// Unlike adk-python's _run_impl (which converts BaseModel inputs to
		// dicts), Go's Classifier.Classify accepts JSON-serializable structs
		// directly.
		resp, err := n.classifier.Classify(ctx, input, callQuestions)
		if err != nil {
			// The classifier rejecting the input or the node's question fails
			// the same way on every attempt, and ErrInputValidation is the only
			// error workflow.DefaultRetryConfig does not retry.
			if errors.Is(err, ErrInvalidInput) || errors.Is(err, ErrInvalidQuestion) {
				yield(nil, fmt.Errorf("%w for node %q: %w", workflow.ErrInputValidation, n.Name(), err))
				return
			}
			yield(nil, fmt.Errorf("node %q: %w", n.Name(), err))
			return
		}
		if resp == nil {
			yield(nil, fmt.Errorf("%w: node %q: classifier returned nil response", ErrInvalidAnswer, n.Name()))
			return
		}
		// Unlike adk-python, validate probability and confidence bounds at
		// runtime so AnswerKey state maps stay valid JSON across all custom
		// Classifier implementations.
		for _, name := range names {
			ans := resp.Answers[name]
			if ans == nil {
				continue
			}
			if err := ValidateAnswer(ans); err != nil {
				yield(nil, fmt.Errorf("%w: node %q", err, n.Name()))
				return
			}
		}

		routedName := ""
		if n.singleQuestion {
			routedName = routeQuestionName
		} else if n.routeQuestion != "" {
			routedName = n.routeQuestion
		}
		if routedName != "" && resp.Answers[routedName] == nil {
			yield(nil, fmt.Errorf("%w: node %q: classifier returned no answer", ErrInvalidAnswer, n.Name()))
			return
		}

		// Snapshot AnswerKey before calling RouteFunc so mutating resp.Answers
		// inside the callback cannot bypass validation or cause a panic. Emit
		// StateDelta only after routing succeeds.
		var stateVal any
		if n.answerKey != "" {
			if n.singleQuestion {
				stateVal = answerToStateMap(resp.Answers[routeQuestionName])
			} else {
				snapshot := make(map[string]any, len(names))
				for _, name := range names {
					if ans := resp.Answers[name]; ans != nil {
						snapshot[name] = answerToStateMap(ans)
					}
				}
				stateVal = snapshot
			}
		}

		emitted, err := n.selectRoutes(roCtx, resp, routedName, normalizedQuestions)
		if err != nil {
			yield(nil, err)
			return
		}

		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Output = input
		ev.Routes = emitted
		if n.answerKey != "" {
			ev.Actions.StateDelta = map[string]any{n.answerKey: stateVal}
		}
		yield(ev, nil)
	}
}

func (n *Node) prepareQuestions(roCtx agent.ReadonlyContext) ([]string, map[string]Question, map[string]Question, error) {
	if n.singleQuestion {
		norm := map[string]Question{routeQuestionName: n.question}
		call := map[string]Question{routeQuestionName: cloneNodeQuestion(n.question)}
		return []string{routeQuestionName}, norm, call, nil
	}
	if n.questions != nil {
		names := slices.Sorted(maps.Keys(n.questions))
		call := make(map[string]Question, len(names))
		for _, name := range names {
			call[name] = cloneNodeQuestion(n.questions[name])
		}
		return names, n.questions, call, nil
	}
	provided, err := n.questionsProvider(roCtx)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("node %q: questions provider: %w", n.Name(), err)
	}
	if len(provided) == 0 {
		return nil, nil, nil, fmt.Errorf("%w for node %q: %w: questions provider returned no questions", workflow.ErrInputValidation, n.Name(), ErrInvalidQuestion)
	}
	names := slices.Sorted(maps.Keys(provided))
	norm := make(map[string]Question, len(names))
	call := make(map[string]Question, len(names))
	for _, name := range names {
		if name == "" {
			return nil, nil, nil, fmt.Errorf("%w for node %q: %w: question name must not be empty", workflow.ErrInputValidation, n.Name(), ErrInvalidQuestion)
		}
		if err := ValidateQuestion(provided[name]); err != nil {
			return nil, nil, nil, fmt.Errorf("%w for node %q: question %q: %w", workflow.ErrInputValidation, n.Name(), name, err)
		}
		cloned := cloneNodeQuestion(derefQuestion(provided[name]))
		norm[name] = cloned
		call[name] = cloneNodeQuestion(cloned)
	}
	if n.routeQuestion != "" {
		rq, ok := norm[n.routeQuestion]
		if !ok {
			return nil, nil, nil, fmt.Errorf("%w for node %q: %w: RouteQuestion %q is not in provided questions", workflow.ErrInputValidation, n.Name(), ErrInvalidQuestion, n.routeQuestion)
		}
		if isScoreQuestion(rq) {
			return nil, nil, nil, fmt.Errorf("%w for node %q: %w: Score questions cannot select a workflow route; use Choice or Binary", workflow.ErrInputValidation, n.Name(), ErrInvalidQuestion)
		}
		if n.thresholdSet {
			if _, isBin := rq.(Binary); !isBin {
				return nil, nil, nil, fmt.Errorf("%w for node %q: %w: Threshold only applies to Binary route questions", workflow.ErrInputValidation, n.Name(), ErrInvalidQuestion)
			}
		}
	}
	return names, norm, call, nil
}

func (n *Node) selectRoutes(
	roCtx agent.ReadonlyContext,
	resp *Response,
	routedName string,
	normalizedQuestions map[string]Question,
) ([]string, error) {
	if n.routeFunc != nil {
		selected, err := n.routeFunc(roCtx, resp)
		if err != nil {
			return nil, fmt.Errorf("node %q: route selector: %w", n.Name(), err)
		}
		var emitted []string
		seenWire := make(map[string]struct{}, len(selected))
		for _, r := range selected {
			val, wire, err := normalizeConcreteRoute(r, ErrInvalidRoute)
			if err != nil {
				return nil, fmt.Errorf("%w: node %q", err, n.Name())
			}
			if len(n.routeSet) > 0 {
				if _, ok := n.routeSet[val]; !ok {
					// Do not echo the returned route because it may derive from model output.
					return nil, fmt.Errorf("%w: node %q: route selector returned an undeclared route", ErrInvalidRoute, n.Name())
				}
			}
			if _, dup := seenWire[wire]; dup {
				continue
			}
			seenWire[wire] = struct{}{}
			emitted = append(emitted, wire)
		}
		return emitted, nil
	}
	if routedName == "" {
		return nil, nil
	}
	val, wire, err := n.routeForAnswer(resp.Answers[routedName], normalizedQuestions[routedName])
	if err != nil {
		return nil, err
	}
	if len(n.routeSet) > 0 {
		if _, ok := n.routeSet[val]; !ok {
			return nil, fmt.Errorf("%w: node %q: classifier selected an undeclared route", ErrInvalidRoute, n.Name())
		}
	}
	return []string{wire}, nil
}

func (n *Node) routeForAnswer(ans Answer, q Question) (workflowroute.Value, string, error) {
	deref := derefNodeAnswer(ans)
	if _, refused := deref.(RefusalAnswer); refused {
		return workflowroute.Value{}, "", fmt.Errorf("%w: node %q: classifier declined to answer", ErrInvalidAnswer, n.Name())
	}
	switch q := q.(type) {
	case Choice:
		ca, ok := deref.(ChoiceAnswer)
		if !ok {
			return workflowroute.Value{}, "", fmt.Errorf(
				"%w: node %q: classifier returned a %s answer to a choice question",
				ErrInvalidAnswer, n.Name(), answerTypeName(deref),
			)
		}
		if _, valid := q.Criteria[ca.Choice]; !valid {
			// Unlike adk-python's _route_for, do not echo ca.Choice in the
			// error message because it is model output.
			return workflowroute.Value{}, "", fmt.Errorf(
				"%w: node %q: classifier chose a label outside declared criteria",
				ErrInvalidAnswer, n.Name(),
			)
		}
		return workflowroute.Value{Kind: workflowroute.KindString, Label: strconv.Quote(ca.Choice)}, ca.Choice, nil

	default:
		ba, ok := deref.(BinaryAnswer)
		if !ok {
			return workflowroute.Value{}, "", fmt.Errorf(
				"%w: node %q: classifier returned a %s answer to a binary question",
				ErrInvalidAnswer, n.Name(), answerTypeName(deref),
			)
		}
		wire := strconv.FormatBool(ba.Probability >= n.threshold)
		return workflowroute.Value{Kind: workflowroute.KindBool, Label: wire}, wire, nil
	}
}

func (n *Node) validRoutes() []workflowroute.Value {
	if n.routesDeclared {
		return n.routes
	}
	var rq Question
	if n.singleQuestion {
		rq = n.question
	} else if n.routeQuestion != "" && n.questions != nil {
		rq = n.questions[n.routeQuestion]
	}
	if rq == nil {
		return nil
	}
	if q, ok := rq.(Choice); ok {
		keys := slices.Sorted(maps.Keys(q.Criteria))
		vals := make([]workflowroute.Value, len(keys))
		for i, k := range keys {
			vals[i] = workflowroute.Value{Kind: workflowroute.KindString, Label: strconv.Quote(k)}
		}
		return vals
	}
	return []workflowroute.Value{
		{Kind: workflowroute.KindBool, Label: "false"},
		{Kind: workflowroute.KindBool, Label: "true"},
	}
}

func (n *Node) validateOutgoingEdges(out workflowroute.OutgoingSummary) error {
	if n.classifier == nil {
		return fmt.Errorf("%w: Node must be constructed with NewNode", ErrInvalidNodeConfig)
	}
	if len(out.Routes) == 0 {
		return nil
	}

	hasFallback := out.HasDefault || out.HasUnrouted
	if n.routesDeclared && len(n.routes) == 0 {
		if !hasFallback {
			return fmt.Errorf(
				"%w: graph validation failed: classifier node %q selects routes at run time without declared Routes; declare Routes, or add workflow.Default or an unconditional edge",
				ErrInvalidRoute, n.Name(),
			)
		}
		sorted := slices.Clone(out.Routes)
		slices.SortFunc(sorted, compareRouteValue)
		seenWire := make(map[string]workflowroute.Value, len(sorted))
		for _, r := range sorted {
			wire, ok := wireForRouteValue(r)
			if !ok {
				continue
			}
			if prev, exists := seenWire[wire]; exists && prev.Kind != r.Kind {
				return fmt.Errorf(
					"%w: graph validation failed: classifier node %q has outgoing edges with colliding wire values of different kinds (%s and %s)",
					ErrInvalidRoute, n.Name(), prev.Label, r.Label,
				)
			}
			seenWire[wire] = r
		}
		return nil
	}

	valid := n.validRoutes()
	if len(valid) == 0 {
		unknownSet := make(map[workflowroute.Value]struct{}, len(out.Routes))
		for _, r := range out.Routes {
			unknownSet[r] = struct{}{}
		}
		unknown := routeLabels(slices.SortedFunc(maps.Keys(unknownSet), compareRouteValue))
		return fmt.Errorf(
			"%w: graph validation failed: classifier node %q emits no routes, so edges for [%s] never fire; set RouteQuestion or RouteFunc, or use unrouted edges",
			ErrInvalidRoute, n.Name(), strings.Join(unknown, ", "),
		)
	}

	seen := make(map[workflowroute.Value]bool, len(valid))
	validLabels := make([]string, len(valid))
	for i, v := range valid {
		seen[v] = false
		validLabels[i] = v.Label
	}
	unknownSet := make(map[workflowroute.Value]struct{})
	for _, r := range out.Routes {
		if _, ok := seen[r]; !ok {
			unknownSet[r] = struct{}{}
			continue
		}
		seen[r] = true
	}
	if len(unknownSet) > 0 {
		unknown := routeLabels(slices.SortedFunc(maps.Keys(unknownSet), compareRouteValue))
		return fmt.Errorf(
			"%w: graph validation failed: classifier node %q has edges for routes it never emits: [%s] (valid routes: [%s])",
			ErrInvalidRoute, n.Name(), strings.Join(unknown, ", "), strings.Join(validLabels, ", "),
		)
	}
	if !hasFallback {
		var missing []string
		for _, v := range valid {
			if !seen[v] {
				missing = append(missing, v.Label)
			}
		}
		if len(missing) > 0 {
			return fmt.Errorf(
				"%w: graph validation failed: classifier node %q has no edge for routes [%s]; add an edge for each, workflow.Default, or an unconditional edge",
				ErrInvalidRoute, n.Name(), strings.Join(missing, ", "),
			)
		}
	}
	return nil
}

// normalizeConcreteRoute accepts only concrete value routes using a type switch
// so slice-backed types such as workflow.MultiRoute[T] never trigger an
// interface-equality panic.
func normalizeConcreteRoute(r workflow.Route, sentinel error) (workflowroute.Value, string, error) {
	switch v := r.(type) {
	case workflow.StringRoute:
		s := string(v)
		return workflowroute.Value{Kind: workflowroute.KindString, Label: strconv.Quote(s)}, s, nil
	case workflow.BoolRoute:
		s := strconv.FormatBool(bool(v))
		return workflowroute.Value{Kind: workflowroute.KindBool, Label: s}, s, nil
	case workflow.IntRoute:
		s := strconv.Itoa(int(v))
		return workflowroute.Value{Kind: workflowroute.KindInt, Label: s}, s, nil
	default:
		return workflowroute.Value{}, "", fmt.Errorf("%w: route must be a workflow.StringRoute, workflow.BoolRoute, or workflow.IntRoute", sentinel)
	}
}

func compareRouteValue(a, b workflowroute.Value) int {
	return cmp.Or(cmp.Compare(a.Kind, b.Kind), cmp.Compare(a.Label, b.Label))
}

func wireForRouteValue(v workflowroute.Value) (string, bool) {
	switch v.Kind {
	case workflowroute.KindString:
		s, err := strconv.Unquote(v.Label)
		return s, err == nil
	case workflowroute.KindBool, workflowroute.KindInt:
		return v.Label, true
	default:
		return "", false
	}
}

func routeLabels(vals []workflowroute.Value) []string {
	labels := make([]string, len(vals))
	for i, v := range vals {
		labels[i] = v.Label
	}
	return labels
}

func isScoreQuestion(q Question) bool {
	switch v := q.(type) {
	case Score:
		return true
	case *Score:
		return v != nil
	default:
		return false
	}
}

// derefQuestion returns the value form of a pointer question so type switches
// need only handle Choice, Binary, and Score.
func derefQuestion(q Question) Question {
	switch v := q.(type) {
	case *Choice:
		return *v
	case *Binary:
		return *v
	case *Score:
		return *v
	default:
		return q
	}
}

func cloneNodeQuestion(q Question) Question {
	switch v := q.(type) {
	case Choice:
		return Choice{
			Instructions: v.Instructions,
			Criteria:     maps.Clone(v.Criteria),
		}
	case Score:
		return Score{
			Instructions: v.Instructions,
			Criteria:     slices.Clone(v.Criteria),
		}
	default:
		return q
	}
}

func derefNodeAnswer(a Answer) Answer {
	switch v := a.(type) {
	case *ChoiceAnswer:
		return *v
	case *BinaryAnswer:
		return *v
	case *ScoreAnswer:
		return *v
	case *RefusalAnswer:
		return *v
	default:
		return a
	}
}

func answerTypeName(a Answer) string {
	switch a.(type) {
	case ChoiceAnswer:
		return "choice"
	case BinaryAnswer:
		return "binary"
	case ScoreAnswer:
		return "score"
	case RefusalAnswer:
		return "refusal"
	default:
		return "unknown"
	}
}

// answerToStateMap converts a validated [Answer] to a fresh JSON-compatible
// map[string]any matching adk-python's answer.model_dump() and the
// map[string]any layout produced by encoding/json in persistent session services.
func answerToStateMap(ans Answer) map[string]any {
	switch a := derefNodeAnswer(ans).(type) {
	case ChoiceAnswer:
		probs := make(map[string]any, len(a.Probabilities))
		for k, p := range a.Probabilities {
			probs[k] = p
		}
		var conf any
		if a.Confidence != nil {
			conf = *a.Confidence
		}
		return map[string]any{
			"type":          "choice",
			"choice":        a.Choice,
			"probabilities": probs,
			"confidence":    conf,
		}
	case BinaryAnswer:
		var conf any
		if a.Confidence != nil {
			conf = *a.Confidence
		}
		return map[string]any{
			"type":        "binary",
			"probability": a.Probability,
			"confidence":  conf,
		}
	case ScoreAnswer:
		probs := make(map[string]any, len(a.Probabilities))
		for level, p := range a.Probabilities {
			probs[strconv.Itoa(level)] = p
		}
		var conf any
		if a.Confidence != nil {
			conf = *a.Confidence
		}
		return map[string]any{
			"type":          "score",
			"score":         a.Score,
			"probabilities": probs,
			"confidence":    conf,
		}
	case RefusalAnswer:
		return map[string]any{"type": "refusal"}
	default:
		panic(fmt.Sprintf("classifier: unsupported answer type %T", a))
	}
}
