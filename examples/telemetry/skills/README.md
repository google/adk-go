# Did the agent load the skill?

A weather agent finishes its turn and the skill load counter goes up. Did it
read the instructions? Try a misspelled skill name and compare the tool span
with the counter.

- **Concept:** Inspect `SkillToolset` calls with local OpenTelemetry providers.
- **Needs LLM?** No. A scripted model requests one tool call per command.
- **Needs a collector?** No. The console prints a summary on exit.

## Goal

Decide whether to check the skill name or a file inside the skill, even when
the agent gives the same reply in both cases.

## Requirements

Use the Go version in [go.mod](../../../go.mod) or newer. Once Go has downloaded
the dependencies, the sample runs offline without credentials. Run from this
directory so it can find the [weather skill](../../skills/skills/weather/SKILL.md).

## How it works

```mermaid
sequenceDiagram
    actor User
    participant Console
    participant Agent
    participant Skills as SkillToolset
    participant Local as Local telemetry

    Note over Console,Local: Startup
    Console->>Local: Install span recorder and metric reader
    Note over User,Local: One turn
    User->>Console: Send a command
    Console->>Agent: Run the scripted model
    Agent->>Skills: Load instructions or read a reference
    Skills-->>Agent: Return content or a tool error
    Agent->>Local: Record tool span and duration
    Agent-->>Console: Turn complete.
    Note over Console,Local: On exit, after invocation metrics are recorded
    Console->>Local: Collect before reader shutdown
    Local-->>User: Print tool spans and metric points
```

The model always ends the turn after the tool responds. The summary comes from
ADK's telemetry. Each reference command goes straight to `load_skill_resource`
so you can measure that operation in isolation.

## Running the sample

From the repository root, run each case in a fresh process to keep the totals
separate. The pipe closes after one line, which ends the console session.

```bash
cd examples/telemetry/skills
unset ADK_EXPERIMENTAL_TELEMETRY ADK_EXPERIMENTAL_TELEMETRY_FEATURES
unset ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN

for command in load missing-skill missing-reference reference; do
  printf '%s\n' "$command" | go run .
done
```

Repeat the loop after `export ADK_EXPERIMENTAL_TELEMETRY_FEATURES=skills`,
then again with `export ADK_EXPERIMENTAL_TELEMETRY_FEATURES=workflow,skills`.

| Variable | Required | Meaning |
|---|---|---|
| `ADK_EXPERIMENTAL_TELEMETRY_FEATURES` | No | Off by default. `skills` enables the load counter and agent histogram. Adding `workflow` enables the workflow skill histogram too. |
| `ADK_EXPERIMENTAL_TELEMETRY` | No | `true` or `1` enables all experimental metrics and takes precedence over the list. |
| `ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN` | No | Leave unset for the default `otel_semconv_1_44` schema used here. |
| `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` | No | The sample clears this setting to disable message capture. |

## Example session

These are the deterministic summaries from local runs with `workflow,skills`.
`...` omits the console prompts, reply and exit message in each run.

```text
$ printf 'load\n' | go run .
...
execute_tool load_skill status=Unset gen_ai.skill.name="weather" gen_ai.skill.description="A skill to check weather in different countries."
adk.experimental.invoke_agent.skill.loads sum=1
adk.experimental.invoke_workflow.skill.loads sum=1
adk.experimental.skill.loads total=1 gen_ai.skill.name="weather"
gen_ai.execute_tool.duration count=1 gen_ai.tool.name="load_skill"
gen_ai.invoke_agent.tool_calls sum=1

$ printf 'missing-skill\n' | go run .
...
execute_tool load_skill status=Error gen_ai.skill.name="weathr" error.type="SKILL_NOT_FOUND"
adk.experimental.invoke_agent.skill.loads sum=1
adk.experimental.invoke_workflow.skill.loads sum=1
adk.experimental.skill.loads total=1 gen_ai.skill.name="<hallucinated>" error.type="SKILL_NOT_FOUND"
gen_ai.execute_tool.duration count=1 gen_ai.tool.name="load_skill" error.type="SKILL_NOT_FOUND"
gen_ai.invoke_agent.tool_calls sum=1

$ printf 'missing-reference\n' | go run .
...
execute_tool load_skill_resource status=Error gen_ai.skill.name="weather" gen_ai.skill.resource.name="references/missing.json" error.type="RESOURCE_NOT_FOUND"
adk.experimental.invoke_agent.skill.loads sum=0
adk.experimental.invoke_workflow.skill.loads sum=0
gen_ai.execute_tool.duration count=1 gen_ai.tool.name="load_skill_resource" error.type="RESOURCE_NOT_FOUND"
gen_ai.invoke_agent.tool_calls sum=1
```

## What it shows

- Start with `execute_tool`. The successful load includes the weather skill's
  description. `SKILL_NOT_FOUND` points to the typo `weathr`. The counter counts
  both attempts and groups unconfirmed names under `<hallucinated>`.
- `RESOURCE_NOT_FOUND` points to the path inside `weather`. Try `reference` to
  read `references/weather_us.json` successfully. Both reads have one tool
  call, no load counter point and a measured zero in the skill histograms.
- With experiments off, the tool span and duration still identify the failure.
  `count` counts duration observations. `sum` adds the calls or loads recorded
  in a histogram. The agent and workflow sums agree here because only one agent runs.

## Notes

Skill names, descriptions and paths can appear even with message capture off.
Use synthetic data. A successful load alone cannot tell you whether a model
followed the instructions.
