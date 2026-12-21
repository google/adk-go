# OpenAPI toolset

An agent whose tools are generated from three OpenAPI 3 specs by
`openapitoolset.New`. The weather and pet store APIs are served by a small
in-memory backend that the example starts on a local port; the random dog tool
calls the public https://random.dog API.

- **Concept:** turn an OpenAPI spec into one tool per operation.
- **Needs LLM?** Yes for `go run`. Set `GOOGLE_API_KEY`. The tests use a
  scripted model and need no key.

## The APIs

| Spec | Tools | Exercises |
|---|---|---|
| [`specs/weather.yaml`](specs/weather.yaml) (simple) | `weather_get_current_weather` | One unauthenticated `GET`, a required query parameter, an optional enum |
| [`specs/petstore.yaml`](specs/petstore.yaml) (complex) | `petstore_list_pets`, `petstore_get_pet_by_id`, `petstore_place_order`, `petstore_get_health` | An API-key-protected backend (the spec's `security` is documentation only), an array query parameter, a required parameter with a default, a path parameter, a `$ref` JSON request body with a nested object, a JSON array response, a `text/plain` response, and HTTP errors |
| [`specs/randomdog.yaml`](specs/randomdog.yaml) (public) | `randomdog_get_random_dog` | A real external API, `GET /woof.json`, with optional array query parameters `include` and `filter` sent comma-separated (`explode: false`) |

Each toolset gets a `ToolNamePrefix`, so the APIs can share one agent. The
toolset does not authenticate requests, so the pet store toolset is given a
`HeaderProvider` that sets the `X-API-Key` header on every request. The shared
HTTP client follows up to 10 redirects; the toolset requires a `CheckRedirect`,
and net/http applies its own limit only without one. The key goes along to the
host a redirect points at; returning `http.ErrUseLastResponse` from
`CheckRedirect` refuses redirects instead, as adk-python does.

To make a tool from one operation without a spec, or to send an operation to a
server of its own, see [`resttool`](resttool/README.md), which uses
`openapitoolset.NewRESTAPITool`.

## How it works

```mermaid
sequenceDiagram
    actor User
    participant Main as main.go
    participant Tools as openapitoolset
    participant Model as Gemini
    participant API as local backend or random.dog

    Note over Main,API: startup
    Main->>API: start the weather and pet store backend on 127.0.0.1
    Main->>Tools: New for weather.yaml, petstore.yaml with a HeaderProvider, randomdog.yaml
    Tools-->>Main: three toolsets, one tool per operation
    Main->>Main: llmagent.New with the three toolsets

    Note over User,API: each turn
    User->>Main: Which cats are for sale?
    Main->>Model: prompt and the generated function declarations
    Model-->>Main: call petstore_list_pets with tags cat
    Main->>Tools: run the tool
    Tools->>API: GET /pets?tags=cat with X-API-Key
    API-->>Tools: 200 and a JSON array
    Tools-->>Main: the array as the function response
    Main->>Model: function response
    Model-->>Main: answer
    Main-->>User: Tom for $80, Grumpy for $60
```

1. `main` starts the in-memory weather and pet store backend on a free local
   port and fills that address into the two specs' server URL.
2. `openapitoolset.New` parses each spec and makes one tool per operation; the
   pet store toolset adds the API key to every request through its
   `HeaderProvider`.
3. On each turn the model sees the generated declarations and calls a tool;
   the tool sends the HTTP request and hands the decoded response back to the
   model as the function response.

## Running the sample

```bash
go run ./examples/openapi console
```

Example queries:

```text
What's the weather in Paris in metric units?
Which cats are for sale?
Order pet 2 to 1 Main St, Springfield.
Is the pet store up?
Show me a random dog video.
```

## Example session

Real output from `gemini-flash-latest` with the five queries above piped to
stdin, so they are not echoed after `User ->`. The model's wording and the
random.dog URL will differ; the pet store data comes from the local backend
and does not.

```text
$ printf '%s\n' "What's the weather in Paris in metric units?" \
    "Which cats are for sale?" "Order pet 2 to 1 Main St, Springfield." \
    "Is the pet store up?" "Show me a random dog video." \
  | go run ./examples/openapi console


User -> 
Agent -> The current weather in Paris is partly cloudy with a temperature of 18°C.
User -> 
Agent -> Here are the cats currently for sale:

1. **Tom** (ID: 2) – $80 (Tags: cat, friendly)
2. **Grumpy** (ID: 3) – $60 (Tags: cat)
User -> 
Agent -> Your order has been placed successfully!

**Order Details:**
- **Order ID:** 1
- **Pet ID:** 2 (Tom)
- **Quantity:** 1
- **Shipping Address:** 1 Main St, Springfield
- **Status:** Placed
User -> 
Agent -> Yes, the pet store is currently up and operational!
User -> 
Agent -> Here is a random dog video:
https://random.dog/ee34fcd4-0c58-4cdf-a658-900fc40c7c39.mp4
User -> 
EOF detected, exiting...
```

## Tests

```bash
go test ./examples/openapi
```

`main_test.go` runs the example agent through a runner with a scripted model.
The generated tools send real HTTP requests to the backend, which records them,
and each test checks three things: the function declarations the model was
offered, the requests the backend received (method, path, query, API key,
body), and the function responses handed back to the model. One test points the
toolset at a backend that expects a different key and checks that the 401
reaches the model as an error rather than ending the run.

The random dog tests point the toolset at the local backend, which stands in
for `/woof.json`, so the tests make no network calls.
