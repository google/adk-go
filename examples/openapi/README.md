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
`HeaderProvider` that sets the `X-API-Key` header on every request.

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
for `/woof.json`. `TestRandomDogLive` calls the real API and is skipped unless
`OPENAPI_EXAMPLE_LIVE=1` is set:

```bash
OPENAPI_EXAMPLE_LIVE=1 go test ./examples/openapi -run Live
```
