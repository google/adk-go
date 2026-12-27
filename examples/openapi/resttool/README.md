# REST API tools from single OpenAPI operations

An agent whose two tools are made with `openapitoolset.NewRESTAPITool`, one
OpenAPI operation at a time, with no spec around them. Each tool sends its
requests to its own server: exchange rates come from one local backend,
invoices from another that requires an API key.

- **Concept:** make a tool from one OpenAPI Operation object and an endpoint.
- **Needs LLM?** Yes for `go run`. Set `GOOGLE_API_KEY`. The tests use a
  scripted model and need no key.

Use `NewRESTAPITool` instead of `openapitoolset.New` when there is no whole
spec to load, or when only a few operations are wanted, or when an operation
must go to a server other than the first server at the root of its spec
(`New` sends every tool there). For a whole spec, see
[`examples/openapi`](../README.md).

## The tools

| Tool | Endpoint | Operation given as | Exercises |
|---|---|---|---|
| `get_exchange_rate` | `GET {rates}/rates/{base}` | A Go `map[string]any` literal in `main.go` | A required path parameter, an optional array query parameter sent comma-separated (`explode: false`), no authentication |
| `create_invoice` | `POST {billing}/invoices` | [`operations/create_invoice.json`](operations/create_invoice.json), decoded into a `map[string]any` | A JSON request body whose properties become the tool's arguments, an `X-API-Key` header from a `HeaderProvider`, a `201` response |

`RESTAPIToolConfig` holds what a spec would otherwise supply:

- `Name` and `Description` name the tool for the model. The operation's
  `operationId` does not name it; it only titles the argument schema
  (`getExchangeRate_Arguments`).
- `Endpoint` gives the base URL, the path template and the method.
- `Operation` is used as given: `$ref` references in it are not resolved, and
  its `security` requirement is not consulted, so the billing tool adds its
  key through `HeaderProvider`.
- `HTTPClient` is required and must set `CheckRedirect`. This example refuses
  redirects by returning `http.ErrUseLastResponse`, as adk-python does.

## How it works

```mermaid
sequenceDiagram
    actor User
    participant Main as main.go
    participant Tools as RESTAPITool
    participant Model as Gemini
    participant Rates as rates backend
    participant Billing as billing backend

    Note over Main,Billing: startup
    Main->>Rates: start on 127.0.0.1
    Main->>Billing: start on another port, X-API-Key required
    Main->>Tools: NewRESTAPITool for get_exchange_rate (Go map) and create_invoice (JSON)
    Main->>Main: llmagent.New with Tools

    Note over User,Billing: one turn
    User->>Main: Bill Acme Corp 100 USD in euros.
    Main->>Model: prompt and the two function declarations
    Model-->>Main: call get_exchange_rate with base USD, symbols [EUR]
    Tools->>Rates: GET /rates/USD?symbols=EUR
    Rates-->>Tools: 200 {"base":"USD","rates":{"EUR":0.92}}
    Main->>Model: function response
    Model-->>Main: call create_invoice with Acme Corp, 92, EUR
    Tools->>Billing: POST /invoices with X-API-Key and a JSON body
    Billing-->>Tools: 201 and the invoice
    Main->>Model: function response
    Model-->>Main: answer
    Main-->>User: Invoice 1 for 92 EUR is open
```

## Running the sample

```bash
go run ./examples/openapi/resttool console
```

Example queries:

```text
How many euros and yen is one US dollar?
Bill Acme Corp 100 USD in euros.
```

## Example session

Real output from `gemini-flash-latest` with the two queries above piped to
stdin, so they are not echoed after `User ->`. The model's wording will differ;
the rates and invoices come from the local backends and do not.

```text
$ printf '%s\n' "How many euros and yen is one US dollar?" \
    "Bill Acme Corp 100 USD in euros." \
  | go run ./examples/openapi/resttool console


User -> 
Agent -> One US dollar is worth **0.92 euros (EUR)** and **150 Japanese yen (JPY)**.
User -> 
Agent -> An invoice has been created for **Acme Corp**:

- **Invoice ID:** 1
- **Amount:** 92 EUR (converted from 100 USD at a rate of 0.92 EUR per USD)
- **Status:** Open
User -> 
EOF detected, exiting...
```

## Tests

```bash
go test ./examples/openapi/resttool
```

`main_test.go` runs the example agent through a runner with a scripted model
against two `httptest` servers, which record what they receive. The tests
check the declarations made from each operation; that each tool called its own
server with the right method, path, query, key and body; the function
responses handed back to the model; and that a 404 and a 401 reach the model as
errors rather than ending the run.
