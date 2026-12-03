# Vercel AI Gateway and Jev decisions

## Integration

InferX uses the documented native HTTP API, `POST https://ai-gateway.vercel.sh/v1/evaluate`, with `Authorization: Bearer $AI_GATEWAY_API_KEY`. It sends a bounded JSON state with named `choice`, `score` and `boolean` questions and validates the typed answers. The model is `typesafe-ai/jev-1.14.0` by default. The application records the response model name and provider-reported usage fields when they exist. It does not parse generated prose.

The five suggestions cover domain, ambiguity, complexity, agent selection and calculator usefulness. A suggested agent/tool never grants permission or executes a tool. The request contains the message and recent context, so enabling a remote mode sends that content to Vercel AI Gateway and its selected provider. Do not send data unless its terms and sensitivity are acceptable.

## Configuration and access control

For local development, `.env.local` is Git-ignored and loaded with `python-dotenv` without overriding existing process environment variables. Verify `git check-ignore .env.local` before adding credentials. Never print its values or commit the file. Set:

- `AI_GATEWAY_API_KEY` — secret provided by Vercel.
- `JEV_MODEL` — defaults to `typesafe-ai/jev-1.14.0`.
- `JEV_API_URL` — defaults to the Vercel `/v1/evaluate` endpoint; the adapter rejects other hosts and paths.
- `INFERX_ROUTING_MODE` — `local-first` by default; optional `jev-only` or `hybrid`.
- `INFERX_SERVICE_API_KEY` — separate secret required when any configured decision/classifier provider is external; clients send `X-InferX-Service-Key`.
- `JEV_TIMEOUT_SECONDS` — 0.2 to 10 seconds, default 4.
- `JEV_MAX_ATTEMPTS` — 1 or 2, default 2; at most one retry follows a network error, 429 or selected 5xx response.
- `INFERX_HYBRID_THRESHOLD` — required in hybrid mode, from local validation only.

The per-request attempt bound is not a global quota. Vercel Functions can use multiple isolated processes, and this API has no shared rate limiter or global spend ledger. Before public exposure, configure AI Gateway account budgets and an edge/platform rate limit; an application service key alone must not be treated as a spend cap. Live API smoke tests and external benchmarks require participant approval. Automated tests mock the HTTP transport.

After separate participant approval and confirming account credit/billing status in the Vercel dashboard, the fixed synthetic smoke can be started with `uv run --locked python -m experiments.jev_smoke --execute-live`. It makes exactly five requests, uses no retries and prints only typed answers/metadata, never the key. Omitting `--execute-live` fails without contacting a provider. Do not run if the account may incur unapproved paid charges.

## Routing modes

- `local-first`: selected local classifier only; default and no provider billing.
- `jev-only`: one typed Jev evaluation (at most a single retry).
- `hybrid`: use local confidence only when that classifier supplies it and it meets the operator-supplied validation threshold; otherwise escalate to Jev. Provider confidence is kept with its provider identity and never compared across providers. On a Jev failure, the local result is returned with `fallback=true` unless the application policy changes.

The existing `rules-v1`, `heuristic-v2`, `tfidf-logreg-v1` and `statistical-v3` classifiers remain available. The remote-transformer adapter remains independently configurable. The default classifier and mode are not changed by CX-005.

## LiteLLM decision

Current LiteLLM documentation lists native TypeSafe Jev on `/v1/systemone` and the OpenAI Decisions format on `/v1/decisions`. Therefore LiteLLM does support decision models, including Jev; it is not accurate to describe it as unsupported. InferX keeps its dedicated native Vercel `/v1/evaluate` adapter because it directly implements the requested typed HTTP contract without adding a proxy service or dependency. Jev is never sent through a chat-completion endpoint.

## References checked 2026-12-03

- [Vercel native Jev HTTP API and typed question contract](https://vercel.com/changelog/ai-gateway-now-supports-typesafe-clients-and-http-api-for-jev)
- [Jev 1.14 model name](https://vercel.com/changelog/typesafe-ais-jev-1-14-is-now-available-on-ai-gateway)
- [AI Gateway authentication and BYOK](https://vercel.com/docs/ai-gateway/authentication-and-byok)
- [AI Gateway pricing and account credits](https://vercel.com/docs/ai-gateway/pricing)
- [Jev 1.14 model pricing](https://vercel.com/ai-gateway/models/typesafe-ai/jev-1.14.0)
- [LiteLLM decision endpoints and providers](https://docs.litellm.ai/docs/decisions/providers)

## Verification status

Adapter request/response validation, failure handling, auth gate, routing modes and retry bounds have offline tests. No live JEV request has been made. API access, this Vercel account's credit/billing eligibility, real response metadata, provider latency, provider reliability and production deployment remain unverified.
