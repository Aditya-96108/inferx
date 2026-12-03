# Decision-provider comparison protocol

`experiments/benchmark_decisions.py` replays the same ordered JSONL examples against selected arms and writes raw per-example predictions plus aggregate metrics. It records accuracy, macro F1, ambiguity/OOD metrics from the shared evaluator, coverage, escalation rate, API failures, median/p95 wall latency and reported cost per correct decision when complete provider cost metadata is available. If one or more successful responses omit cost, total cost remains unknown rather than being undercounted as zero.

Supported arms are `rules-v1`, `heuristic-v2`, `tfidf-logreg-v1`, `statistical-v3`, `remote-transformer-v1`, `jev-only` and `hybrid`. Statistical/linear arms require their normal local JSON artifact configuration. Remote arms are gated by `--allow-external`; the worst-case total is hard-capped at five external provider requests per process across all selected external arms, Jev retries are disabled, and no live run is performed by the test suite. The maximum paired subset shrinks when multiple external arms are selected.

## External pilot procedure

Use a participant-reviewed, synthetic-only five-row JSONL with the existing `Example` schema from `experiments.evaluate` (`id`, `group`, `message`, `label`, optional `recent_context` and `conversation_id`). The current classification-v3 review export is not independently adjudicated, so its synthetic results must not be presented as production generalisation. Keep the exact JSONL and SHA-256 with any run. Do not select or revise the examples after seeing live provider answers.

After explicit approval for an external benchmark and its usage cap, a pilot can be run with:

```powershell
$env:AI_GATEWAY_API_KEY = "<secret from your local environment>"
$env:INFERX_ROUTING_MODE = "hybrid"
$env:INFERX_HYBRID_THRESHOLD = "<chosen on local validation data>"
uv run --locked python -m experiments.benchmark_decisions `
  --dataset path\to\reviewed-five.jsonl `
  --arms rules-v1 heuristic-v2 jev-only hybrid `
  --allow-external `
  --output artifacts\decision-pilot.json
```

Do not run the above until separately approved. `--allow-external` is an additional guard, not a substitute for participant approval. The five-example cap makes this a smoke/pilot, not reliable evidence of model quality. A larger paired benchmark requires separate approval, independently reviewed data and an explicit maximum usage budget.

## Estimated JEV input cost

Vercel's Jev 1.14 model page currently lists input at $0.04 per million tokens and does not display an output price. Under an **illustrative estimate** of about 512 input tokens per request (including the fixed question instructions), five calls would be about `5 × 512 × $0.04 / 1,000,000 = $0.0001024` on the input side. This is not a hard maximum: the service does not expose a token cap for the composed request here, output price and any provider-side minimum are not shown, and account-specific free-credit eligibility/balance are unverified. The true maximum total cost is unknown. Vercel documents a $5/month AI Gateway credit tier, but account-level eligibility/balance cannot be read from this repository or the configured key. Do not assume the calls are free. Confirm account billing and enforce spend controls before approval.

## Metrics and limits

The report pairs every arm on exact example IDs and preserves failures in raw predictions. Quality metrics describe only successful responses; `coverage` and `api_failures` expose missing results. Cost per correct is populated only when all successful responses in an arm report a cost. External provider latency includes request round-trip time and is not directly comparable to local classifier-only latency. No cost savings, production quality or generalisation claim follows from a five-row synthetic pilot.
