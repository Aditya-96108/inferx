# ADR-0002: Make policy explicit and optimize end-to-end task outcomes

- **Status:** Accepted for planning; implementation pending.
- **Date:** 2026-12-02

## Context

Routing a request to a cheaper model or sending fewer context tokens alone does not establish that a task succeeded. Classification, context selection, orchestration and verification all add overhead and can fail.

## Decision

Represent optimization choices as inspectable policies with direct-route override and conservative fallback. Evaluate cost and end-to-end latency per successful task at a predeclared quality floor, including routing, context processing, retries, tools and verification.

## Consequences

Results are harder to summarize as a single token-saving percentage but more informative about real application value. Requires explicit task success labels, transparent assumptions and careful benchmark design.
