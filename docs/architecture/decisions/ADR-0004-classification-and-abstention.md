# ADR-0004: Separate classification evidence from routing eligibility

**Status:** Accepted for CX-003B experiments, 2026-12-03.

An operational outcome is not always a domain. Keep the six semantic domains and optional multiple candidates separate from user intent and complexity, which still use independent heuristics. An unresolved reference or conflicting deliverables may need clarification. A supported request can have low confidence. OOD means outside the supported task distribution and cannot be established by a softmax score alone.

Keep the original eight-outcome benchmarks for comparison and fit eight-outcome statistical baselines because independent supervision for intent, ambiguity and OOD is sparse. Evaluate acceptance separately from classification. Compare validation-selected score, margin and entropy filters and a heuristic ambiguity guard. Report uncovered known requests and distinguish low-confidence rejection from a detectable OOD signal. Train and measure calibrated scores only where validated. Routing continues to use structured eligibility flags and does not infer policy from scores.

Maintain the existing endpoint shape. The versioned adapter can return optional confidence and an abstention reason. Low-confidence decisions keep unknown domain and are routed to abstain rather than being asserted as OOD. Existing classifiers and the rules-v1 default remain intact.
