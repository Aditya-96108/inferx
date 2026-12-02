# ADR-0001: Start with a modular monolith

- **Status:** Accepted for planning; implementation pending.
- **Date:** 2026-12-02

## Context

InferX is an early-stage solo project with no implemented runtime or measured scaling requirements. The design spans gateway, policy, context, adapters and evaluation. Starting with multiple services would impose deployment and debugging costs before boundaries are validated.

## Decision

Design the MVP as one deployable service with explicit modules and interfaces. Keep offline training/evaluation as separate commands/jobs. Split a module into a service only when measured scaling, isolation, reliability or ownership needs justify it.

## Consequences

Simpler local development and reproducible experiments; modules must avoid hidden global state and remain independently testable. Future service extraction may require contract and operational work.
