# ADR-0003: Confirm the existing license before release

- **Status:** Pending participant decision.
- **Date:** 2026-12-02

## Context

An MIT `LICENSE` file already exists at repository root. The project brief requests a recommendation without authorizing a license choice. The MIT license is permissive and generally allows reuse, modification, distribution and commercial use subject to its notice and disclaimer requirements; it does not provide the patent-grant structure associated with Apache-2.0. Exact legal implications depend on jurisdiction and should not be presented as legal advice.

## Options

- Retain MIT for a simple permissive license, confirming the existing file reflects participant intent.
- Replace with Apache-2.0 if the participant values its express contributor patent license/termination terms; this requires an intentional review and updates to notices.
- Choose another license after considering contributor policy, dependencies and user goals.

## Decision

No license was selected by this planning session. Confirm whether to retain MIT before making release claims.

## Consequences

Preserve the existing license file. Before release, audit contributor provenance and third-party code, data and model licenses, and include the required notices.
