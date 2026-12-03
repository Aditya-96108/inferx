"""Five-request, synthetic-only live smoke; requires an explicit execution flag."""

import argparse
import json
from pathlib import Path
from typing import Protocol

from dotenv import load_dotenv

from inferx.jev import JevDecision, JevProvider
from inferx.schemas import Input

MAX_SMOKE_REQUESTS = 5
SMOKE_INPUTS = (
    Input(message="Explain how a Python decorator wraps a function."),
    Input(message="Can you fix it?"),
    Input(message="Compare the evidence for two research methods and identify limitations."),
    Input(message="Calculate 17 times 24."),
    Input(message="What is the current weather on Mars?"),
)


class JevEvaluator(Protocol):
    def evaluate(self, payload: Input) -> JevDecision: ...


def run_smoke(provider: JevEvaluator) -> list[dict[str, object]]:
    """Send the fixed small synthetic set once each; never retry a smoke request."""
    if len(SMOKE_INPUTS) > MAX_SMOKE_REQUESTS:
        raise RuntimeError("Smoke request cap was exceeded")
    results: list[dict[str, object]] = []
    for index, payload in enumerate(SMOKE_INPUTS, start=1):
        result: JevDecision = provider.evaluate(payload)
        results.append({"case": index, **result.model_dump(mode="json")})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute-live",
        action="store_true",
        help="Make the five real provider requests (requires participant approval)",
    )
    args = parser.parse_args()
    if not args.execute_live:
        parser.error("live calls are disabled unless --execute-live is supplied after approval")
    load_dotenv(Path(".env.local"), override=False)
    provider = JevProvider.from_env(max_attempts_override=1)
    print(json.dumps(run_smoke(provider), indent=2))


if __name__ == "__main__":
    main()
