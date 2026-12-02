import logging

from inferx.schemas import Classification, Decision

logger = logging.getLogger("inferx.decisions")


def record(result: Classification, decision: Decision | None = None) -> None:
    logger.info(
        "inferx_decision",
        extra={
            "request_id": str(result.request_id),
            "domain": result.domain.value,
            "classifier_id": result.classifier_id,
            "classification_ms": result.latency_ms,
            "route_action": decision.action.value if decision else None,
        },
    )
