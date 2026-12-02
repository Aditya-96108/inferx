from inferx.registry import Registry
from inferx.schemas import Classification, Decision, RouteAction


def route(result: Classification, registry: Registry) -> Decision:
    if result.ambiguous:
        return Decision(
            action=RouteAction.CLARIFY, explanation="Ask for the intended domain or referent."
        )
    if result.out_of_domain:
        return Decision(action=RouteAction.ABSTAIN, explanation="No supported domain matched.")
    if result.abstention_reason is not None:
        return Decision(action=RouteAction.ABSTAIN, explanation=result.explanation)
    agent = registry.agent_for(result.domain)
    model = registry.model_for(result.complexity) if agent else None
    if agent is None or model is None:
        return Decision(
            action=RouteAction.ABSTAIN, explanation="No eligible agent or model tier is configured."
        )
    return Decision(
        action=RouteAction.RECOMMEND,
        agent_id=agent.id,
        model_tier=model.tier,
        potential_tools=result.potential_tools,
        explanation=f"Matched agent by domain and selected the first eligible tier for {result.complexity.value} complexity.",
    )
