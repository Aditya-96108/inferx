from uuid import UUID

import pytest
from pydantic import ValidationError

from inferx.classifier import RuleClassifier
from inferx.config import Settings
from inferx.registry import Registry
from inferx.routing import route
from inferx.schemas import Agent, Domain, Input, Intent, RouteAction, Tier, Tool

ID = UUID(int=1)


@pytest.mark.parametrize(
    ("message", "domain", "intent"),
    [
        ("Explain Python decorators.", Domain.CODING, Intent.EXPLAIN),
        ("Calculate the compound interest on 100000.", Domain.FINANCE, Intent.CALCULATE),
        ("Analyse this CSV and identify revenue trends.", Domain.DATA, Intent.ANALYZE),
        ("Find peer reviewed sources.", Domain.RESEARCH, Intent.ANALYZE),
        ("Solve this equation.", Domain.MATH, Intent.CALCULATE),
        ("Draft a polite email.", Domain.GENERAL, Intent.CREATE),
    ],
)
def test_clear_classification(message: str, domain: Domain, intent: Intent) -> None:
    result = RuleClassifier().classify(Input(message=message), ID)
    assert (result.domain, result.intent) == (domain, intent)
    assert result.candidate_domains == (domain,)
    assert result.latency_ms >= 0
    assert not result.ambiguous and not result.out_of_domain


@pytest.mark.parametrize(
    ("message", "candidates"),
    [
        ("Can you fix it?", ()),
        ("Compare these two companies.", (Domain.FINANCE,)),
        ("Now do the same for the other one.", ()),
        (
            "Write Python code to analyse a company's financial statements.",
            (Domain.CODING, Domain.FINANCE),
        ),
    ],
)
def test_abstains_on_ambiguity(message: str, candidates: tuple[Domain, ...]) -> None:
    item = Input(message=message, recent_context=["Discussed two unrelated topics."])
    result = RuleClassifier().classify(item, ID)
    assert result.ambiguous and not result.out_of_domain
    assert result.domain == Domain.UNKNOWN
    assert result.candidate_domains == candidates
    assert route(result, Registry(Settings())).action == RouteAction.CLARIFY


def test_unknown_domain_and_token_boundaries() -> None:
    result = RuleClassifier().classify(Input(message="decode qzzq"), ID)
    assert result.out_of_domain and not result.ambiguous
    assert route(result, Registry(Settings())).action == RouteAction.ABSTAIN


def test_normalized_and_repeatable() -> None:
    classifier = RuleClassifier()
    a = classifier.classify(Input(message="  EXPLAIN\tＰＹＴＨＯＮ  decorators.   "), ID)
    b = classifier.classify(Input(message="Explain Python decorators."), ID)
    assert a.model_dump(exclude={"latency_ms"}) == b.model_dump(exclude={"latency_ms"})


@pytest.mark.parametrize("value", ["", "  ", None, 42, "x" * 8001])
def test_invalid_message(value: object) -> None:
    with pytest.raises(ValidationError):
        Input.model_validate({"message": value})


def test_registry_validates_and_resolves() -> None:
    registry = Registry(Settings())
    assert registry.agent_for(Domain.CODING) == Agent(id="coding", domain=Domain.CODING)
    assert registry.agent_for(Domain.UNKNOWN) is None
    agent = Agent(id="custom", domain=Domain.CODING)
    with pytest.raises(ValueError, match="unique"):
        Registry(Settings(agents=(agent, agent)))


def test_routing_decorates_tool_potential_and_selects_model_by_complexity() -> None:
    registry = Registry(Settings())
    classifier = RuleClassifier()
    basic = classifier.classify(Input(message="Calculate the compound interest."), ID)
    complex_result = classifier.classify(Input(message="Analyze a mortgage application."), ID)
    assert route(basic, registry).model_tier == Tier.STANDARD
    assert route(basic, registry).potential_tools == (Tool.CALCULATOR,)
    assert route(complex_result, registry).model_tier == Tier.REASONING
    assert route(complex_result, Registry(Settings(models=()))).action == RouteAction.ABSTAIN
