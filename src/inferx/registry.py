from dataclasses import dataclass, field

from inferx.config import Settings
from inferx.schemas import Agent, Complexity, Domain, ModelCapability


@dataclass(frozen=True)
class Registry:
    settings: Settings
    _agents: dict[Domain, Agent] = field(init=False, repr=False)
    _models: tuple[ModelCapability, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        agents = {agent.domain: agent for agent in self.settings.agents}
        if (
            Domain.UNKNOWN in agents
            or len(agents) != len(self.settings.agents)
            or len({agent.id for agent in agents.values()}) != len(agents)
        ):
            raise ValueError("Agent IDs and known domains must be unique")
        models = self.settings.models
        if len({model.tier for model in models}) != len(models):
            raise ValueError("Model tiers must be unique")
        object.__setattr__(self, "_agents", agents)
        object.__setattr__(self, "_models", models)

    def agent_for(self, domain: Domain) -> Agent | None:
        return self._agents.get(domain)

    def model_for(self, complexity: Complexity) -> ModelCapability | None:
        return next(
            (
                model
                for model in self._models
                if complexity != Complexity.COMPLEX or model.supports_complex_tasks
            ),
            None,
        )
