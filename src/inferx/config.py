from dataclasses import dataclass

from inferx.schemas import Agent, Domain, ModelCapability, Tier


@dataclass(frozen=True)
class Settings:
    agents: tuple[Agent, ...] = tuple(
        Agent(id=domain.value, domain=domain) for domain in Domain if domain != Domain.UNKNOWN
    )
    models: tuple[ModelCapability, ...] = (
        ModelCapability(tier=Tier.STANDARD, supports_complex_tasks=False),
        ModelCapability(tier=Tier.REASONING, supports_complex_tasks=True),
    )
    max_body_bytes: int = 262_144
