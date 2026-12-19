from dataclasses import dataclass
from enum import Enum


class Verdict(str, Enum):
    SUPPORTS = "SUPPORTS"
    REFUTES = "REFUTES"
    NOT_ENOUGH_INFO = "NOT_ENOUGH_INFO"
    DISPUTED = "DISPUTED"


@dataclass(frozen=True)
class Evidence:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Hit:
    evidence: Evidence
    score: float
    # False when the reranker scores the passage as off topic. It is still shown, but it cannot vote.
    relevant: bool = True


@dataclass(frozen=True)
class Claim:
    id: str
    text: str
    label: Verdict | None = None
    evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Judgment:
    """NLI probabilities for one retrieved passage (premise) against the claim (hypothesis)."""

    hit: Hit
    entailment: float
    contradiction: float
    neutral: float


@dataclass(frozen=True)
class CheckResult:
    query: str
    verdict: Verdict
    citations: tuple[Evidence, ...]
    judgments: tuple[Judgment, ...]
