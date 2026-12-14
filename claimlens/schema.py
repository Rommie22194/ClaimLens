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


@dataclass(frozen=True)
class Claim:
    id: str
    text: str
    label: Verdict | None = None
    evidence_ids: tuple[str, ...] = ()
