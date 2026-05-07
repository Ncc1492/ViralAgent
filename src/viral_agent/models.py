from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class PathogenicityLabel(StrEnum):
    PATHOGENIC = "pathogenic"
    LOW_RISK = "low_risk"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class GraphNode:
    id: str
    type: str
    name: str
    text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GraphEdge:
    source: str
    target: str
    type: str
    weight: float = 1.0


@dataclass(frozen=True)
class GraphPath:
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    score: float

    @property
    def citations(self) -> list[str]:
        return [node.id for node in self.nodes if node.type == "source"]


@dataclass(frozen=True)
class PathogenicityAssessment:
    query: str
    label: PathogenicityLabel
    confidence: float
    rationale: str
    graph_paths: list[GraphPath] = field(default_factory=list)

    @property
    def citations(self) -> list[str]:
        seen: set[str] = set()
        citations: list[str] = []
        for path in self.graph_paths:
            for citation in path.citations:
                if citation not in seen:
                    seen.add(citation)
                    citations.append(citation)
        return citations

    @classmethod
    def unknown(cls, query: str) -> "PathogenicityAssessment":
        return cls(
            query=query,
            label=PathogenicityLabel.UNKNOWN,
            confidence=0.0,
            rationale="No sufficient GraphRAG evidence was available.",
        )
