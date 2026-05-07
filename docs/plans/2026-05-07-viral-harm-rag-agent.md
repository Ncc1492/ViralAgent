# GraphRAG Pathogenicity Agent Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a GraphRAG agent framework that classifies a user-provided virus through a taxonomy hierarchy, retrieves precise graph-grounded knowledge, and judges pathogenicity with citations.

**Architecture:** The framework has four layers: domain models, an in-memory graph knowledge base, a hierarchical GraphRAG retriever, and a `PathogenicityAgent`. Retrieval first maps the input to candidate virus/taxonomy nodes, expands through classification edges such as family/genus/species and evidence edges such as host/disease/pathogenicity, then the agent judges pathogenicity only from retrieved graph evidence.

**Tech Stack:** Python 3.11+, pytest, dataclasses, typing Protocols, argparse CLI. No database is required for the first implementation; the graph store is in-memory but shaped so Neo4j, NetworkX, FalkorDB, or another graph backend can replace it later.

---

## Safety and scope

This framework is for biological virus pathogenicity assessment from curated knowledge-base evidence. It must not provide experimental protocols, pathogen engineering steps, gain-of-function guidance, evasion instructions, or unsafe operational details. If retrieved graph evidence is insufficient or contradictory, return `unknown` instead of guessing.

---

## GraphRAG retrieval design

The initial graph schema is intentionally small:

- Node types: `virus`, `family`, `genus`, `species`, `host`, `disease`, `pathogenicity`, `source`.
- Edge types: `belongs_to`, `has_host`, `causes`, `has_pathogenicity`, `supported_by`, `similar_to`.
- Retrieval flow:
  1. Normalize user input.
  2. Find candidate virus/species nodes by lexical match.
  3. Walk upward through taxonomy edges for classification context.
  4. Walk outward to host, disease, pathogenicity, and source nodes for evidence.
  5. Rank contexts by exact node match, taxonomy proximity, pathogenicity evidence, and source support.
  6. Produce a pathogenicity label grounded in the top graph contexts.

---

### Task 1: Create Python project skeleton

**Files:**
- Create: `pyproject.toml`
- Create: `src/viral_agent/__init__.py`
- Create: `tests/__init__.py`

**Step 1: Write the project config**

Create `pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=69"]
build-backend = "setuptools.build_meta"

[project]
name = "viral-agent"
version = "0.1.0"
description = "GraphRAG agent framework for classifying virus pathogenicity."
requires-python = ">=3.11"
dependencies = []

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
```

Create `src/viral_agent/__init__.py`:

```python
"""GraphRAG-backed virus pathogenicity assessment agent."""

__all__ = []
```

Create `tests/__init__.py`:

```python
```

**Step 2: Install local package with test dependency**

Run:

```bash
python -m pip install -e '.[dev]'
```

Expected: package installs successfully.

**Step 3: Run empty test suite**

Run:

```bash
pytest -q
```

Expected: no import or collection errors.

**Step 4: Commit**

```bash
git add pyproject.toml src/viral_agent/__init__.py tests/__init__.py
git commit -m "chore: initialize python package"
```

---

### Task 2: Define graph and pathogenicity domain models

**Files:**
- Create: `src/viral_agent/models.py`
- Test: `tests/test_models.py`
- Modify: `src/viral_agent/__init__.py`

**Step 1: Write the failing test**

Create `tests/test_models.py`:

```python
from viral_agent.models import GraphEdge, GraphNode, GraphPath, PathogenicityAssessment, PathogenicityLabel


def test_graph_path_exposes_source_citations():
    source = GraphNode(
        id="src:ictv",
        type="source",
        name="ICTV profile",
        text="Taxonomy and classification source.",
    )
    path = GraphPath(
        nodes=[
            GraphNode(id="virus:influenza-a", type="virus", name="Influenza A virus", text="A pathogenic virus."),
            source,
        ],
        edges=[GraphEdge(source="virus:influenza-a", target="src:ictv", type="supported_by")],
        score=0.95,
    )

    assert path.citations == ["src:ictv"]


def test_unknown_assessment_has_empty_paths():
    assessment = PathogenicityAssessment.unknown("unknown virus")

    assert assessment.query == "unknown virus"
    assert assessment.label is PathogenicityLabel.UNKNOWN
    assert assessment.confidence == 0.0
    assert assessment.graph_paths == []
```

**Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_models.py -q
```

Expected: FAIL with missing model classes.

**Step 3: Write minimal implementation**

Create `src/viral_agent/models.py`:

```python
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
```

**Step 4: Export models**

Modify `src/viral_agent/__init__.py`:

```python
"""GraphRAG-backed virus pathogenicity assessment agent."""

from viral_agent.models import GraphEdge, GraphNode, GraphPath, PathogenicityAssessment, PathogenicityLabel

__all__ = [
    "GraphEdge",
    "GraphNode",
    "GraphPath",
    "PathogenicityAssessment",
    "PathogenicityLabel",
]
```

**Step 5: Run tests**

Run:

```bash
pytest tests/test_models.py -q
```

Expected: PASS.

**Step 6: Commit**

```bash
git add src/viral_agent/__init__.py src/viral_agent/models.py tests/test_models.py
git commit -m "feat: add graphrag domain models"
```

---

### Task 3: Implement an in-memory graph knowledge base

**Files:**
- Create: `src/viral_agent/graph_store.py`
- Test: `tests/test_graph_store.py`

**Step 1: Write the failing test**

Create `tests/test_graph_store.py`:

```python
from viral_agent.graph_store import InMemoryGraphStore
from viral_agent.models import GraphEdge, GraphNode


def test_graph_store_finds_nodes_by_name_and_text():
    store = InMemoryGraphStore(
        nodes=[
            GraphNode(id="virus:influenza-a", type="virus", name="Influenza A virus", text="Orthomyxoviridae virus"),
            GraphNode(id="family:orthomyxoviridae", type="family", name="Orthomyxoviridae"),
        ],
        edges=[],
    )

    results = store.find_nodes("influenza", types={"virus"}, limit=1)

    assert results == ["virus:influenza-a"]


def test_graph_store_expands_neighbors_by_edge_type():
    store = InMemoryGraphStore(
        nodes=[
            GraphNode(id="virus:influenza-a", type="virus", name="Influenza A virus"),
            GraphNode(id="genus:alphainfluenzavirus", type="genus", name="Alphainfluenzavirus"),
            GraphNode(id="disease:influenza", type="disease", name="Influenza", text="Respiratory disease"),
        ],
        edges=[
            GraphEdge(source="virus:influenza-a", target="genus:alphainfluenzavirus", type="belongs_to"),
            GraphEdge(source="virus:influenza-a", target="disease:influenza", type="causes"),
        ],
    )

    neighbors = store.neighbors("virus:influenza-a", edge_types={"belongs_to"})

    assert [node.id for node, edge in neighbors] == ["genus:alphainfluenzavirus"]
```

**Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_graph_store.py -q
```

Expected: FAIL with missing `viral_agent.graph_store`.

**Step 3: Write minimal implementation**

Create `src/viral_agent/graph_store.py`:

```python
import re

from viral_agent.models import GraphEdge, GraphNode


class InMemoryGraphStore:
    def __init__(self, nodes: list[GraphNode], edges: list[GraphEdge]) -> None:
        self._nodes = {node.id: node for node in nodes}
        self._edges = edges

    def get_node(self, node_id: str) -> GraphNode | None:
        return self._nodes.get(node_id)

    def find_nodes(self, query: str, types: set[str] | None = None, limit: int = 5) -> list[str]:
        query_terms = _tokenize(query)
        scored: list[tuple[float, str]] = []
        for node in self._nodes.values():
            if types is not None and node.type not in types:
                continue
            node_terms = _tokenize(f"{node.name} {node.text}")
            overlap = query_terms & node_terms
            if overlap:
                score = len(overlap) / max(len(query_terms), 1)
                scored.append((score, node.id))
        return [node_id for score, node_id in sorted(scored, reverse=True)[:limit]]

    def neighbors(self, node_id: str, edge_types: set[str] | None = None) -> list[tuple[GraphNode, GraphEdge]]:
        results: list[tuple[GraphNode, GraphEdge]] = []
        for edge in self._edges:
            if edge.source != node_id:
                continue
            if edge_types is not None and edge.type not in edge_types:
                continue
            node = self._nodes.get(edge.target)
            if node is not None:
                results.append((node, edge))
        return results


def _tokenize(value: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9]+", value.lower()))
```

**Step 4: Run tests**

Run:

```bash
pytest tests/test_graph_store.py -q
```

Expected: PASS.

**Step 5: Run all tests**

Run:

```bash
pytest -q
```

Expected: PASS.

**Step 6: Commit**

```bash
git add src/viral_agent/graph_store.py tests/test_graph_store.py
git commit -m "feat: add in-memory graph store"
```

---

### Task 4: Implement hierarchical GraphRAG retrieval

**Files:**
- Create: `src/viral_agent/retrievers.py`
- Test: `tests/test_retrievers.py`
- Modify: `src/viral_agent/__init__.py`

**Step 1: Write the failing test**

Create `tests/test_retrievers.py`:

```python
from viral_agent.graph_store import InMemoryGraphStore
from viral_agent.models import GraphEdge, GraphNode
from viral_agent.retrievers import HierarchicalGraphRagRetriever


def test_retriever_returns_taxonomy_and_pathogenicity_paths():
    store = InMemoryGraphStore(
        nodes=[
            GraphNode(id="virus:influenza-a", type="virus", name="Influenza A virus"),
            GraphNode(id="genus:alphainfluenzavirus", type="genus", name="Alphainfluenzavirus"),
            GraphNode(id="family:orthomyxoviridae", type="family", name="Orthomyxoviridae"),
            GraphNode(id="disease:influenza", type="disease", name="Influenza", text="Can cause severe respiratory disease."),
            GraphNode(id="pathogenicity:human-pathogen", type="pathogenicity", name="Human pathogen", text="Pathogenic in humans."),
            GraphNode(id="src:who-influenza", type="source", name="WHO influenza fact sheet"),
        ],
        edges=[
            GraphEdge("virus:influenza-a", "genus:alphainfluenzavirus", "belongs_to"),
            GraphEdge("genus:alphainfluenzavirus", "family:orthomyxoviridae", "belongs_to"),
            GraphEdge("virus:influenza-a", "disease:influenza", "causes"),
            GraphEdge("virus:influenza-a", "pathogenicity:human-pathogen", "has_pathogenicity"),
            GraphEdge("pathogenicity:human-pathogen", "src:who-influenza", "supported_by"),
        ],
    )
    retriever = HierarchicalGraphRagRetriever(store)

    paths = retriever.retrieve("influenza a pathogenicity")

    returned_node_ids = {node.id for path in paths for node in path.nodes}
    assert "genus:alphainfluenzavirus" in returned_node_ids
    assert "family:orthomyxoviridae" in returned_node_ids
    assert "pathogenicity:human-pathogen" in returned_node_ids
    assert "src:who-influenza" in returned_node_ids
```

**Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_retrievers.py -q
```

Expected: FAIL with missing retriever.

**Step 3: Write minimal implementation**

Create `src/viral_agent/retrievers.py`:

```python
from typing import Protocol

from viral_agent.graph_store import InMemoryGraphStore
from viral_agent.models import GraphEdge, GraphNode, GraphPath


class GraphRagRetriever(Protocol):
    def retrieve(self, query: str, limit: int = 5) -> list[GraphPath]: ...


class HierarchicalGraphRagRetriever:
    TAXONOMY_EDGES = {"belongs_to"}
    EVIDENCE_EDGES = {"has_host", "causes", "has_pathogenicity", "supported_by", "similar_to"}

    def __init__(self, store: InMemoryGraphStore) -> None:
        self._store = store

    def retrieve(self, query: str, limit: int = 5) -> list[GraphPath]:
        candidate_ids = self._store.find_nodes(query, types={"virus", "species"}, limit=limit)
        paths = [self._build_path(node_id) for node_id in candidate_ids]
        return sorted(paths, key=lambda path: path.score, reverse=True)[:limit]

    def _build_path(self, node_id: str) -> GraphPath:
        start = self._store.get_node(node_id)
        if start is None:
            return GraphPath(nodes=[], edges=[], score=0.0)

        nodes: list[GraphNode] = [start]
        edges: list[GraphEdge] = []
        seen = {start.id}

        frontier = [start.id]
        for edge_types in (self.TAXONOMY_EDGES, self.TAXONOMY_EDGES, self.EVIDENCE_EDGES, self.EVIDENCE_EDGES):
            next_frontier: list[str] = []
            for current_id in frontier:
                for node, edge in self._store.neighbors(current_id, edge_types=edge_types):
                    edges.append(edge)
                    if node.id not in seen:
                        seen.add(node.id)
                        nodes.append(node)
                        next_frontier.append(node.id)
            frontier = next_frontier

        score = 1.0 + sum(edge.weight for edge in edges) / 10
        return GraphPath(nodes=nodes, edges=edges, score=score)
```

**Step 4: Export retriever**

Modify `src/viral_agent/__init__.py`:

```python
"""GraphRAG-backed virus pathogenicity assessment agent."""

from viral_agent.models import GraphEdge, GraphNode, GraphPath, PathogenicityAssessment, PathogenicityLabel
from viral_agent.retrievers import GraphRagRetriever, HierarchicalGraphRagRetriever

__all__ = [
    "GraphEdge",
    "GraphNode",
    "GraphPath",
    "GraphRagRetriever",
    "HierarchicalGraphRagRetriever",
    "PathogenicityAssessment",
    "PathogenicityLabel",
]
```

**Step 5: Run retriever tests**

Run:

```bash
pytest tests/test_retrievers.py -q
```

Expected: PASS.

**Step 6: Run all tests**

Run:

```bash
pytest -q
```

Expected: PASS.

**Step 7: Commit**

```bash
git add src/viral_agent/__init__.py src/viral_agent/retrievers.py tests/test_retrievers.py
git commit -m "feat: add hierarchical graphrag retriever"
```

---

### Task 5: Implement the pathogenicity agent

**Files:**
- Create: `src/viral_agent/agent.py`
- Test: `tests/test_agent.py`
- Modify: `src/viral_agent/__init__.py`

**Step 1: Write the failing tests**

Create `tests/test_agent.py`:

```python
from viral_agent.agent import PathogenicityAgent
from viral_agent.graph_store import InMemoryGraphStore
from viral_agent.models import GraphEdge, GraphNode, PathogenicityLabel
from viral_agent.retrievers import HierarchicalGraphRagRetriever


def build_agent(nodes, edges):
    store = InMemoryGraphStore(nodes=nodes, edges=edges)
    return PathogenicityAgent(HierarchicalGraphRagRetriever(store))


def test_agent_judges_pathogenic_from_graph_evidence():
    agent = build_agent(
        nodes=[
            GraphNode(id="virus:influenza-a", type="virus", name="Influenza A virus"),
            GraphNode(id="pathogenicity:human", type="pathogenicity", name="Human pathogen", text="Pathogenic in humans."),
            GraphNode(id="disease:influenza", type="disease", name="Influenza", text="Causes respiratory disease."),
            GraphNode(id="src:who", type="source", name="WHO source"),
        ],
        edges=[
            GraphEdge("virus:influenza-a", "pathogenicity:human", "has_pathogenicity"),
            GraphEdge("virus:influenza-a", "disease:influenza", "causes"),
            GraphEdge("pathogenicity:human", "src:who", "supported_by"),
        ],
    )

    result = agent.assess("influenza a")

    assert result.label is PathogenicityLabel.PATHOGENIC
    assert result.confidence > 0
    assert result.citations == ["src:who"]
    assert "pathogenicity:human" in result.rationale


def test_agent_judges_low_risk_from_non_pathogenic_graph_evidence():
    agent = build_agent(
        nodes=[
            GraphNode(id="virus:phage-demo", type="virus", name="Demo bacteriophage"),
            GraphNode(id="pathogenicity:low", type="pathogenicity", name="Low risk", text="No known human pathogenicity."),
            GraphNode(id="src:curated", type="source", name="Curated source"),
        ],
        edges=[
            GraphEdge("virus:phage-demo", "pathogenicity:low", "has_pathogenicity"),
            GraphEdge("pathogenicity:low", "src:curated", "supported_by"),
        ],
    )

    result = agent.assess("demo bacteriophage")

    assert result.label is PathogenicityLabel.LOW_RISK
    assert result.citations == ["src:curated"]


def test_agent_returns_unknown_without_graph_evidence():
    agent = build_agent(nodes=[], edges=[])

    result = agent.assess("unrecognized virus")

    assert result.label is PathogenicityLabel.UNKNOWN
    assert result.confidence == 0.0
    assert result.citations == []
```

**Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_agent.py -q
```

Expected: FAIL with missing `viral_agent.agent`.

**Step 3: Write minimal implementation**

Create `src/viral_agent/agent.py`:

```python
from viral_agent.models import GraphPath, PathogenicityAssessment, PathogenicityLabel
from viral_agent.retrievers import GraphRagRetriever


_PATHOGENIC_TERMS = {"pathogenic", "disease", "causes", "severe", "human pathogen", "zoonotic"}
_LOW_RISK_TERMS = {"low risk", "no known human pathogenicity", "non-pathogenic", "nonpathogenic"}


class PathogenicityAgent:
    def __init__(self, retriever: GraphRagRetriever, retrieval_limit: int = 5) -> None:
        self._retriever = retriever
        self._retrieval_limit = retrieval_limit

    def assess(self, query: str) -> PathogenicityAssessment:
        normalized_query = query.strip()
        if not normalized_query:
            return PathogenicityAssessment.unknown(query)

        paths = self._retriever.retrieve(normalized_query, limit=self._retrieval_limit)
        paths = [path for path in paths if path.nodes]
        if not paths:
            return PathogenicityAssessment.unknown(normalized_query)

        label = self._judge(paths)
        confidence = min(max(path.score for path in paths) / 2, 1.0)
        return PathogenicityAssessment(
            query=normalized_query,
            label=label,
            confidence=confidence,
            rationale=self._rationale(label, paths),
            graph_paths=paths,
        )

    def _judge(self, paths: list[GraphPath]) -> PathogenicityLabel:
        text = " ".join(f"{node.name} {node.text}".lower() for path in paths for node in path.nodes)
        pathogenic_hits = sum(term in text for term in _PATHOGENIC_TERMS)
        low_risk_hits = sum(term in text for term in _LOW_RISK_TERMS)

        if pathogenic_hits > low_risk_hits:
            return PathogenicityLabel.PATHOGENIC
        if low_risk_hits > pathogenic_hits:
            return PathogenicityLabel.LOW_RISK
        return PathogenicityLabel.UNKNOWN

    def _rationale(self, label: PathogenicityLabel, paths: list[GraphPath]) -> str:
        node_ids = [node.id for path in paths for node in path.nodes if node.type in {"pathogenicity", "disease", "host"}]
        return f"Classified as {label.value} from GraphRAG evidence nodes: {', '.join(node_ids)}."
```

**Step 4: Export agent**

Modify `src/viral_agent/__init__.py`:

```python
"""GraphRAG-backed virus pathogenicity assessment agent."""

from viral_agent.agent import PathogenicityAgent
from viral_agent.models import GraphEdge, GraphNode, GraphPath, PathogenicityAssessment, PathogenicityLabel
from viral_agent.retrievers import GraphRagRetriever, HierarchicalGraphRagRetriever

__all__ = [
    "GraphEdge",
    "GraphNode",
    "GraphPath",
    "GraphRagRetriever",
    "HierarchicalGraphRagRetriever",
    "PathogenicityAgent",
    "PathogenicityAssessment",
    "PathogenicityLabel",
]
```

**Step 5: Run agent tests**

Run:

```bash
pytest tests/test_agent.py -q
```

Expected: PASS.

**Step 6: Run all tests**

Run:

```bash
pytest -q
```

Expected: PASS.

**Step 7: Commit**

```bash
git add src/viral_agent/__init__.py src/viral_agent/agent.py tests/test_agent.py
git commit -m "feat: add pathogenicity agent"
```

---

### Task 6: Add a curated demo GraphRAG knowledge base

**Files:**
- Create: `src/viral_agent/knowledge_base.py`
- Test: `tests/test_knowledge_base.py`
- Modify: `src/viral_agent/__init__.py`

**Step 1: Write the failing tests**

Create `tests/test_knowledge_base.py`:

```python
from viral_agent.agent import PathogenicityAgent
from viral_agent.knowledge_base import build_demo_graphrag_retriever
from viral_agent.models import PathogenicityLabel


def test_demo_graph_classifies_influenza_a_as_pathogenic():
    agent = PathogenicityAgent(build_demo_graphrag_retriever())

    result = agent.assess("Influenza A virus")

    assert result.label is PathogenicityLabel.PATHOGENIC
    assert "src:who-influenza" in result.citations


def test_demo_graph_uses_taxonomy_for_precise_retrieval():
    retriever = build_demo_graphrag_retriever()

    paths = retriever.retrieve("Orthomyxoviridae influenza pathogenicity")

    node_ids = {node.id for path in paths for node in path.nodes}
    assert "family:orthomyxoviridae" in node_ids
    assert "genus:alphainfluenzavirus" in node_ids
```

**Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_knowledge_base.py -q
```

Expected: FAIL with missing demo knowledge base.

**Step 3: Write minimal implementation**

Create `src/viral_agent/knowledge_base.py`:

```python
from viral_agent.graph_store import InMemoryGraphStore
from viral_agent.models import GraphEdge, GraphNode
from viral_agent.retrievers import HierarchicalGraphRagRetriever


_DEMO_NODES = [
    GraphNode(id="virus:influenza-a", type="virus", name="Influenza A virus", text="Member of Alphainfluenzavirus."),
    GraphNode(id="genus:alphainfluenzavirus", type="genus", name="Alphainfluenzavirus"),
    GraphNode(id="family:orthomyxoviridae", type="family", name="Orthomyxoviridae"),
    GraphNode(id="host:human", type="host", name="Humans"),
    GraphNode(id="disease:influenza", type="disease", name="Influenza", text="Respiratory disease that can become severe."),
    GraphNode(id="pathogenicity:human-pathogen", type="pathogenicity", name="Human pathogen", text="Pathogenic in humans."),
    GraphNode(id="src:who-influenza", type="source", name="WHO influenza overview", text="Curated public health source."),
]

_DEMO_EDGES = [
    GraphEdge("virus:influenza-a", "genus:alphainfluenzavirus", "belongs_to"),
    GraphEdge("genus:alphainfluenzavirus", "family:orthomyxoviridae", "belongs_to"),
    GraphEdge("virus:influenza-a", "host:human", "has_host"),
    GraphEdge("virus:influenza-a", "disease:influenza", "causes"),
    GraphEdge("virus:influenza-a", "pathogenicity:human-pathogen", "has_pathogenicity"),
    GraphEdge("pathogenicity:human-pathogen", "src:who-influenza", "supported_by"),
    GraphEdge("disease:influenza", "src:who-influenza", "supported_by"),
]


def build_demo_graphrag_retriever() -> HierarchicalGraphRagRetriever:
    return HierarchicalGraphRagRetriever(InMemoryGraphStore(_DEMO_NODES, _DEMO_EDGES))
```

**Step 4: Export demo builder**

Modify `src/viral_agent/__init__.py`:

```python
"""GraphRAG-backed virus pathogenicity assessment agent."""

from viral_agent.agent import PathogenicityAgent
from viral_agent.knowledge_base import build_demo_graphrag_retriever
from viral_agent.models import GraphEdge, GraphNode, GraphPath, PathogenicityAssessment, PathogenicityLabel
from viral_agent.retrievers import GraphRagRetriever, HierarchicalGraphRagRetriever

__all__ = [
    "GraphEdge",
    "GraphNode",
    "GraphPath",
    "GraphRagRetriever",
    "HierarchicalGraphRagRetriever",
    "PathogenicityAgent",
    "PathogenicityAssessment",
    "PathogenicityLabel",
    "build_demo_graphrag_retriever",
]
```

**Step 5: Run knowledge-base tests**

Run:

```bash
pytest tests/test_knowledge_base.py -q
```

Expected: PASS.

**Step 6: Run all tests**

Run:

```bash
pytest -q
```

Expected: PASS.

**Step 7: Commit**

```bash
git add src/viral_agent/__init__.py src/viral_agent/knowledge_base.py tests/test_knowledge_base.py
git commit -m "feat: add demo graphrag knowledge base"
```

---

### Task 7: Add CLI for GraphRAG pathogenicity assessment

**Files:**
- Create: `src/viral_agent/cli.py`
- Modify: `pyproject.toml`
- Test: `tests/test_cli.py`

**Step 1: Write the failing test**

Create `tests/test_cli.py`:

```python
import json

from viral_agent.cli import assess_query


def test_assess_query_returns_pathogenicity_json():
    payload = assess_query("Influenza A virus")

    data = json.loads(payload)

    assert data["query"] == "Influenza A virus"
    assert data["label"] == "pathogenic"
    assert "src:who-influenza" in data["citations"]
    assert "graph_paths" in data
```

**Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_cli.py -q
```

Expected: FAIL with missing CLI.

**Step 3: Write minimal implementation**

Create `src/viral_agent/cli.py`:

```python
import argparse
import json

from viral_agent.agent import PathogenicityAgent
from viral_agent.knowledge_base import build_demo_graphrag_retriever
from viral_agent.models import PathogenicityAssessment


def assess_query(query: str) -> str:
    agent = PathogenicityAgent(build_demo_graphrag_retriever())
    assessment = agent.assess(query)
    return json.dumps(_to_payload(assessment), ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Assess virus pathogenicity using hierarchical GraphRAG.")
    parser.add_argument("query", help="Virus name, species, or short description")
    args = parser.parse_args()
    print(assess_query(args.query))


def _to_payload(assessment: PathogenicityAssessment) -> dict[str, object]:
    return {
        "query": assessment.query,
        "label": assessment.label.value,
        "confidence": assessment.confidence,
        "rationale": assessment.rationale,
        "citations": assessment.citations,
        "graph_paths": [
            {
                "score": path.score,
                "nodes": [{"id": node.id, "type": node.type, "name": node.name} for node in path.nodes],
                "edges": [{"source": edge.source, "target": edge.target, "type": edge.type} for edge in path.edges],
            }
            for path in assessment.graph_paths
        ],
    }
```

**Step 4: Add console script**

Modify `pyproject.toml` by adding:

```toml
[project.scripts]
viral-agent = "viral_agent.cli:main"
```

**Step 5: Run CLI tests**

Run:

```bash
pytest tests/test_cli.py -q
```

Expected: PASS.

**Step 6: Run manual CLI smoke test**

Run:

```bash
viral-agent "Influenza A virus"
```

Expected: JSON output with `"label": "pathogenic"`, taxonomy nodes, and citation `src:who-influenza`.

**Step 7: Run all tests**

Run:

```bash
pytest -q
```

Expected: PASS.

**Step 8: Commit**

```bash
git add pyproject.toml src/viral_agent/cli.py tests/test_cli.py
git commit -m "feat: add graphrag assessment cli"
```

---

### Task 8: Add external GraphRAG backend adapter seam

**Files:**
- Create: `src/viral_agent/external_graph.py`
- Test: `tests/test_external_graph.py`

**Step 1: Write the failing test**

Create `tests/test_external_graph.py`:

```python
from viral_agent.external_graph import ExternalGraphRagRetriever


class FakeGraphClient:
    def hierarchical_search(self, query: str, limit: int):
        return [
            {
                "score": 0.91,
                "nodes": [
                    {"id": "virus:x", "type": "virus", "name": "Virus X", "text": ""},
                    {"id": "pathogenicity:x", "type": "pathogenicity", "name": "Human pathogen", "text": "Pathogenic in humans."},
                    {"id": "src:x", "type": "source", "name": "Curated source", "text": ""},
                ],
                "edges": [
                    {"source": "virus:x", "target": "pathogenicity:x", "type": "has_pathogenicity", "weight": 1.0},
                    {"source": "pathogenicity:x", "target": "src:x", "type": "supported_by", "weight": 1.0},
                ],
            }
        ]


def test_external_graph_retriever_maps_client_paths():
    retriever = ExternalGraphRagRetriever(FakeGraphClient())

    paths = retriever.retrieve("Virus X")

    assert paths[0].nodes[0].id == "virus:x"
    assert paths[0].edges[0].type == "has_pathogenicity"
    assert paths[0].citations == ["src:x"]
```

**Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_external_graph.py -q
```

Expected: FAIL with missing external graph adapter.

**Step 3: Write minimal implementation**

Create `src/viral_agent/external_graph.py`:

```python
from typing import Any, Protocol

from viral_agent.models import GraphEdge, GraphNode, GraphPath


class ExternalGraphClient(Protocol):
    def hierarchical_search(self, query: str, limit: int) -> list[dict[str, Any]]: ...


class ExternalGraphRagRetriever:
    def __init__(self, client: ExternalGraphClient) -> None:
        self._client = client

    def retrieve(self, query: str, limit: int = 5) -> list[GraphPath]:
        return [_to_path(item) for item in self._client.hierarchical_search(query, limit)]


def _to_path(item: dict[str, Any]) -> GraphPath:
    return GraphPath(
        nodes=[GraphNode(**node) for node in item["nodes"]],
        edges=[GraphEdge(**edge) for edge in item["edges"]],
        score=item["score"],
    )
```

**Step 4: Run external adapter tests**

Run:

```bash
pytest tests/test_external_graph.py -q
```

Expected: PASS.

**Step 5: Run all tests**

Run:

```bash
pytest -q
```

Expected: PASS.

**Step 6: Commit**

```bash
git add src/viral_agent/external_graph.py tests/test_external_graph.py
git commit -m "feat: add external graphrag adapter"
```

---

### Task 9: Add usage documentation and final verification

**Files:**
- Create: `README.md`

**Step 1: Write concise usage documentation**

Create `README.md`:

```markdown
# Viral Agent

Viral Agent is a Python GraphRAG framework for assessing biological virus pathogenicity from curated graph evidence.

## Retrieval flow

1. Match the user input to virus or species nodes.
2. Expand through taxonomy: virus → genus → family.
3. Expand through evidence: host, disease, pathogenicity, source.
4. Judge pathogenicity only from retrieved graph paths.
5. Return label, confidence, rationale, citations, and graph path details.

## Install

```bash
python -m pip install -e '.[dev]'
```

## CLI

```bash
viral-agent "Influenza A virus"
```

Example output:

```json
{
  "query": "Influenza A virus",
  "label": "pathogenic",
  "confidence": 1.0,
  "rationale": "Classified as pathogenic from GraphRAG evidence nodes: disease:influenza, pathogenicity:human-pathogen.",
  "citations": ["src:who-influenza"],
  "graph_paths": []
}
```

## Python API

```python
from viral_agent import PathogenicityAgent, build_demo_graphrag_retriever

agent = PathogenicityAgent(build_demo_graphrag_retriever())
assessment = agent.assess("Influenza A virus")
print(assessment.label)
print(assessment.citations)
```

## Connecting a real GraphRAG backend

Implement a client with:

```python
def hierarchical_search(query: str, limit: int) -> list[dict]:
    ...
```

Each returned path should contain `score`, `nodes`, and `edges`. Wrap the client with `ExternalGraphRagRetriever` and pass it to `PathogenicityAgent`.

## Safety

This tool classifies pathogenicity from curated evidence. It does not provide experimental protocols, pathogen engineering guidance, or unsafe operational details.
```

**Step 2: Run full test suite**

Run:

```bash
pytest -q
```

Expected: PASS.

**Step 3: Run CLI smoke test**

Run:

```bash
viral-agent "Influenza A virus"
```

Expected: JSON output with `"label": "pathogenic"`, taxonomy path nodes, and citation `src:who-influenza`.

**Step 4: Check git status**

Run:

```bash
git status --short
```

Expected: only intended files are changed before commit.

**Step 5: Commit**

```bash
git add README.md
git commit -m "docs: add graphrag usage guide"
```

---

## Final verification checklist

Run:

```bash
pytest -q
viral-agent "Influenza A virus"
git status --short
```

Expected:
- All tests pass.
- CLI returns `label=pathogenic` with citation `src:who-influenza`.
- Graph path output contains taxonomy nodes such as `genus:alphainfluenzavirus` and `family:orthomyxoviridae`.
- `git status --short` is clean after all commits.

---

## Future extension points

- Replace the in-memory graph with Neo4j, NetworkX, FalkorDB, or a graph/vector hybrid backend.
- Add synonym nodes for virus aliases and ICTV taxonomy names.
- Add source trust scoring and evidence recency weighting.
- Add contradiction handling when one path says pathogenic and another says low risk.
- Add an LLM judge constrained to returned graph paths for richer Chinese-language explanations.
