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

        taxonomy_frontier = [start.id]
        for _ in range(2):
            taxonomy_frontier = self._expand(taxonomy_frontier, self.TAXONOMY_EDGES, nodes, edges, seen)

        evidence_frontier = [node.id for node in nodes]
        for _ in range(2):
            evidence_frontier = self._expand(evidence_frontier, self.EVIDENCE_EDGES, nodes, edges, seen)

        score = 1.0 + sum(edge.weight for edge in edges) / 10
        return GraphPath(nodes=nodes, edges=edges, score=score)

    def _expand(
        self,
        frontier: list[str],
        edge_types: set[str],
        nodes: list[GraphNode],
        edges: list[GraphEdge],
        seen: set[str],
    ) -> list[str]:
        next_frontier: list[str] = []
        for current_id in frontier:
            for node, edge in self._store.neighbors(current_id, edge_types=edge_types):
                edges.append(edge)
                if node.id not in seen:
                    seen.add(node.id)
                    nodes.append(node)
                    next_frontier.append(node.id)
        return next_frontier
