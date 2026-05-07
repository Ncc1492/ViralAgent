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
        candidate_ids = self._candidate_ids(query, limit)
        paths = [self._build_path(node_id) for node_id in candidate_ids]
        return sorted(paths, key=lambda path: path.score, reverse=True)[:limit]

    def _candidate_ids(self, query: str, limit: int) -> list[str]:
        direct_ids = self._store.find_nodes(query, types={"virus", "species"}, limit=limit)
        taxonomy_ids = self._store.find_nodes(query, types={"family", "genus", "species"}, limit=limit)
        candidate_ids = [*direct_ids]
        seen = set(candidate_ids)
        for node_id in taxonomy_ids:
            for descendant_id in self._taxonomy_descendant_ids(node_id):
                if descendant_id not in seen:
                    seen.add(descendant_id)
                    candidate_ids.append(descendant_id)
        return candidate_ids[:limit]

    def _taxonomy_descendant_ids(self, node_id: str) -> list[str]:
        descendant_ids: list[str] = []
        frontier = [node_id]
        seen = {node_id}
        for _ in range(3):
            next_frontier: list[str] = []
            for current_id in frontier:
                for node, edge in self._store.incoming_neighbors(current_id, edge_types=self.TAXONOMY_EDGES):
                    if node.id in seen:
                        continue
                    seen.add(node.id)
                    next_frontier.append(node.id)
                    if node.type in {"virus", "species"}:
                        descendant_ids.append(node.id)
            frontier = next_frontier
        return descendant_ids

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
