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

    def incoming_neighbors(self, node_id: str, edge_types: set[str] | None = None) -> list[tuple[GraphNode, GraphEdge]]:
        results: list[tuple[GraphNode, GraphEdge]] = []
        for edge in self._edges:
            if edge.target != node_id:
                continue
            if edge_types is not None and edge.type not in edge_types:
                continue
            node = self._nodes.get(edge.source)
            if node is not None:
                results.append((node, edge))
        return results


def _tokenize(value: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9]+", value.lower()))
