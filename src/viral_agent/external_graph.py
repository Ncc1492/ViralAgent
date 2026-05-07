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
