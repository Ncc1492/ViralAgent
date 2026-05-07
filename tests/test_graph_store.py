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


def test_graph_store_expands_incoming_neighbors_by_edge_type():
    store = InMemoryGraphStore(
        nodes=[
            GraphNode(id="virus:influenza-a", type="virus", name="Influenza A virus"),
            GraphNode(id="genus:alphainfluenzavirus", type="genus", name="Alphainfluenzavirus"),
            GraphNode(id="family:orthomyxoviridae", type="family", name="Orthomyxoviridae"),
        ],
        edges=[
            GraphEdge(source="virus:influenza-a", target="genus:alphainfluenzavirus", type="belongs_to"),
            GraphEdge(source="genus:alphainfluenzavirus", target="family:orthomyxoviridae", type="belongs_to"),
        ],
    )

    neighbors = store.incoming_neighbors("family:orthomyxoviridae", edge_types={"belongs_to"})

    assert [node.id for node, edge in neighbors] == ["genus:alphainfluenzavirus"]
