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
