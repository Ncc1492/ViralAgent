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
