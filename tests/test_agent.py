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


def test_agent_judges_low_risk_from_non_pathogenic_phrase():
    agent = build_agent(
        nodes=[
            GraphNode(id="virus:phage-demo", type="virus", name="Demo bacteriophage"),
            GraphNode(id="pathogenicity:low", type="pathogenicity", name="Pathogenicity status", text="Non-pathogenic in humans."),
            GraphNode(id="src:curated", type="source", name="Curated source"),
        ],
        edges=[
            GraphEdge("virus:phage-demo", "pathogenicity:low", "has_pathogenicity"),
            GraphEdge("pathogenicity:low", "src:curated", "supported_by"),
        ],
    )

    result = agent.assess("demo bacteriophage")

    assert result.label is PathogenicityLabel.LOW_RISK


def test_agent_judges_low_risk_from_not_pathogenic_phrase():
    agent = build_agent(
        nodes=[
            GraphNode(id="virus:phage-demo", type="virus", name="Demo bacteriophage"),
            GraphNode(id="pathogenicity:low", type="pathogenicity", name="Pathogenicity status", text="Not pathogenic in humans."),
            GraphNode(id="src:curated", type="source", name="Curated source"),
        ],
        edges=[
            GraphEdge("virus:phage-demo", "pathogenicity:low", "has_pathogenicity"),
            GraphEdge("pathogenicity:low", "src:curated", "supported_by"),
        ],
    )

    result = agent.assess("demo bacteriophage")

    assert result.label is PathogenicityLabel.LOW_RISK


def test_agent_returns_unknown_for_conflicting_supported_evidence():
    agent = build_agent(
        nodes=[
            GraphNode(id="virus:demo", type="virus", name="Demo virus"),
            GraphNode(id="pathogenicity:human", type="pathogenicity", name="Human pathogen", text="Pathogenic in humans."),
            GraphNode(id="pathogenicity:low", type="pathogenicity", name="Low risk", text="No known human pathogenicity."),
            GraphNode(id="src:pathogenic", type="source", name="Pathogenic source"),
            GraphNode(id="src:low", type="source", name="Low-risk source"),
        ],
        edges=[
            GraphEdge("virus:demo", "pathogenicity:human", "has_pathogenicity"),
            GraphEdge("virus:demo", "pathogenicity:low", "has_pathogenicity"),
            GraphEdge("pathogenicity:human", "src:pathogenic", "supported_by"),
            GraphEdge("pathogenicity:low", "src:low", "supported_by"),
        ],
    )

    result = agent.assess("demo virus")

    assert result.label is PathogenicityLabel.UNKNOWN
    assert result.citations == ["src:pathogenic", "src:low"]


def test_agent_returns_unknown_without_source_citations():
    agent = build_agent(
        nodes=[
            GraphNode(id="virus:influenza-a", type="virus", name="Influenza A virus"),
            GraphNode(id="pathogenicity:human", type="pathogenicity", name="Human pathogen", text="Pathogenic in humans."),
        ],
        edges=[GraphEdge("virus:influenza-a", "pathogenicity:human", "has_pathogenicity")],
    )

    result = agent.assess("influenza a")

    assert result.label is PathogenicityLabel.UNKNOWN
    assert result.confidence == 0.0
    assert result.citations == []


def test_agent_returns_unknown_without_graph_evidence():
    agent = build_agent(nodes=[], edges=[])

    result = agent.assess("unrecognized virus")

    assert result.label is PathogenicityLabel.UNKNOWN
    assert result.confidence == 0.0
    assert result.citations == []
