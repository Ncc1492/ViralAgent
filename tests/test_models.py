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


def test_graph_path_citations_come_from_supported_by_edges():
    path = GraphPath(
        nodes=[
            GraphNode(id="virus:x", type="virus", name="Virus X"),
            GraphNode(id="src:unrelated", type="source", name="Unrelated source"),
            GraphNode(id="src:supported", type="source", name="Supported source"),
        ],
        edges=[GraphEdge(source="virus:x", target="src:supported", type="supported_by")],
        score=0.8,
    )

    assert path.citations == ["src:supported"]


def test_unknown_assessment_has_empty_paths():
    assessment = PathogenicityAssessment.unknown("unknown virus")

    assert assessment.query == "unknown virus"
    assert assessment.label is PathogenicityLabel.UNKNOWN
    assert assessment.confidence == 0.0
    assert assessment.graph_paths == []
