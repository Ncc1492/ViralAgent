from viral_agent.models import GraphEdge, GraphNode, GraphPath, PathogenicityAssessment, PathogenicityLabel


def test_graph_path_exposes_evidence_citations():
    source = GraphNode(
        id="src:ictv",
        type="source",
        name="ICTV profile",
        text="Taxonomy and classification source.",
    )
    path = GraphPath(
        nodes=[
            GraphNode(id="virus:influenza-a", type="virus", name="Influenza A virus", text="A pathogenic virus."),
            GraphNode(id="pathogenicity:human", type="pathogenicity", name="Human pathogen"),
            source,
        ],
        edges=[GraphEdge(source="pathogenicity:human", target="src:ictv", type="supported_by")],
        score=0.95,
    )

    assert path.citations == ["src:ictv"]


def test_graph_path_citations_exclude_non_evidence_sources():
    path = GraphPath(
        nodes=[
            GraphNode(id="virus:x", type="virus", name="Virus X"),
            GraphNode(id="pathogenicity:x", type="pathogenicity", name="Human pathogen"),
            GraphNode(id="src:taxonomy", type="source", name="Taxonomy source"),
            GraphNode(id="src:evidence", type="source", name="Evidence source"),
        ],
        edges=[
            GraphEdge(source="virus:x", target="src:taxonomy", type="supported_by"),
            GraphEdge(source="pathogenicity:x", target="src:evidence", type="supported_by"),
        ],
        score=0.8,
    )

    assert path.citations == ["src:evidence"]


def test_unknown_assessment_has_empty_paths():
    assessment = PathogenicityAssessment.unknown("unknown virus")

    assert assessment.query == "unknown virus"
    assert assessment.label is PathogenicityLabel.UNKNOWN
    assert assessment.confidence == 0.0
    assert assessment.graph_paths == []
