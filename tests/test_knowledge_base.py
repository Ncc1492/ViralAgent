from viral_agent.agent import PathogenicityAgent
from viral_agent.knowledge_base import build_demo_graphrag_retriever
from viral_agent.models import PathogenicityLabel


def test_demo_graph_classifies_influenza_a_as_pathogenic():
    agent = PathogenicityAgent(build_demo_graphrag_retriever())

    result = agent.assess("Influenza A virus")

    assert result.label is PathogenicityLabel.PATHOGENIC
    assert "src:who-influenza" in result.citations


def test_demo_graph_uses_taxonomy_for_precise_retrieval():
    retriever = build_demo_graphrag_retriever()

    paths = retriever.retrieve("Orthomyxoviridae influenza pathogenicity")

    node_ids = {node.id for path in paths for node in path.nodes}
    assert "family:orthomyxoviridae" in node_ids
    assert "genus:alphainfluenzavirus" in node_ids


def test_demo_graph_retrieves_from_family_only_query():
    retriever = build_demo_graphrag_retriever()

    paths = retriever.retrieve("Orthomyxoviridae")

    node_ids = {node.id for path in paths for node in path.nodes}
    assert "virus:influenza-a" in node_ids
    assert "family:orthomyxoviridae" in node_ids
    assert "src:who-influenza" in node_ids


def test_demo_agent_assesses_from_family_only_query():
    agent = PathogenicityAgent(build_demo_graphrag_retriever())

    result = agent.assess("Orthomyxoviridae")

    assert result.label is PathogenicityLabel.PATHOGENIC
    assert "src:who-influenza" in result.citations
