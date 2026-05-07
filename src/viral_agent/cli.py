import argparse
import json

from viral_agent.agent import PathogenicityAgent
from viral_agent.knowledge_base import build_demo_graphrag_retriever
from viral_agent.models import PathogenicityAssessment


def assess_query(query: str) -> str:
    agent = PathogenicityAgent(build_demo_graphrag_retriever())
    assessment = agent.assess(query)
    return json.dumps(_to_payload(assessment), ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Assess virus pathogenicity using hierarchical GraphRAG.")
    parser.add_argument("query", help="Virus name, species, or short description")
    args = parser.parse_args()
    print(assess_query(args.query))


def _to_payload(assessment: PathogenicityAssessment) -> dict[str, object]:
    return {
        "query": assessment.query,
        "label": assessment.label.value,
        "confidence": assessment.confidence,
        "rationale": assessment.rationale,
        "citations": assessment.citations,
        "graph_paths": [
            {
                "score": path.score,
                "nodes": [{"id": node.id, "type": node.type, "name": node.name} for node in path.nodes],
                "edges": [{"source": edge.source, "target": edge.target, "type": edge.type} for edge in path.edges],
            }
            for path in assessment.graph_paths
        ],
    }
