import re

from viral_agent.models import GraphNode, GraphPath, PathogenicityAssessment, PathogenicityLabel
from viral_agent.retrievers import GraphRagRetriever


_PATHOGENIC_TERMS = {"disease", "causes", "severe", "human pathogen", "zoonotic"}
_LOW_RISK_TERMS = {"low risk", "no known human pathogenicity", "non-pathogenic", "nonpathogenic", "not pathogenic"}
_PATHOGENIC_PATTERN = re.compile(r"(?<!non-)(?<!not )\bpathogenic\b")


class PathogenicityAgent:
    def __init__(self, retriever: GraphRagRetriever, retrieval_limit: int = 5) -> None:
        self._retriever = retriever
        self._retrieval_limit = retrieval_limit

    def assess(self, query: str) -> PathogenicityAssessment:
        normalized_query = query.strip()
        if not normalized_query:
            return PathogenicityAssessment.unknown(query)

        paths = self._retriever.retrieve(normalized_query, limit=self._retrieval_limit)
        paths = [path for path in paths if path.nodes]
        if not paths:
            return PathogenicityAssessment.unknown(normalized_query)

        label = self._judge(paths)
        assessment = PathogenicityAssessment(
            query=normalized_query,
            label=label,
            confidence=0.0 if label is PathogenicityLabel.UNKNOWN else min(max(path.score for path in paths) / 2, 1.0),
            rationale=self._rationale(label, paths),
            graph_paths=paths,
        )
        if assessment.label is not PathogenicityLabel.UNKNOWN and not _supported_evidence_citations(paths):
            return PathogenicityAssessment.unknown(normalized_query)
        return assessment

    def _judge(self, paths: list[GraphPath]) -> PathogenicityLabel:
        text = " ".join(f"{node.name} {node.text}".lower() for node in _supported_evidence_nodes(paths))
        pathogenic_hits = _count_term_hits(text, _PATHOGENIC_TERMS) + bool(_PATHOGENIC_PATTERN.search(text))
        low_risk_hits = _count_term_hits(text, _LOW_RISK_TERMS)

        if pathogenic_hits > low_risk_hits:
            return PathogenicityLabel.PATHOGENIC
        if low_risk_hits > pathogenic_hits:
            return PathogenicityLabel.LOW_RISK
        return PathogenicityLabel.UNKNOWN

    def _rationale(self, label: PathogenicityLabel, paths: list[GraphPath]) -> str:
        node_ids = [node.id for node in _supported_evidence_nodes(paths)]
        return f"Classified as {label.value} from GraphRAG evidence nodes: {', '.join(node_ids)}."


def _supported_evidence_nodes(paths: list[GraphPath]) -> list[GraphNode]:
    evidence_nodes: list[GraphNode] = []
    seen: set[str] = set()
    for path in paths:
        nodes = {node.id: node for node in path.nodes}
        for edge in path.edges:
            evidence_node = nodes.get(edge.source)
            source_node = nodes.get(edge.target)
            if edge.type != "supported_by" or evidence_node is None or source_node is None:
                continue
            if evidence_node.type not in {"pathogenicity", "disease"} or source_node.type != "source":
                continue
            if evidence_node.id not in seen:
                seen.add(evidence_node.id)
                evidence_nodes.append(evidence_node)
    return evidence_nodes


def _supported_evidence_citations(paths: list[GraphPath]) -> list[str]:
    citations: list[str] = []
    seen: set[str] = set()
    for path in paths:
        node_types = {node.id: node.type for node in path.nodes}
        for edge in path.edges:
            if edge.type != "supported_by":
                continue
            if node_types.get(edge.source) not in {"pathogenicity", "disease"} or node_types.get(edge.target) != "source":
                continue
            if edge.target not in seen:
                seen.add(edge.target)
                citations.append(edge.target)
    return citations


def _count_term_hits(text: str, terms: set[str]) -> int:
    return sum(bool(re.search(rf"\b{re.escape(term)}\b", text)) for term in terms)
