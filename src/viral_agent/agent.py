import re

from viral_agent.models import GraphPath, PathogenicityAssessment, PathogenicityLabel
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
            confidence=min(max(path.score for path in paths) / 2, 1.0),
            rationale=self._rationale(label, paths),
            graph_paths=paths,
        )
        if assessment.label is not PathogenicityLabel.UNKNOWN and not assessment.citations:
            return PathogenicityAssessment.unknown(normalized_query)
        return assessment

    def _judge(self, paths: list[GraphPath]) -> PathogenicityLabel:
        text = " ".join(f"{node.name} {node.text}".lower() for path in paths for node in path.nodes)
        pathogenic_hits = _count_term_hits(text, _PATHOGENIC_TERMS) + bool(_PATHOGENIC_PATTERN.search(text))
        low_risk_hits = _count_term_hits(text, _LOW_RISK_TERMS)

        if pathogenic_hits > low_risk_hits:
            return PathogenicityLabel.PATHOGENIC
        if low_risk_hits > pathogenic_hits:
            return PathogenicityLabel.LOW_RISK
        return PathogenicityLabel.UNKNOWN

    def _rationale(self, label: PathogenicityLabel, paths: list[GraphPath]) -> str:
        node_ids = [node.id for path in paths for node in path.nodes if node.type in {"pathogenicity", "disease", "host"}]
        return f"Classified as {label.value} from GraphRAG evidence nodes: {', '.join(node_ids)}."


def _count_term_hits(text: str, terms: set[str]) -> int:
    return sum(bool(re.search(rf"\b{re.escape(term)}\b", text)) for term in terms)
