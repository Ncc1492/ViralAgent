# Viral Agent

Viral Agent is a Python GraphRAG framework for assessing biological virus pathogenicity from curated graph evidence.

## Retrieval flow

1. Match the user input to virus or species nodes.
2. Expand through taxonomy: virus → genus → family.
3. Expand through evidence: host, disease, pathogenicity, source.
4. Judge pathogenicity only from retrieved graph paths.
5. Return label, confidence, rationale, citations, and graph path details.

## Install

```bash
python -m pip install -e '.[dev]'
```

## CLI

```bash
viral-agent "Influenza A virus"
```

Example output:

```json
{
  "query": "Influenza A virus",
  "label": "pathogenic",
  "confidence": 1.0,
  "rationale": "Classified as pathogenic from GraphRAG evidence nodes: disease:influenza, pathogenicity:human-pathogen.",
  "citations": ["src:who-influenza"],
  "graph_paths": []
}
```

## Python API

```python
from viral_agent import PathogenicityAgent, build_demo_graphrag_retriever

agent = PathogenicityAgent(build_demo_graphrag_retriever())
assessment = agent.assess("Influenza A virus")
print(assessment.label)
print(assessment.citations)
```

## Connecting a real GraphRAG backend

Implement a client with:

```python
def hierarchical_search(query: str, limit: int) -> list[dict]:
    ...
```

Each returned path should contain `score`, `nodes`, and `edges`. Wrap the client with `ExternalGraphRagRetriever` and pass it to `PathogenicityAgent`.

## Safety

This tool classifies pathogenicity from curated evidence. It does not provide experimental protocols, pathogen engineering guidance, or unsafe operational details.
