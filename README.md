# Viral Agent

Viral Agent is a Python GraphRAG framework for assessing biological virus pathogenicity from curated graph evidence.

## Retrieval flow

1. Match the user input to virus, species, genus, or family nodes.
2. Resolve taxonomy matches to related virus or species evidence paths.
3. Expand through taxonomy: virus → genus → family.
4. Expand through evidence: host, disease, pathogenicity, source.
5. Judge pathogenicity only from retrieved graph paths with source citations.
6. Return label, confidence, rationale, citations, and graph path details.

## Development setup

```bash
uv sync --extra dev
uv run pytest -q
```

## CLI

```bash
uv run viral-agent "Influenza A virus"
```

Example output:

```json
{
  "query": "Influenza A virus",
  "label": "pathogenic",
  "confidence": 0.85,
  "rationale": "Classified as pathogenic from GraphRAG evidence nodes: disease:influenza, pathogenicity:human-pathogen.",
  "citations": ["src:who-influenza"],
  "graph_paths": [
    {
      "score": 1.7,
      "nodes": [
        {"id": "virus:influenza-a", "type": "virus", "name": "Influenza A virus"},
        {"id": "genus:alphainfluenzavirus", "type": "genus", "name": "Alphainfluenzavirus"},
        {"id": "family:orthomyxoviridae", "type": "family", "name": "Orthomyxoviridae"},
        {"id": "host:human", "type": "host", "name": "Humans"},
        {"id": "disease:influenza", "type": "disease", "name": "Influenza"},
        {"id": "pathogenicity:human-pathogen", "type": "pathogenicity", "name": "Human pathogen"},
        {"id": "src:who-influenza", "type": "source", "name": "WHO influenza overview"}
      ]
    }
  ]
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
