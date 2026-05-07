from viral_agent.external_graph import ExternalGraphRagRetriever


class FakeGraphClient:
    def hierarchical_search(self, query: str, limit: int):
        return [
            {
                "score": 0.91,
                "nodes": [
                    {"id": "virus:x", "type": "virus", "name": "Virus X", "text": ""},
                    {"id": "pathogenicity:x", "type": "pathogenicity", "name": "Human pathogen", "text": "Pathogenic in humans."},
                    {"id": "src:x", "type": "source", "name": "Curated source", "text": ""},
                ],
                "edges": [
                    {"source": "virus:x", "target": "pathogenicity:x", "type": "has_pathogenicity", "weight": 1.0},
                    {"source": "pathogenicity:x", "target": "src:x", "type": "supported_by", "weight": 1.0},
                ],
            }
        ]


def test_external_graph_retriever_maps_client_paths():
    retriever = ExternalGraphRagRetriever(FakeGraphClient())

    paths = retriever.retrieve("Virus X")

    assert paths[0].nodes[0].id == "virus:x"
    assert paths[0].edges[0].type == "has_pathogenicity"
    assert paths[0].citations == ["src:x"]
