import json

from viral_agent.cli import assess_query


def test_assess_query_returns_pathogenicity_json():
    payload = assess_query("Influenza A virus")

    data = json.loads(payload)

    assert data["query"] == "Influenza A virus"
    assert data["label"] == "pathogenic"
    assert "src:who-influenza" in data["citations"]
    assert "graph_paths" in data
