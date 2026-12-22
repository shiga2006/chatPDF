from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

import frontend.views.settings as settings


def test_system_settings_renders_monitor_tabs_from_backend_payloads(tmp_path, monkeypatch):
    routing_data = {
        "available": True,
        "query": "What is the policy?",
        "routing_query": "What is the policy?",
        "status": "selected",
        "normalized_entropy": 0.42,
        "cluster_probabilities": {"1": 0.72, "0": 0.28},
        "selected_clusters": [{"id": 1, "label": "Domain 1", "probability": 0.72}],
        "selected_cluster_ids": [1],
        "candidate_tool_names": ["retrieve_semantic"],
        "candidate_tools": [{
            "name": "retrieve_semantic",
            "category": "retrieval",
            "description": "Semantic search",
        }],
        "executed_agent": "retrieval_agent",
        "execution_status": "single_agent_selected",
        "multi_cluster_execution_supported": False,
    }
    cluster_data = {
        "available": True,
        "status": "trained",
        "registered_tool_count": 1,
        "indexed_tool_count": 1,
        "embedding_model": "all-MiniLM-L6-v2",
        "selected_domain_k": 1,
        "domain_silhouette_score": None,
        "selected_subdomain_k": {"0": 1},
        "subdomain_silhouette_scores": {"0": None},
        "drift": {"metric": "cosine", "threshold": 0.25, "last_score": None},
        "reclustering": {"status": "completed", "count": 1, "last_reason": "initial_fit"},
        "newly_registered_tools": [],
        "domains": [{
            "id": 0,
            "label": "Domain 0",
            "tool_count": 1,
            "category_counts": {"retrieval": 1},
            "centroid": {"dimensions": 3, "l2_norm": 1.0, "values": [1.0, 0.0, 0.0]},
            "subdomains": [{
                "id": 0,
                "label": "Sub-domain 0",
                "tool_count": 1,
                "centroid": {"dimensions": 3, "l2_norm": 1.0, "values": [1.0, 0.0, 0.0]},
                "tools": [{
                    "name": "retrieve_semantic",
                    "category": "retrieval",
                    "description": "Semantic search",
                    "domain_id": 0,
                    "subdomain_id": 0,
                    "newly_registered": False,
                }],
            }],
        }],
    }
    monkeypatch.setattr(settings, "get_latest_routing_monitor", lambda: routing_data)
    monkeypatch.setattr(settings, "get_cluster_monitor", lambda: cluster_data)
    monkeypatch.setattr(
        settings.requests,
        "get",
        lambda *args, **kwargs: SimpleNamespace(status_code=200, json=lambda: {}),
    )

    harness = tmp_path / "settings_monitor_app.py"
    harness.write_text(
        "from frontend.views.settings import show_settings\nshow_settings()\n",
        encoding="utf-8",
    )
    app = AppTest.from_file(str(harness)).run(timeout=10)

    assert not app.exception
    rendered_text = str(app)
    assert "Phase 2" in rendered_text
    assert "What is the policy?" in rendered_text
    assert "retrieve_semantic" in rendered_text
    assert "Domain 0" in rendered_text
