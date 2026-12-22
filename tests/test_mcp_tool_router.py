import numpy as np
import pytest
from sklearn.cluster import KMeans

from backend.agents.mcp_routing.agent_tools import AgentTool, AgentToolRegistry
from backend.agents.mcp_routing.tool_router import (
    MCPToolRouter,
    RoutingDecision,
    select_clusters_by_entropy,
)


class FakeEmbeddingModel:
    def encode(self, texts, show_progress_bar=False):
        vectors = []
        for text in texts:
            value = text.lower()
            if "new angle" in value:
                vectors.append([0.8, 0.6, 0.0])
            elif "alpha" in value:
                vectors.append([1.0, 0.0, 0.0])
            elif "beta" in value:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return np.asarray(vectors, dtype=float)


def make_tool(name, category):
    return AgentTool(
        name=name,
        description=f"Capability for {category}",
        input_schema={"type": "object"},
        category=category,
        domain_tags=[category],
        priority=1,
    )


def make_registry(tools):
    registry = AgentToolRegistry()
    for name in registry.list_tool_names():
        registry.unregister(name)
    for tool in tools:
        registry.register(tool)
    return registry


def make_router(registry, **kwargs):
    return MCPToolRouter(
        registry=registry,
        embedding_model=FakeEmbeddingModel(),
        persist_path=kwargs.pop("persist_path", ""),
        **kwargs,
    )


def test_entropy_selects_top_one_for_low_uncertainty():
    probs = [0.97, 0.01, 0.01, 0.01]
    selected, distribution, entropy = select_clusters_by_entropy(
        np.log(probs), temperature=1.0
    )
    assert selected == [0]
    assert entropy < 0.35
    assert list(distribution.values()) == sorted(distribution.values(), reverse=True)


def test_entropy_selects_top_two_for_medium_uncertainty():
    probs = [0.70, 0.20, 0.05, 0.05]
    selected, _, entropy = select_clusters_by_entropy(np.log(probs), temperature=1.0)
    assert selected == [0, 1]
    assert 0.35 < entropy <= 0.70


def test_entropy_selects_top_three_for_high_uncertainty():
    probs = [0.40, 0.30, 0.20, 0.10]
    selected, _, entropy = select_clusters_by_entropy(np.log(probs), temperature=1.0)
    assert selected == [0, 1, 2]
    assert entropy > 0.70


def test_entropy_handles_single_cluster_and_non_finite_scores():
    assert select_clusters_by_entropy(np.array([np.nan]))[0] == [0]
    selected, probabilities, entropy = select_clusters_by_entropy(
        np.array([np.nan, np.nan]), cluster_ids=[4, 9]
    )
    assert selected == [4, 9]
    assert probabilities == {4: 0.5, 9: 0.5}
    assert entropy == pytest.approx(1.0)


def test_fit_builds_domain_subdomain_tool_hierarchy():
    tools = [
        make_tool("alpha_one", "alpha"), make_tool("alpha_two", "alpha"),
        make_tool("beta_one", "beta"), make_tool("beta_two", "beta"),
    ]
    router = make_router(make_registry(tools), n_tool_clusters=3)
    router.fit_tool_clusters()

    assert router.is_trained
    assert set(router.tool_domain_map) == {tool.name for tool in tools}
    assert set(router.tool_subdomain_map) == {tool.name for tool in tools}
    assert router.subdomain_cluster_map
    assert router.subdomain_centroids
    for domain_id, subdomains in router.subdomain_cluster_map.items():
        assert set(subdomains) == set(router.subdomain_centroids[domain_id])
        assert all(subdomains.values())


def test_new_tool_uses_nearest_domain_and_subdomain_centroids():
    tools = [
        make_tool("alpha_one", "alpha"), make_tool("alpha_two", "alpha"),
        make_tool("beta_one", "beta"), make_tool("beta_two", "beta"),
    ]
    registry = make_registry(tools)
    router = make_router(registry, n_tool_clusters=2, drift_threshold=1.0)
    router.fit_tool_clusters()
    old_centroids = router.tool_kmeans.cluster_centers_.copy()
    expected_domain = int(np.argmin(np.linalg.norm(old_centroids - [1.0, 0.0, 0.0], axis=1)))

    new_tool = make_tool("alpha_new", "alpha")
    registry.register(new_tool)

    assert router.tool_domain_map[new_tool.name] == expected_domain
    assert new_tool.name in router.subdomain_cluster_map[expected_domain][
        router.tool_subdomain_map[new_tool.name]
    ]


def test_registration_updates_centroids_without_full_recluster_below_drift():
    tools = [make_tool("alpha_one", "alpha"), make_tool("alpha_two", "alpha")]
    registry = make_registry(tools)
    router = make_router(registry, n_tool_clusters=2, drift_threshold=1.0)
    router.fit_tool_clusters()
    domain_id = router.tool_domain_map["alpha_one"]
    old_domain_centroid = router.tool_kmeans.cluster_centers_[domain_id].copy()
    subdomain_id = router.tool_subdomain_map["alpha_one"]
    old_sub_centroid = router.subdomain_centroids[domain_id][subdomain_id].copy()
    old_domain_count = len(router.tool_cluster_map[domain_id])
    old_sub_count = router.subdomain_counts[domain_id][subdomain_id]
    original_fit = router.fit_tool_clusters
    fit_calls = []

    def counted_fit():
        fit_calls.append(True)
        return original_fit()

    router.fit_tool_clusters = counted_fit
    new_tool = make_tool("alpha_new_angle", "alpha new angle")
    registry.register(new_tool)
    new_embedding = np.array([0.8, 0.6, 0.0])

    assert not fit_calls
    np.testing.assert_allclose(
        router.tool_kmeans.cluster_centers_[domain_id],
        (old_domain_centroid * old_domain_count + new_embedding) / (old_domain_count + 1),
    )
    np.testing.assert_allclose(
        router.subdomain_centroids[domain_id][subdomain_id],
        (old_sub_centroid * old_sub_count + new_embedding) / (old_sub_count + 1),
    )


def test_registration_reclusters_when_drift_exceeds_threshold():
    registry = make_registry([
        make_tool("alpha_one", "alpha"), make_tool("alpha_two", "alpha")
    ])
    router = make_router(registry, n_tool_clusters=2, drift_threshold=0.001)
    router.fit_tool_clusters()
    original_fit = router.fit_tool_clusters
    fit_calls = []

    def counted_fit():
        fit_calls.append(True)
        return original_fit()

    router.fit_tool_clusters = counted_fit
    registry.register(make_tool("beta_new", "beta"))

    assert fit_calls
    assert router.is_trained
    assert "beta_new" in router.tool_domain_map


def test_silhouette_k_selection_is_safe_for_small_and_separated_data():
    registry = make_registry([make_tool("alpha", "alpha")])
    router = make_router(registry, n_tool_clusters=5)
    assert router._select_silhouette_k(np.array([[1.0, 0.0]]), 5) == 1
    embeddings = np.array([
        [1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [0.01, 0.99]
    ])
    assert router._select_silhouette_k(embeddings, 3) == 2


def test_route_returns_entropy_probability_order_and_multiple_candidates():
    tools = [
        make_tool("alpha_one", "alpha"), make_tool("alpha_two", "alpha"),
        make_tool("beta_one", "beta"), make_tool("beta_two", "beta"),
    ]
    router = make_router(
        make_registry(tools), n_tool_clusters=2,
        low_entropy_threshold=0.0, high_entropy_threshold=0.01,
        confidence_threshold=0.0,
    )
    router.fit_tool_clusters()
    decision = router.route_query("alpha query")

    assert len(decision.selected_cluster_ids) == 2
    assert len(decision.candidate_tool_names) >= 1
    expected_candidates = {
        name
        for cluster_id in decision.selected_cluster_ids
        for name in router.tool_cluster_map[cluster_id]
    }
    assert set(decision.candidate_tool_names) == expected_candidates
    assert list(decision.cluster_probabilities.values()) == sorted(
        decision.cluster_probabilities.values(), reverse=True
    )
    assert decision.normalized_entropy == pytest.approx(router.last_normalized_entropy)


def test_hierarchy_persistence_round_trip(tmp_path):
    tools = [
        make_tool("alpha_one", "alpha"), make_tool("alpha_two", "alpha"),
        make_tool("beta_one", "beta"), make_tool("beta_two", "beta"),
    ]
    registry = make_registry(tools)
    path = tmp_path / "mcp_hierarchy.pkl"
    router = make_router(registry, n_tool_clusters=2, persist_path=str(path))
    router.fit_tool_clusters()
    loaded = make_router(registry, n_tool_clusters=2, persist_path=str(path))

    assert path.exists()
    assert loaded.is_trained
    assert loaded.tool_domain_map == router.tool_domain_map
    assert loaded.tool_subdomain_map == router.tool_subdomain_map


def test_monitoring_snapshot_exposes_actual_centroids_and_cluster_scores():
    tools = [
        make_tool("alpha_one", "alpha"), make_tool("alpha_two", "alpha"),
        make_tool("beta_one", "beta"), make_tool("beta_two", "beta"),
    ]
    router = make_router(make_registry(tools), n_tool_clusters=2)
    router.fit_tool_clusters()
    snapshot = router.get_monitoring_snapshot()

    assert snapshot["available"] is True
    assert snapshot["indexed_tool_count"] == len(tools)
    assert snapshot["selected_domain_k"] == len(router.tool_cluster_map)
    for domain in snapshot["domains"]:
        assert domain["centroid"]["dimensions"] == router.tool_embeddings.shape[1]
        assert domain["centroid"]["values"]
        for subdomain in domain["subdomains"]:
            assert subdomain["centroid"]["values"]
            assert all(tool["name"] for tool in subdomain["tools"])


def test_single_cluster_entropy_is_none_and_selected_cluster_is_top_one():
    selected, probabilities, entropy = select_clusters_by_entropy(
        np.array([0.25]), cluster_ids=[7]
    )
    assert selected == [7]
    assert probabilities == {7: 1.0}
    assert entropy is None


def test_empty_hierarchy_entropy_is_none():
    assert select_clusters_by_entropy(np.array([])) == ([], {}, None)


def test_embedding_failure_returns_explicit_fallback_reason():
    class FailingEmbeddingModel:
        def encode(self, texts, show_progress_bar=False):
            raise RuntimeError("controlled embedding failure")

    registry = make_registry([make_tool("alpha_one", "alpha")])
    router = MCPToolRouter(
        registry=registry,
        embedding_model=FailingEmbeddingModel(),
        persist_path="",
    )
    router.is_trained = True
    router.tool_names = ["alpha_one"]
    router.tool_embeddings = np.array([[1.0, 0.0]])
    router.tool_cluster_map = {0: ["alpha_one"]}
    router.tool_kmeans = KMeans(n_clusters=1, random_state=42).fit([[1.0, 0.0]])
    decision = router.route_query("retrieval query")

    assert decision.is_fallback is True
    assert decision.normalized_entropy is None
    assert decision.selected_cluster_ids == []
    assert decision.candidate_tool_names == []
    assert "embedding_or_routing_error" in (decision.fallback_reason or "")


def test_routing_decision_propagates_request_metadata():
    registry = make_registry([
        make_tool("alpha_one", "alpha"), make_tool("alpha_two", "alpha"),
        make_tool("beta_one", "beta"), make_tool("beta_two", "beta"),
    ])
    router = make_router(registry, n_tool_clusters=2, confidence_threshold=0.0)
    router.fit_tool_clusters()
    decision = router.route_query("policy information with citations")

    assert decision.routing_method == "entropy_adaptive_soft_routing"
    assert decision.request_id
    assert decision.timestamp
    assert sum(decision.cluster_probabilities.values()) == pytest.approx(1.0)
    assert decision.normalized_entropy is None or 0 <= decision.normalized_entropy <= 1


def test_supervisor_node_propagates_routing_details(monkeypatch):
    from backend.agents import graph as graph_module

    decision = RoutingDecision(
        tool_name="retrieve_semantic",
        category="retrieval",
        confidence=0.72,
        cluster_id=1,
        cluster_label="tool_cluster_1",
        selected_cluster_ids=[1, 0],
        cluster_probabilities={1: 0.72, 0: 0.28},
        normalized_entropy=0.60,
        candidate_tool_names=["retrieve_semantic", "retrieve_multi_hop"],
        cosine_similarity_scores={1: 0.25, 0: 0.10},
        candidate_tool_scores={"retrieve_semantic": 0.25, "retrieve_multi_hop": 0.20},
        routing_method="entropy_adaptive_soft_routing",
        original_query="original policy question",
        rewritten_query="rewritten policy question",
        entropy_thresholds={"low": 0.35, "high": 0.70},
    )
    monkeypatch.setattr(graph_module.mcp_tool_router, "route_query", lambda query: decision)

    result = graph_module.supervisor_node({
        "query": "rewritten policy question",
        "original_query": "original policy question",
        "selected_domain": "general",
        "subtasks": ["rewritten policy question"],
        "selected_tools": [],
    })

    details = result["mcp_routing_details"]
    assert details["routing_method"] == "entropy_adaptive_soft_routing"
    assert details["selected_cluster_ids"] == [1, 0]
    assert details["candidate_tool_names"] == ["retrieve_semantic", "retrieve_multi_hop"]
    assert details["normalized_entropy"] == 0.60
    assert details["executed_agent"] == "retrieval_agent"


def test_temporary_tool_register_rebuild_and_cleanup():
    tools = [make_tool("alpha_one", "alpha"), make_tool("alpha_two", "alpha")]
    registry = make_registry(tools)
    router = make_router(registry, n_tool_clusters=2, drift_threshold=1.0)
    router.fit_tool_clusters()

    temporary = AgentTool(
        name="temporary_retrieval_probe",
        description="A development-only retrieval probe",
        input_schema={"type": "object"},
        category="retrieval",
        domain_tags=["retrieval", "development"],
    )
    before = router.get_monitoring_snapshot()
    router.register_temporary_tool(temporary)
    after_register = router.get_monitoring_snapshot()

    assert after_register["registered_tool_count"] == before["registered_tool_count"] + 1
    assert after_register["indexed_tool_count"] == before["indexed_tool_count"] + 1
    assert router.incremental_update_count >= 1

    rebuilt = router.rebuild_hierarchy()
    assert rebuilt["reclustering"]["last_reason"] == "development_manual_rebuild"
    assert rebuilt["reclustering"]["count"] >= before["reclustering"]["count"] + 1

    cleaned = router.cleanup_temporary_tools()
    final_snapshot = router.get_monitoring_snapshot()
    assert cleaned["removed"] == ["temporary_retrieval_probe"]
    assert final_snapshot["registered_tool_count"] == before["registered_tool_count"]
    assert final_snapshot["indexed_tool_count"] == before["indexed_tool_count"]


def test_latest_routing_monitor_is_scoped_to_user():
    router = make_router(make_registry([make_tool("alpha_one", "alpha")]))
    router.record_latest_routing(10, "actual query", {"normalized_entropy": 0.4})

    assert router.get_latest_routing(10)["query"] == "actual query"
    assert router.get_latest_routing(10)["normalized_entropy"] == 0.4
    assert router.get_latest_routing(11)["available"] is False
