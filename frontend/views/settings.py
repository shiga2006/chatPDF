import requests
import streamlit as st
import pandas as pd
from frontend.utils import (
    API_URL,
    get_cluster_monitor,
    get_latest_routing_monitor,
    register_test_mcp_tool,
    cleanup_test_mcp_tools,
    rebuild_test_hierarchy,
)


def _show_soft_routing_analytics():
    monitor = get_latest_routing_monitor()
    if not monitor:
        st.info("Routing monitor data is unavailable. Check that the backend is running.")
        return
    if not monitor.get("available"):
        st.info(monitor.get("message", "No routing decision has been recorded yet."))
        st.caption("Submit a question in Chat Workspace to populate C1 analytics.")
        return

    st.markdown("#### Latest query")
    st.info(monitor.get("query") or "Query not reported by the backend.")
    if monitor.get("routing_query") and monitor.get("routing_query") != monitor.get("query"):
        st.caption(f"Query used for routing: {monitor['routing_query']}")

    status = monitor.get("status", "unknown")
    status_labels = {
        "selected": "MCP clustering selected",
        "fallback": "MCP keyword/ultimate fallback",
        "fallback_to_query_intent": "Fell through to query-intent routing",
        "fallback_to_supervisor": "Fell through to supervisor routing",
        "bypassed": "MCP routing bypassed by keyword override",
        "unavailable": "Routing details unavailable",
    }
    st.caption(f"Decision status: **{status_labels.get(status, status)}**")

    entropy = monitor.get("normalized_entropy")
    selected_clusters = monitor.get("selected_clusters") or []
    probabilities = monitor.get("cluster_probabilities") or {}
    candidate_tools = monitor.get("candidate_tools") or []
    first, second, third = st.columns(3)
    first.metric("Normalized entropy", f"{entropy:.3f}" if isinstance(entropy, (float, int)) else "—")
    second.metric("Selected clusters", len(selected_clusters))
    third.metric("Candidate MCP tools", len(candidate_tools))

    if isinstance(entropy, (int, float)):
        st.progress(float(min(1.0, max(0.0, entropy))), text="Routing uncertainty (0 = concentrated, 1 = uniform)")
    else:
        st.caption("Entropy is not available for this routing path.")

    if probabilities:
        probability_rows = [
            {"Cluster": f"Domain {cluster_id}", "Probability": float(probability)}
            for cluster_id, probability in probabilities.items()
        ]
        st.markdown("#### Cluster probability distribution")
        st.bar_chart(pd.DataFrame(probability_rows).set_index("Cluster"))
    else:
        st.info("No cluster probability distribution was returned for this decision.")

    if selected_clusters:
        st.markdown("#### Selected-cluster cards")
        cols = st.columns(min(3, len(selected_clusters)))
        for index, cluster in enumerate(selected_clusters):
            with cols[index % len(cols)]:
                st.metric(
                    cluster.get("label", f"Domain {cluster.get('id', '?')}"),
                    f"{cluster['probability']:.3f}" if isinstance(cluster.get("probability"), (float, int)) else "—",
                )
                st.caption(f"Cluster ID: {cluster.get('id', '—')}")

    cosine_scores = monitor.get("cosine_similarity_scores") or {}
    if cosine_scores:
        st.markdown("#### Cosine similarity scores")
        st.bar_chart(pd.DataFrame([
            {"Domain": f"Domain {cluster_id}", "Similarity": float(score)}
            for cluster_id, score in cosine_scores.items()
        ]).set_index("Domain"))

    thresholds = monitor.get("entropy_thresholds") or {}
    if thresholds:
        st.caption(
            f"Entropy thresholds: low <= {thresholds.get('low', '—')} · medium <= {thresholds.get('high', '—')} · high otherwise"
        )

    with st.expander("Routing decision details", expanded=False):
        st.write("**Routing method:**", monitor.get("routing_method", "—"))
        st.write("**Request ID:**", monitor.get("request_id", "—"))
        st.write("**Timestamp:**", monitor.get("timestamp", monitor.get("recorded_at", "—")))
        st.write("**Selected tool:**", monitor.get("tool_name") or monitor.get("selected_tool") or "Not selected")
        st.write("**Category:**", monitor.get("category", "—"))
        st.write("**Executed LangGraph agent:**", monitor.get("executed_agent") or "Not reported")
        st.write("**Execution status:**", monitor.get("execution_status", "Not reported"))
        st.write("**Confidence:**", monitor.get("confidence", "—"))
        st.write("**Fallback:**", monitor.get("is_fallback", "—"))
        st.write("**Multiple clusters selected:**", monitor.get("multiple_clusters_selected", False))
        st.write("**Multiple clusters executed:**", monitor.get("multiple_clusters_executed", False))
        st.write("**Multiple-cluster execution supported:**", monitor.get("multi_cluster_execution_supported", False))
        if monitor.get("fallback_reason"):
            st.write("**Fallback reason:**", monitor["fallback_reason"])
        if monitor.get("bypass_reason"):
            st.write("**Bypass reason:**", monitor["bypass_reason"])

    if candidate_tools:
        st.markdown("#### Retrieved candidate MCP tools")
        candidate_scores = monitor.get("candidate_tool_scores") or {}
        candidate_rows = []
        for rank, candidate in enumerate(candidate_tools, start=1):
            name = candidate.get("name", "")
            candidate_rows.append({
                "Rank": rank,
                "Tool": name,
                "Category": candidate.get("category", "—"),
                "Similarity": candidate_scores.get(name),
                "Priority": candidate.get("priority"),
            })
        if candidate_rows:
            st.dataframe(pd.DataFrame(candidate_rows), use_container_width=True, hide_index=True)
    elif status in {"selected", "fallback_to_query_intent", "fallback_to_supervisor"}:
        st.info("The backend did not return candidate tool details for this routing decision.")


def _show_hierarchy_explorer():
    snapshot = get_cluster_monitor()
    if not snapshot:
        st.info("Cluster hierarchy data is unavailable. Check that the backend is running.")
        return
    if not snapshot.get("available"):
        st.info(snapshot.get("message", "No trained MCP hierarchy is available."))
        return

    st.caption(
        f"Embedding model: {snapshot.get('embedding_model', '—')} · "
        f"Registered tools: {snapshot.get('registered_tool_count', 0)} · "
        f"Indexed tools: {snapshot.get('indexed_tool_count', 0)}"
    )
    k_col, score_col, recluster_col = st.columns(3)
    k_col.metric("Selected domain K", snapshot.get("selected_domain_k", "—"))
    domain_score = snapshot.get("domain_silhouette_score")
    score_col.metric("Domain silhouette score", f"{domain_score:.3f}" if isinstance(domain_score, (float, int)) else "Not available")
    reclustering = snapshot.get("reclustering") or {}
    recluster_col.metric("Re-clustering status", reclustering.get("status", "unknown"))
    st.caption(
        f"Re-cluster count: {reclustering.get('count', 0)} · "
        f"Last reason: {reclustering.get('last_reason', '—')} · "
        f"Last run: {reclustering.get('last_at') or '—'}"
    )

    drift = snapshot.get("drift") or {}
    drift_score = drift.get("last_score")
    st.markdown("#### Centroid drift")
    drift_left, drift_right = st.columns(2)
    drift_left.metric("Latest drift", f"{drift_score:.4f}" if isinstance(drift_score, (float, int)) else "No incremental update yet")
    drift_right.metric("Configured threshold", f"{drift.get('threshold', 0):.4f}")
    st.caption(
        f"Metric: {drift.get('metric', '—')} · "
        f"Incremental updates: {snapshot.get('incremental_update_count', drift.get('incremental_update_count', 0))} · "
        f"Last incremental update: {drift.get('last_incremental_update_at') or '—'}"
    )

    if snapshot.get("dev_tools_enabled"):
        with st.expander("Development: register temporary MCP tool", expanded=False):
            test_name = st.text_input("Temporary tool name", key="phase2_test_tool_name")
            test_description = st.text_input("Temporary tool description", key="phase2_test_tool_description")
            test_category = st.selectbox(
                "Temporary tool category",
                ["retrieval", "summary", "comparison", "citation", "verification", "memory"],
                key="phase2_test_tool_category",
            )
            register_col, cleanup_col, rebuild_col = st.columns(3)
            if register_col.button("Register tool", use_container_width=True):
                if not test_name or not test_description:
                    st.error("Enter both a temporary tool name and description.")
                elif register_test_mcp_tool(test_name, test_description, test_category):
                    st.success("Temporary MCP tool registered and incrementally clustered.")
                    st.rerun()
            if rebuild_col.button("Rebuild hierarchy", use_container_width=True):
                rebuilt = rebuild_test_hierarchy()
                if rebuilt:
                    st.success("MCP hierarchy rebuilt using real silhouette-based clustering.")
                    st.rerun()
            if cleanup_col.button("Remove temporary tools", use_container_width=True):
                cleanup = cleanup_test_mcp_tools()
                if cleanup:
                    removed = cleanup.get("removed", [])
                    if removed:
                        st.success(f"Removed: {', '.join(removed)}")
                    else:
                        st.info("No temporary MCP tools are registered.")
                    st.rerun()

    newly_registered = snapshot.get("newly_registered_tools") or []
    with st.expander(f"Newly registered tools ({len(newly_registered)})", expanded=bool(newly_registered)):
        if newly_registered:
            for item in newly_registered:
                st.write(f"**{item.get('name')}** · {item.get('category', 'uncategorized')} · {item.get('registered_at', 'time unavailable')}")
        else:
            st.caption("No newly registered tools have been observed in this server session/index history.")

    domains = snapshot.get("domains") or []
    if not domains:
        st.info("The backend hierarchy currently contains no domain clusters.")
        return

    st.markdown("#### Domain → sub-domain → tool")
    silhouette_scores = snapshot.get("subdomain_silhouette_scores") or {}
    selected_subdomain_k = snapshot.get("selected_subdomain_k") or {}
    for domain in domains:
        with st.expander(
            f"{domain.get('label', 'Domain')} · {domain.get('tool_count', 0)} tools · "
            f"categories: {', '.join((domain.get('category_counts') or {}).keys()) or '—'}",
            expanded=False,
        ):
            centroid = domain.get("centroid") or {}
            st.caption(
                f"Domain centroid: {centroid.get('dimensions', '—')} dimensions · "
                f"L2 norm {centroid.get('l2_norm', 0):.4f}"
            )
            for subdomain in domain.get("subdomains", []):
                subdomain_id = str(domain.get("id"))
                score = silhouette_scores.get(subdomain_id)
                selected_k = selected_subdomain_k.get(subdomain_id, "—")
                with st.container(border=True):
                    st.markdown(
                        f"**{subdomain.get('label', 'Sub-domain')}** · "
                        f"{subdomain.get('tool_count', 0)} tools · K={selected_k} · "
                        f"silhouette={f'{score:.3f}' if isinstance(score, (float, int)) else '—'}"
                    )
                    sub_centroid = subdomain.get("centroid") or {}
                    st.caption(
                        f"Sub-domain centroid: {sub_centroid.get('dimensions', '—')} dimensions · "
                        f"L2 norm {sub_centroid.get('l2_norm', 0):.4f}"
                    )
                    centroid_values = sub_centroid.get("values", [])
                    if centroid_values:
                        st.caption(
                            f"Centroid vector (first {min(8, len(centroid_values))} values): "
                            f"{[round(value, 5) for value in centroid_values[:8]]}"
                        )
                    for tool in subdomain.get("tools", []):
                        badge = "🆕 " if tool.get("newly_registered") else ""
                        st.markdown(
                            f"- {badge}**{tool.get('name')}** · {tool.get('category')} · "
                            f"domain {tool.get('domain_id')} / sub-domain {tool.get('subdomain_id')}"
                        )
                        if tool.get("description"):
                            st.caption(tool["description"])


def show_settings():
    st.markdown("<h2 style='font-weight: 700; margin-bottom: 20px;'>System Settings</h2>", unsafe_allow_html=True)
    
    st.markdown("<h4 style='color: #a78bfa; margin-bottom: 12px;'>AI Engine Status</h4>", unsafe_allow_html=True)
    
    # Check Backend Connection
    try:
        res = requests.get(f"{API_URL}/", timeout=3)
        backend_alive = res.status_code == 200
    except Exception:
        backend_alive = False
        
    status_color = "#34d399" if backend_alive else "#f87171"
    status_text = "Connected" if backend_alive else "Disconnected (Check if backend server is running on port 8000)"
    
    st.markdown(f"""
    <div style="background-color: #1a1a2e; padding: 15px 20px; border-radius: 8px; border: 1px solid #33334d; margin-bottom: 20px;">
        <table style="width: 100%; border-collapse: collapse;">
            <tr style="border-bottom: 1px solid #232338; height: 35px;">
                <td style="font-weight: 600; width: 40%;">FastAPI Backend URL</td>
                <td style="color: #7c7c9c; font-family: monospace;">{API_URL}</td>
            </tr>
            <tr style="border-bottom: 1px solid #232338; height: 35px;">
                <td style="font-weight: 600;">Backend Status</td>
                <td style="font-weight: bold; color: {status_color};">{status_text}</td>
            </tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<h4 style='color: #a78bfa; margin: 28px 0 12px;'>Phase 2 – Routing &amp; Clustering Monitor</h4>", unsafe_allow_html=True)
    soft_routing_tab, hierarchy_tab = st.tabs([
        "Soft Routing Analytics (C1)",
        "Hierarchical Cluster Explorer (C2)",
    ])
    with soft_routing_tab:
        _show_soft_routing_analytics()
    with hierarchy_tab:
        _show_hierarchy_explorer()
    
    # Local LLM (Ollama) Health Check
    st.markdown("<h5 style='color: #60a5fa;'>Local Ollama Engine Connection</h5>", unsafe_allow_html=True)
    st.caption("Verifies if the Ollama service is reachable on your system.")
    
    ollama_check = st.button("Test Ollama Connection", use_container_width=True)
    if ollama_check:
        try:
            # Check default Ollama URL
            ollama_url = "http://localhost:11434"
            res = requests.get(ollama_url, timeout=3)
            if res.status_code == 200:
                st.success("Ollama is running successfully on http://localhost:11434!")
                # Get loaded models
                models_res = requests.get(f"{ollama_url}/api/tags", timeout=3)
                if models_res.status_code == 200:
                    models = [m["name"] for m in models_res.json().get("models", [])]
                    if models:
                        st.info(f"Available Local Models: {', '.join(models)}")
                    else:
                        st.warning("Ollama is running but no models were found. Run 'ollama pull llama3.2' in terminal.")
            else:
                st.error("Ollama is reachable but returned an unexpected status code.")
        except Exception as e:
            st.error(f"Cannot reach Ollama on http://localhost:11434. Make sure you started the Ollama app. Error: {e}")
            
    st.markdown("<hr style='border-color: #33334d; margin: 30px 0;'/>", unsafe_allow_html=True)
    
    # System Architecture Diagram / Educational panel
    st.markdown("<h4 style='color: #a78bfa;'>How the Agentic Architecture Works</h4>", unsafe_allow_html=True)
    
    st.markdown("""
    This application utilizes **LangGraph** to build a Stateful Multi-Agent system that routes your inquiries to dedicated specialist units.
    
    1. **Memory Node**: Receives your query, looks up MySQL history, and if you are asking a context-dependent question (e.g. *"explain it simply"* after asking *"what is the leave policy?"*), it automatically rewrites the query into a standalone sentence containing the reference.
    
    2. **Supervisor Agent**: Reads the (rewritten) query and decides the execution path.
       - **Retrieval Agent**: Queried if you ask a fact-finding question. Performs semantic vector query on ChromaDB to pull matching chunk details.
       - **Summary Agent**: Activated if you request a summary of page or document contents. Fetches chunks sequentially to build structured summaries.
       - **Comparison Agent**: Triggered when you ask to compare multiple documents. Pulls data from both, then compiles side-by-side tabular lists.
       
    3. **Citation Agent**: The final step in the pipeline. It reads the generated text and context details to compile precise citations mapping to the original PDF filename, page number, and vector match confidence score.
    """)
