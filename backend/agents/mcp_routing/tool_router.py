"""
MCP Tool Clustering & Routing.

Implements a two-level clustering approach:
1. Tool-level clustering (offline): Groups agent tools by capability similarity
   using K-Means on tool descriptions. This creates tool clusters like
   "retrieval tools", "summary tools", etc.

2. Query-level routing (online): Embeds incoming user queries and maps them
   to the nearest tool cluster (or specific tool) using cluster centroids.

Benefits over the original hardcoded router:
- Automatically adapts to new tools (just register them)
- More nuanced routing via semantic similarity
- Confidence scores for routing decisions
- Fallback mechanism when confidence is low
"""

import logging
import os
import pickle
import re
import uuid
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from sentence_transformers import SentenceTransformer

from backend.agents.mcp_routing.agent_tools import (
    AgentTool,
    AgentToolRegistry,
    agent_tool_registry,
)

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        logger.warning("Invalid %s value; using %s", name, default)
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        logger.warning("Invalid %s value; using %s", name, default)
        return default


def select_clusters_by_entropy(
    similarities: np.ndarray,
    cluster_ids: Optional[List[int]] = None,
    *,
    temperature: float = 0.15,
    low_entropy_threshold: float = 0.35,
    high_entropy_threshold: float = 0.70,
) -> Tuple[List[int], Dict[int, float], Optional[float]]:
    """Return entropy-adaptive cluster IDs, softmax probabilities, and entropy."""
    similarities = np.asarray(similarities, dtype=float).reshape(-1)
    if cluster_ids is None:
        cluster_ids = list(range(len(similarities)))
    if len(cluster_ids) != len(similarities):
        raise ValueError("cluster_ids and similarities must have the same length")
    if not len(similarities):
        return [], {}, None
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    if not 0 <= low_entropy_threshold <= high_entropy_threshold <= 1:
        raise ValueError("entropy thresholds must satisfy 0 <= low <= high <= 1")

    finite = np.isfinite(similarities)
    if not finite.any():
        probabilities = np.full(len(similarities), 1.0 / len(similarities))
    else:
        logits = np.where(finite, similarities / temperature, -np.inf)
        logits -= np.max(logits[finite])
        weights = np.exp(np.clip(logits, -745.0, 0.0))
        total = weights.sum()
        probabilities = weights / total if total and np.isfinite(total) else np.full(
            len(similarities), 1.0 / len(similarities)
        )

    count = len(probabilities)
    if count <= 1:
        entropy = None
    else:
        positive = probabilities > 0
        entropy = float(
            -np.sum(probabilities[positive] * np.log(probabilities[positive]))
            / np.log(count)
        )
        entropy = float(np.clip(entropy, 0.0, 1.0))

    if entropy is None:
        requested = 1
    else:
        requested = 1 if entropy <= low_entropy_threshold else (
            2 if entropy <= high_entropy_threshold else 3
        )
    order = np.argsort(-probabilities, kind="stable")[: min(requested, count)]
    probability_map = {
        int(cluster_ids[index]): float(probabilities[index])
        for index in np.argsort(-probabilities, kind="stable")
    }
    return [int(cluster_ids[index]) for index in order], probability_map, entropy


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class RoutingDecision:
    """Result of routing a query to a tool or tool cluster."""

    tool_name: str
    category: str
    confidence: float
    cluster_id: int
    cluster_label: str
    is_fallback: bool = False
    matched_keywords: List[str] = field(default_factory=list)
    selected_cluster_ids: List[int] = field(default_factory=list)
    cluster_probabilities: Dict[int, float] = field(default_factory=dict)
    normalized_entropy: Optional[float] = None
    candidate_tool_names: List[str] = field(default_factory=list)
    cosine_similarity_scores: Dict[int, float] = field(default_factory=dict)
    candidate_tool_scores: Dict[str, float] = field(default_factory=dict)
    routing_method: str = "unavailable"
    original_query: str = ""
    rewritten_query: Optional[str] = None
    entropy_thresholds: Dict[str, float] = field(default_factory=dict)
    fallback_reason: Optional[str] = None
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    multiple_clusters_selected: bool = False
    multiple_clusters_executed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "category": self.category,
            "confidence": self.confidence,
            "cluster_id": self.cluster_id,
            "cluster_label": self.cluster_label,
            "is_fallback": self.is_fallback,
            "matched_keywords": self.matched_keywords,
            "selected_cluster_ids": self.selected_cluster_ids,
            "cluster_probabilities": self.cluster_probabilities,
            "normalized_entropy": self.normalized_entropy,
            "candidate_tool_names": self.candidate_tool_names,
            "cosine_similarity_scores": self.cosine_similarity_scores,
            "candidate_tool_scores": self.candidate_tool_scores,
            "routing_method": self.routing_method,
            "original_query": self.original_query,
            "rewritten_query": self.rewritten_query,
            "entropy_thresholds": self.entropy_thresholds,
            "fallback_reason": self.fallback_reason,
            "request_id": self.request_id,
            "timestamp": self.timestamp,
            "multiple_clusters_selected": self.multiple_clusters_selected,
            "multiple_clusters_executed": self.multiple_clusters_executed,
        }


# ---------------------------------------------------------------------------
# MCP Tool Router with K-Means Clustering
# ---------------------------------------------------------------------------


class MCPToolRouter:
    """
    Routes user queries to the best MCP tool using K-Means clustering.

    Two-stage routing:
    Stage 1: Cluster tools by their descriptions → discover tool groups.
    Stage 2: Map user queries to the nearest tool cluster → select best tool.

    Can operate in two modes:
    - 'cluster': Route to the best tool cluster (category) and let the
      supervisor pick the specific agent.
    - 'tool': Route directly to the most similar specific tool.
    """

    def __init__(
        self,
        registry: AgentToolRegistry,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        n_tool_clusters: int = 5,
        routing_mode: str = "cluster",
        confidence_threshold: float = 0.35,
        random_state: int = 42,
        low_entropy_threshold: float = 0.35,
        high_entropy_threshold: float = 0.70,
        softmax_temperature: float = 0.15,
        n_subdomain_clusters: int = 3,
        drift_threshold: float = 0.25,
        drift_metric: str = "cosine",
        persist_path: Optional[str] = None,
        embedding_model: Optional[Any] = None,
    ):
        self.registry = registry
        self.embedding_model_name = embedding_model_name
        self.n_tool_clusters = n_tool_clusters
        self.routing_mode = routing_mode
        self.confidence_threshold = confidence_threshold
        self.random_state = random_state
        self.low_entropy_threshold = low_entropy_threshold
        self.high_entropy_threshold = high_entropy_threshold
        self.softmax_temperature = softmax_temperature
        self.n_subdomain_clusters = n_subdomain_clusters
        self.drift_threshold = drift_threshold
        self.drift_metric = drift_metric.lower()
        self.persist_path = (
            persist_path
            if persist_path is not None
            else os.path.join(
                os.path.dirname(__file__), "..", "..", "..", "chromadb",
                "mcp_tool_hierarchy.pkl",
            )
        )
        if not 0 <= low_entropy_threshold <= high_entropy_threshold <= 1:
            raise ValueError("entropy thresholds must satisfy 0 <= low <= high <= 1")
        if softmax_temperature <= 0:
            raise ValueError("softmax_temperature must be greater than zero")
        if drift_metric not in {"cosine", "euclidean"}:
            raise ValueError("drift_metric must be 'cosine' or 'euclidean'")

        # Embedding model
        logger.info(f"Loading embedding model '{embedding_model_name}' for tool routing...")
        self.embedding_model = embedding_model or SentenceTransformer(embedding_model_name)

        # Domain → sub-domain → tool hierarchy (root clusters remain backward compatible).
        self.tool_kmeans: Optional[KMeans] = None
        self.tool_cluster_map: Dict[int, List[str]] = {}  # cluster_id -> [tool_names]
        self.tool_domain_map: Dict[str, int] = {}
        self.tool_subdomain_map: Dict[str, int] = {}
        self.subdomain_cluster_map: Dict[int, Dict[int, List[str]]] = {}
        self.subdomain_centroids: Dict[int, Dict[int, np.ndarray]] = {}
        self.subdomain_counts: Dict[int, Dict[int, int]] = {}
        self.domain_silhouette_score: Optional[float] = None
        self.subdomain_silhouette_scores: Dict[int, Optional[float]] = {}
        self.selected_domain_k = 0
        self.selected_subdomain_k: Dict[int, int] = {}
        self.last_drift_score: Optional[float] = None
        self.incremental_update_count = 0
        self._temporary_tool_names: set[str] = set()
        self.last_recluster_at: Optional[str] = None
        self.last_recluster_reason = "not_run"
        self.recluster_count = 0
        self.last_incremental_update_at: Optional[str] = None
        self.newly_registered_tools: List[Dict[str, Any]] = []
        self._next_recluster_reason = "initial_fit"
        self._latest_routing_by_user: Dict[str, Dict[str, Any]] = {}
        self.tool_embeddings: Optional[np.ndarray] = None
        self.tool_names: List[str] = []
        self.tool_texts: List[str] = []
        self.is_trained = False
        self.last_cluster_probabilities: Dict[int, float] = {}
        self.last_normalized_entropy = 0.0
        self.registry.add_change_listener(self._on_registry_change)
        self._try_load_hierarchy()

        # Keyword-based fallback patterns
        self._keyword_patterns: Dict[str, List[str]] = {
            "retrieval": [
                "what", "tell", "find", "search", "lookup", "where", "when", "who",
                "how many", "how much", "is there", "are there", "does",
                "explain", "describe", "give me",
            ],
            "summary": [
                "summarize", "summary", "overview", "recap", "bullet point",
                "brief", "condense", "tl;dr", "executive summary",
            ],
            "comparison": [
                "compare", "comparison", "versus", " vs ", "difference",
                "similarity", "contrast", "both", "either",
            ],
            "citation": [
                "cite", "reference", "source", "attribution", "where did you get",
            ],
            "verification": [
                "verify", "check", "confirm", "validate", "accurate", "correct",
                "is this right", "double check",
            ],
        }

    # ------------------------------------------------------------------
    # Training / Clustering Tools
    # ------------------------------------------------------------------

    def fit_tool_clusters(self) -> "MCPToolRouter":
        """
        Build the three-level domain → sub-domain → tool hierarchy.
        Silhouette scoring selects K only when the sample count supports it.
        """
        tool_texts_dict = self.registry.get_tool_embeddings_text()
        self.tool_names = list(tool_texts_dict.keys())
        self.tool_texts = list(tool_texts_dict.values())
        if not self.tool_names:
            self._clear_hierarchy()
            return self

        # Embed tool descriptions with the existing sentence-transformer model.
        embeddings = self.embedding_model.encode(self.tool_texts, show_progress_bar=False)
        self.tool_embeddings = normalize(np.array(embeddings), axis=1, norm="l2")

        domain_k = self._select_silhouette_k(self.tool_embeddings, self.n_tool_clusters)
        self.selected_domain_k = domain_k
        self.domain_silhouette_score = self._last_silhouette_score
        self.tool_kmeans = self._fit_kmeans(self.tool_embeddings, domain_k)
        domain_labels = self.tool_kmeans.labels_.astype(int)
        self.tool_cluster_map = {}
        self.tool_domain_map = {}
        self.tool_subdomain_map = {}
        self.subdomain_cluster_map = {}
        self.subdomain_centroids = {}
        self.subdomain_counts = {}
        self.subdomain_silhouette_scores = {}
        self.selected_subdomain_k = {}

        for domain_id in sorted(set(domain_labels.tolist())):
            indices = np.flatnonzero(domain_labels == domain_id)
            names = [self.tool_names[index] for index in indices]
            self.tool_cluster_map[int(domain_id)] = names
            self.subdomain_cluster_map[int(domain_id)] = {}
            self.subdomain_centroids[int(domain_id)] = {}
            self.subdomain_counts[int(domain_id)] = {}
            for name in names:
                self.tool_domain_map[name] = int(domain_id)

            domain_embeddings = self.tool_embeddings[indices]
            sub_k = self._select_silhouette_k(
                domain_embeddings, min(self.n_subdomain_clusters, len(indices))
            )
            self.selected_subdomain_k[int(domain_id)] = sub_k
            self.subdomain_silhouette_scores[int(domain_id)] = self._last_silhouette_score
            sub_kmeans = self._fit_kmeans(domain_embeddings, sub_k)
            for sub_id in sorted(set(sub_kmeans.labels_.astype(int).tolist())):
                local_indices = np.flatnonzero(sub_kmeans.labels_ == sub_id)
                sub_names = [names[index] for index in local_indices]
                self.subdomain_cluster_map[int(domain_id)][int(sub_id)] = sub_names
                self.subdomain_centroids[int(domain_id)][int(sub_id)] = (
                    sub_kmeans.cluster_centers_[int(sub_id)].copy()
                )
                self.subdomain_counts[int(domain_id)][int(sub_id)] = len(sub_names)
                for name in sub_names:
                    self.tool_subdomain_map[name] = int(sub_id)

        self.is_trained = True
        self.recluster_count += 1
        self.last_recluster_at = datetime.now(timezone.utc).isoformat()
        self.last_recluster_reason = self._next_recluster_reason
        self._next_recluster_reason = "manual_or_startup"

        # Log domain-level cluster composition.
        for cid, tools in self.tool_cluster_map.items():
            logger.info("Tool Domain Cluster %s: %s", cid, ", ".join(tools))

        self._persist_hierarchy()
        return self

    def _fit_kmeans(self, embeddings: np.ndarray, n_clusters: int) -> KMeans:
        model = KMeans(
            n_clusters=max(1, n_clusters),
            random_state=self.random_state,
            n_init=10,
        )
        model.fit(embeddings)
        return model

    def _select_silhouette_k(self, embeddings: np.ndarray, max_k: int) -> int:
        """Select K by silhouette score, falling back safely for small samples."""
        self._last_silhouette_score: Optional[float] = None
        sample_count = len(embeddings)
        if sample_count < 3 or max_k < 2:
            return 1
        distinct_count = len(np.unique(np.asarray(embeddings), axis=0))
        if distinct_count < 2:
            return 1
        best_k, best_score = 1, -1.0
        upper_k = min(max_k, sample_count - 1, distinct_count)
        for k in range(2, upper_k + 1):
            try:
                model = self._fit_kmeans(embeddings, k)
                labels = model.labels_
                if len(set(labels.tolist())) < 2 or len(set(labels.tolist())) >= sample_count:
                    continue
                score = float(silhouette_score(embeddings, labels))
                if np.isfinite(score) and score > best_score:
                    best_k, best_score = k, score
                    self._last_silhouette_score = score
            except Exception as exc:
                logger.debug("Silhouette evaluation failed for k=%d: %s", k, exc)
        return best_k

    def _clear_hierarchy(self) -> None:
        self.tool_kmeans = None
        self.tool_cluster_map = {}
        self.tool_domain_map = {}
        self.tool_subdomain_map = {}
        self.subdomain_cluster_map = {}
        self.subdomain_centroids = {}
        self.subdomain_counts = {}
        self.tool_embeddings = np.empty((0, 0), dtype=float)
        self.is_trained = False

    def _on_registry_change(
        self, tool: AgentTool, previous: Optional[AgentTool]
    ) -> None:
        """Incrementally index new tools; rebuild only for removal/replacement or drift."""
        if not self.is_trained:
            return
        if previous is None:
            self.newly_registered_tools.append({
                "name": tool.name,
                "category": tool.category,
                "registered_at": datetime.now(timezone.utc).isoformat(),
            })
        if previous is not None or tool.name in self.tool_names:
            if tool.name in self._temporary_tool_names:
                return
            self._next_recluster_reason = "tool_replaced_or_removed"
            self.fit_tool_clusters()
            return
        self._add_tool_incrementally(tool)

    def _centroid_drift(self, before: np.ndarray, after: np.ndarray) -> float:
        if self.drift_metric == "euclidean":
            return float(np.linalg.norm(after - before))
        denominator = float(np.linalg.norm(before) * np.linalg.norm(after))
        if denominator <= 1e-12:
            return 0.0 if np.allclose(before, after) else 1.0
        return float(np.clip(1.0 - np.dot(before, after) / denominator, 0.0, 2.0))

    def _add_tool_incrementally(self, tool: AgentTool) -> None:
        """Assign a new tool to its nearest hierarchy leaf and update means online."""
        text = self.registry.get_tool_embeddings_text().get(tool.name)
        if not text:
            return
        embedding = normalize(
            np.asarray(self.embedding_model.encode([text], show_progress_bar=False)),
            axis=1,
            norm="l2",
        )[0]
        if self.tool_kmeans is None or not self.subdomain_centroids:
            self.fit_tool_clusters()
            return

        domain_ids = sorted(self.tool_cluster_map)
        if not domain_ids:
            self.fit_tool_clusters()
            return
        domain_centers = self.tool_kmeans.cluster_centers_
        domain_position = int(np.argmin(np.linalg.norm(domain_centers - embedding, axis=1)))
        domain_id = int(domain_position)
        if domain_id not in self.subdomain_centroids or not self.subdomain_centroids[domain_id]:
            self.fit_tool_clusters()
            return

        leaf_ids = sorted(self.subdomain_centroids[domain_id])
        leaf_centers = self.subdomain_centroids[domain_id]
        subdomain_id = min(
            leaf_ids,
            key=lambda leaf_id: float(np.linalg.norm(leaf_centers[leaf_id] - embedding)),
        )

        domain_tools = self.tool_cluster_map.setdefault(domain_id, [])
        subdomain_tools = self.subdomain_cluster_map[domain_id].setdefault(subdomain_id, [])
        domain_count = len(domain_tools)
        subdomain_count = self.subdomain_counts[domain_id].get(subdomain_id, 0)
        old_domain = domain_centers[domain_position].copy()
        old_subdomain = leaf_centers[subdomain_id].copy()

        new_domain = (old_domain * domain_count + embedding) / (domain_count + 1)
        new_subdomain = (old_subdomain * subdomain_count + embedding) / (subdomain_count + 1)
        drift = max(self._centroid_drift(old_domain, new_domain),
                    self._centroid_drift(old_subdomain, new_subdomain))
        self.last_drift_score = drift

        self.tool_names.append(tool.name)
        self.tool_texts.append(text)
        if self.tool_embeddings is None or not self.tool_embeddings.size:
            self.tool_embeddings = embedding.reshape(1, -1)
        else:
            self.tool_embeddings = np.vstack([self.tool_embeddings, embedding])
        domain_tools.append(tool.name)
        subdomain_tools.append(tool.name)
        self.tool_domain_map[tool.name] = domain_id
        self.tool_subdomain_map[tool.name] = subdomain_id
        self.subdomain_counts[domain_id][subdomain_id] = subdomain_count + 1
        self.subdomain_centroids[domain_id][subdomain_id] = new_subdomain
        self.tool_kmeans.cluster_centers_[domain_position] = new_domain
        self.tool_kmeans.labels_ = np.append(self.tool_kmeans.labels_, domain_id)
        self.last_incremental_update_at = datetime.now(timezone.utc).isoformat()
        self.incremental_update_count += 1

        if drift > self.drift_threshold:
            self._next_recluster_reason = "drift_threshold_exceeded"
            logger.info(
                "Tool hierarchy drift %.4f exceeded threshold %.4f; reclustering.",
                drift, self.drift_threshold,
            )
            self.fit_tool_clusters()
        else:
            logger.info(
                "Incrementally assigned MCP tool %s to domain=%d subdomain=%d (drift=%.4f).",
                tool.name, domain_id, subdomain_id, drift,
            )
            self._persist_hierarchy()

    def _persist_hierarchy(self) -> None:
        """Persist cluster maps and centroids alongside existing ChromaDB data."""
        if not self.persist_path:
            return
        try:
            path = Path(self.persist_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as handle:
                pickle.dump(
                    {
                        "version": 1,
                        "embedding_model_name": self.embedding_model_name,
                        "tool_names": self.tool_names,
                        "tool_texts": self.tool_texts,
                        "tool_embeddings": self.tool_embeddings,
                        "tool_cluster_map": self.tool_cluster_map,
                        "tool_domain_map": self.tool_domain_map,
                        "tool_subdomain_map": self.tool_subdomain_map,
                        "subdomain_cluster_map": self.subdomain_cluster_map,
                        "subdomain_centroids": self.subdomain_centroids,
                        "subdomain_counts": self.subdomain_counts,
                        "domain_silhouette_score": self.domain_silhouette_score,
                        "subdomain_silhouette_scores": self.subdomain_silhouette_scores,
                        "selected_domain_k": self.selected_domain_k,
                        "selected_subdomain_k": self.selected_subdomain_k,
                        "last_drift_score": self.last_drift_score,
                        "last_recluster_at": self.last_recluster_at,
                        "last_recluster_reason": self.last_recluster_reason,
                        "recluster_count": self.recluster_count,
                        "incremental_update_count": self.incremental_update_count,
                        "last_incremental_update_at": self.last_incremental_update_at,
                        "newly_registered_tools": self.newly_registered_tools,
                        "domain_centroids": (
                            self.tool_kmeans.cluster_centers_
                            if self.tool_kmeans is not None else None
                        ),
                    },
                    handle,
                )
        except Exception:
            logger.exception("Could not persist MCP tool hierarchy")

    def _try_load_hierarchy(self) -> bool:
        """Load persisted hierarchy only when it matches the current registry."""
        if not self.persist_path:
            return False
        try:
            path = Path(self.persist_path)
            if not path.exists():
                return False
            with path.open("rb") as handle:
                data = pickle.load(handle)
            current_texts = self.registry.get_tool_embeddings_text()
            current_names = list(current_texts)
            if data.get("embedding_model_name") != self.embedding_model_name:
                return False
            if set(data.get("tool_names", [])) != set(current_names):
                return False
            persisted_texts = dict(zip(data.get("tool_names", []), data.get("tool_texts", [])))
            if persisted_texts != current_texts:
                return False
            centers = data.get("domain_centroids")
            embeddings = np.asarray(data.get("tool_embeddings"))
            if centers is None or embeddings.ndim != 2 or not len(embeddings):
                return False
            self.tool_names = data["tool_names"]
            self.tool_texts = [current_texts[name] for name in self.tool_names]
            self.tool_embeddings = embeddings
            self.tool_cluster_map = data["tool_cluster_map"]
            self.tool_domain_map = data["tool_domain_map"]
            self.tool_subdomain_map = data["tool_subdomain_map"]
            self.subdomain_cluster_map = data["subdomain_cluster_map"]
            self.subdomain_centroids = data["subdomain_centroids"]
            self.subdomain_counts = data["subdomain_counts"]
            self.domain_silhouette_score = data.get("domain_silhouette_score")
            self.subdomain_silhouette_scores = data.get("subdomain_silhouette_scores", {})
            self.selected_domain_k = data.get("selected_domain_k", len(self.tool_cluster_map))
            self.selected_subdomain_k = data.get("selected_subdomain_k", {})
            self.last_drift_score = data.get("last_drift_score")
            self.last_recluster_at = data.get("last_recluster_at")
            self.last_recluster_reason = data.get("last_recluster_reason", "loaded_persisted")
            self.recluster_count = data.get("recluster_count", 0)
            self.last_incremental_update_at = data.get("last_incremental_update_at")
            self.incremental_update_count = data.get("incremental_update_count", 0)
            self.newly_registered_tools = data.get("newly_registered_tools", [])
            self.tool_kmeans = KMeans(n_clusters=len(centers), random_state=self.random_state)
            self.tool_kmeans.cluster_centers_ = np.asarray(centers)
            self.tool_kmeans.labels_ = np.asarray([
                self.tool_domain_map[name] for name in self.tool_names
            ], dtype=int)
            self.tool_kmeans.n_features_in_ = embeddings.shape[1]
            self.is_trained = True
            logger.info("Loaded persisted MCP tool hierarchy from %s", path)
            return True
        except Exception as exc:
            logger.warning("Could not load persisted MCP hierarchy: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Keyword-Based Fallback Classification
    # ------------------------------------------------------------------

    def _classify_by_keywords(self, query: str) -> Tuple[str, float, List[str]]:
        """
        Fallback: classify query by keyword matching.

        Returns:
            Tuple of (category_name, confidence, matched_keywords)
        """
        query_lower = query.lower()
        best_category = "retrieval"
        best_score = 0
        best_matches: List[str] = []

        for category, patterns in self._keyword_patterns.items():
            score = 0
            matches: List[str] = []
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    score += 1
                    matches.append(pattern)
            if score > best_score:
                best_score = score
                best_category = category
                best_matches = matches

        # Normalize confidence
        confidence = min(1.0, best_score / 3.0)
        return best_category, confidence, best_matches

    # ------------------------------------------------------------------
    # Online Routing
    # ------------------------------------------------------------------

    def route_query(
        self,
        query: str,
        mode: Optional[str] = None,
    ) -> RoutingDecision:
        """
        Route a user query to the best tool or tool category.

        Uses a cascading approach:
        1. Try K-Means clustering (if trained) → high-confidence route
        2. Fall back to keyword matching → medium-confidence route
        3. Ultimate fallback → default retrieval tool

        Args:
            query: The user's question/query.
            mode: Override routing mode ('cluster' or 'tool').

        Returns:
            RoutingDecision with the best tool/category match.
        """
        mode = mode or self.routing_mode

        adaptive_details: Dict[str, Any] = {
            "routing_method": "entropy_adaptive_soft_routing",
            "selected_cluster_ids": [],
            "cluster_probabilities": {},
            "normalized_entropy": None,
            "cosine_similarity_scores": {},
            "candidate_tool_names": [],
            "candidate_tool_scores": {},
            "entropy_thresholds": {
                "low": self.low_entropy_threshold,
                "high": self.high_entropy_threshold,
            },
            "multiple_clusters_selected": False,
            "multiple_clusters_executed": False,
        }
        if not self.is_trained or self.tool_kmeans is None:
            adaptive_details.update({
                "routing_method": "fallback",
                "fallback_reason": "mcp_hierarchy_untrained_or_empty",
            })

        # --- Attempt 1: entropy-adaptive centroid routing ---
        if self.is_trained and self.tool_kmeans is not None and self.tool_embeddings is not None:
            try:
                query_emb = np.asarray(
                    self.embedding_model.encode([query], show_progress_bar=False),
                    dtype=float,
                )
                if query_emb.ndim != 2 or len(query_emb) != 1:
                    raise ValueError("embedding model returned an invalid query embedding shape")
                if not np.isfinite(query_emb).all():
                    raise ValueError("embedding model returned invalid query embedding values")
                query_emb = normalize(query_emb, axis=1, norm="l2")

                centroids = np.asarray(self.tool_kmeans.cluster_centers_, dtype=float)
                if centroids.ndim != 2 or centroids.shape[1] != query_emb.shape[1]:
                    raise ValueError("domain centroid dimensions do not match query embedding")
                if not np.isfinite(centroids).all() or not np.isfinite(query_emb).all():
                    raise ValueError("domain centroid or query embedding contains invalid values")
                centroids = normalize(centroids, axis=1, norm="l2")

                similarities = np.dot(centroids, query_emb[0])
                cluster_ids = list(range(len(similarities)))
                selected_clusters, probabilities, entropy = select_clusters_by_entropy(
                    similarities,
                    cluster_ids,
                    temperature=self.softmax_temperature,
                    low_entropy_threshold=self.low_entropy_threshold,
                    high_entropy_threshold=self.high_entropy_threshold,
                )
                adaptive_details.update({
                    "selected_cluster_ids": selected_clusters,
                    "cluster_probabilities": probabilities,
                    "normalized_entropy": entropy,
                    "cosine_similarity_scores": {
                        int(cluster_id): float(similarities[cluster_id])
                        for cluster_id in cluster_ids
                    },
                    "multiple_clusters_selected": len(selected_clusters) > 1,
                })
                self.last_cluster_probabilities = probabilities
                self.last_normalized_entropy = entropy if entropy is not None else 0.0

                candidate_names: List[str] = []
                for cluster_id in selected_clusters:
                    for name in self.tool_cluster_map.get(cluster_id, []):
                        if name in self.registry.list_tool_names() and name not in candidate_names:
                            candidate_names.append(name)

                candidate_indices = [
                    index for index, name in enumerate(self.tool_names)
                    if name in candidate_names and index < len(self.tool_embeddings)
                ]
                if candidate_indices:
                    def tool_rank(index: int) -> Tuple[float, int]:
                        tool = self.registry.get(self.tool_names[index])
                        similarity = float(np.dot(self.tool_embeddings[index], query_emb[0]))
                        return (-similarity, -(tool.priority if tool is not None else 0))

                    ranked_indices = sorted(candidate_indices, key=tool_rank)
                    ranked_names = [self.tool_names[index] for index in ranked_indices]
                    query_lower = query.lower()
                    preferred_category = None
                    if any(term in query_lower for term in [
                        "how many", "how much", "annual leave", "leave days",
                        "entitled", "days are", "policy days", "vacation",
                        "retrieve relevant", "find", "search", "lookup",
                        "policy information", "relevant policy",
                    ]):
                        preferred_category = "retrieval"
                    elif any(term in query_lower for term in ["compare", "comparison", "difference", "versus"]):
                        preferred_category = "comparison"
                    elif any(term in query_lower for term in ["summarize", "summary", "overview", "bullet points"]):
                        preferred_category = "summary"

                    if preferred_category:
                        preferred_indices = [
                            index for index in ranked_indices
                            if (self.registry.get(self.tool_names[index]) is not None
                                and self.registry.get(self.tool_names[index]).category == preferred_category)
                        ]
                        if preferred_indices:
                            ranked_indices = preferred_indices + [
                                index for index in ranked_indices if index not in preferred_indices
                            ]
                            ranked_names = [self.tool_names[index] for index in ranked_indices]
                    candidate_scores = {
                        self.tool_names[index]: float(np.dot(self.tool_embeddings[index], query_emb[0]))
                        for index in ranked_indices
                    }
                    adaptive_details.update({
                        "candidate_tool_names": ranked_names,
                        "candidate_tool_scores": candidate_scores,
                    })

                    best_index = ranked_indices[0]
                    best_tool_name = self.tool_names[best_index]
                    best_tool = self.registry.get(best_tool_name)
                    nearest_cluster = selected_clusters[0]
                    top_probability = float(probabilities.get(nearest_cluster, 0.0))

                    if best_tool:
                        return RoutingDecision(
                            tool_name=best_tool_name,
                            category=best_tool.category,
                            confidence=top_probability,
                            cluster_id=nearest_cluster,
                            cluster_label=f"tool_cluster_{nearest_cluster}",
                            matched_keywords=[],
                            selected_cluster_ids=selected_clusters,
                            cluster_probabilities=probabilities,
                            normalized_entropy=entropy,
                            candidate_tool_names=ranked_names,
                            cosine_similarity_scores=adaptive_details["cosine_similarity_scores"],
                            candidate_tool_scores=candidate_scores,
                            routing_method="entropy_adaptive_soft_routing",
                            original_query=query,
                            rewritten_query=query,
                            entropy_thresholds=adaptive_details["entropy_thresholds"],
                            fallback_reason=None,
                            multiple_clusters_selected=len(selected_clusters) > 1,
                            multiple_clusters_executed=False,
                        )

                adaptive_details["fallback_reason"] = "no_valid_candidate_tools_in_selected_clusters"
            except Exception as exc:
                logger.warning("MCP adaptive routing failed: %s", exc)
                adaptive_details.update({
                    "routing_method": "fallback",
                    "fallback_reason": f"embedding_or_routing_error: {exc}",
                })

        # --- Attempt 2: Keyword fallback ---
        category, kw_confidence, keywords = self._classify_by_keywords(query)

        # Map category to a representative tool
        category_tool_map = self._get_category_tool_map()
        if category in category_tool_map:
            tool_name = category_tool_map[category]
            adaptive_details["fallback_reason"] = (
                adaptive_details.get("fallback_reason")
                or "keyword_fallback_after_adaptive_routing"
            )
            return RoutingDecision(
                tool_name=tool_name,
                category=category,
                confidence=kw_confidence,
                cluster_id=-1,
                cluster_label="keyword_fallback",
                is_fallback=True,
                matched_keywords=keywords,
                selected_cluster_ids=adaptive_details["selected_cluster_ids"],
                cluster_probabilities=adaptive_details["cluster_probabilities"],
                normalized_entropy=adaptive_details["normalized_entropy"],
                candidate_tool_names=adaptive_details["candidate_tool_names"],
                cosine_similarity_scores=adaptive_details["cosine_similarity_scores"],
                candidate_tool_scores=adaptive_details["candidate_tool_scores"],
                routing_method=adaptive_details["routing_method"],
                original_query=query,
                rewritten_query=query,
                entropy_thresholds=adaptive_details["entropy_thresholds"],
                fallback_reason=adaptive_details["fallback_reason"],
                multiple_clusters_selected=adaptive_details["multiple_clusters_selected"],
                multiple_clusters_executed=False,
            )

        # --- Attempt 3: Ultimate fallback ---
        return RoutingDecision(
            tool_name="retrieve_semantic",
            category="retrieval",
            confidence=0.2,
            cluster_id=-1,
            cluster_label="ultimate_fallback",
            is_fallback=True,
            matched_keywords=[],
            selected_cluster_ids=adaptive_details["selected_cluster_ids"],
            cluster_probabilities=adaptive_details["cluster_probabilities"],
            normalized_entropy=adaptive_details["normalized_entropy"],
            candidate_tool_names=adaptive_details["candidate_tool_names"],
            cosine_similarity_scores=adaptive_details["cosine_similarity_scores"],
            candidate_tool_scores=adaptive_details["candidate_tool_scores"],
            routing_method=adaptive_details["routing_method"],
            original_query=query,
            rewritten_query=query,
            entropy_thresholds=adaptive_details["entropy_thresholds"],
            fallback_reason=adaptive_details.get("fallback_reason") or "ultimate_retrieval_fallback",
            multiple_clusters_selected=adaptive_details["multiple_clusters_selected"],
            multiple_clusters_executed=False,
        )

    def batch_route(
        self, queries: List[str]
    ) -> List[RoutingDecision]:
        """Route multiple queries at once."""
        return [self.route_query(q) for q in queries]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_category_tool_map(self) -> Dict[str, str]:
        """Map each category to its highest-priority tool name."""
        tools = self.registry.list_tools()
        category_map: Dict[str, str] = {}
        for tool in tools:
            if tool.category not in category_map:
                category_map[tool.category] = tool.name
            else:
                # Keep higher priority
                existing = self.registry.get(category_map[tool.category])
                if existing and tool.priority > existing.priority:
                    category_map[tool.category] = tool.name
        return category_map

    def get_tool_cluster_stats(self) -> Dict[str, Any]:
        """Get statistics about tool clusters."""
        stats: Dict[str, Any] = {
            "is_trained": self.is_trained,
            "n_clusters": len(self.tool_cluster_map),
            "n_tools": len(self.tool_names),
            "routing_mode": self.routing_mode,
            "confidence_threshold": self.confidence_threshold,
        }
        if self.is_trained:
            stats["clusters"] = {
                str(cid): tools for cid, tools in self.tool_cluster_map.items()
            }
        return stats

    def record_latest_routing(
        self, user_id: Any, query: str, details: Dict[str, Any]
    ) -> None:
        """Keep the most recent routing data per authenticated user in memory."""
        self._latest_routing_by_user[str(user_id)] = {
            **details,
            "available": True,
            "routing_query": details.get("query"),
            "query": query,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }

    def get_latest_routing(self, user_id: Any) -> Dict[str, Any]:
        return self._latest_routing_by_user.get(
            str(user_id), {"available": False, "message": "No routing has been recorded in this server session yet."}
        )

    def get_monitoring_snapshot(self) -> Dict[str, Any]:
        """Return JSON-ready hierarchy and cluster metadata without recalculating it."""
        if not self.is_trained or self.tool_kmeans is None:
            return {
                "available": False,
                "status": "untrained",
                "message": "The MCP tool hierarchy is not available yet.",
                "registered_tool_count": self.registry.count(),
                "domains": [],
            }

        domains = []
        centers = np.asarray(self.tool_kmeans.cluster_centers_)
        for domain_id in sorted(self.tool_cluster_map):
            domain_tools = self.tool_cluster_map[domain_id]
            domain_vector = centers[domain_id]
            subdomains = []
            for subdomain_id in sorted(self.subdomain_cluster_map.get(domain_id, {})):
                sub_vector = self.subdomain_centroids[domain_id][subdomain_id]
                names = self.subdomain_cluster_map[domain_id][subdomain_id]
                subdomains.append({
                    "id": subdomain_id,
                    "label": f"Sub-domain {subdomain_id}",
                    "tool_count": len(names),
                    "tools": [self._tool_monitoring_info(name) for name in names],
                    "centroid": {
                        "dimensions": int(len(sub_vector)),
                        "l2_norm": float(np.linalg.norm(sub_vector)),
                        "values": np.asarray(sub_vector, dtype=float).tolist(),
                    },
                })
            domains.append({
                "id": domain_id,
                "label": f"Domain {domain_id}",
                "tool_count": len(domain_tools),
                "category_counts": self._category_counts(domain_tools),
                "centroid": {
                    "dimensions": int(len(domain_vector)),
                    "l2_norm": float(np.linalg.norm(domain_vector)),
                    "values": np.asarray(domain_vector, dtype=float).tolist(),
                },
                "subdomains": subdomains,
            })

        return {
            "available": True,
            "status": "trained",
            "registered_tool_count": self.registry.count(),
            "indexed_tool_count": len(self.tool_names),
            "embedding_model": self.embedding_model_name,
            "selected_domain_k": self.selected_domain_k,
            "domain_silhouette_score": self.domain_silhouette_score,
            "selected_subdomain_k": {str(k): v for k, v in self.selected_subdomain_k.items()},
            "subdomain_silhouette_scores": {
                str(k): v for k, v in self.subdomain_silhouette_scores.items()
            },
            "drift": {
                "metric": self.drift_metric,
                "threshold": self.drift_threshold,
                "last_score": self.last_drift_score,
                "incremental_update_count": self.incremental_update_count,
                "last_incremental_update_at": self.last_incremental_update_at,
            },
            "incremental_update_count": self.incremental_update_count,
            "dev_tools_enabled": (
                __import__("backend.config", fromlist=["settings"]).settings.MCP_MONITORING_DEV_TOOLS
            ),
            "reclustering": {
                "status": "completed" if self.last_recluster_at else "not_run",
                "count": self.recluster_count,
                "last_at": self.last_recluster_at,
                "last_reason": self.last_recluster_reason,
            },
            "newly_registered_tools": self.newly_registered_tools,
            "domains": domains,
        }

    def _tool_monitoring_info(self, name: str) -> Dict[str, Any]:
        tool = self.registry.get(name)
        if tool is None:
            return {"name": name, "category": "unknown", "description": ""}
        return {
            "name": tool.name,
            "category": tool.category,
            "description": tool.description,
            "domain_tags": list(tool.domain_tags),
            "priority": tool.priority,
            "domain_id": self.tool_domain_map.get(name),
            "subdomain_id": self.tool_subdomain_map.get(name),
            "newly_registered": any(
                item.get("name") == name for item in self.newly_registered_tools
            ),
        }

    def register_temporary_tool(self, tool: AgentTool) -> Dict[str, Any]:
        if tool.name in self.registry.list_tool_names():
            raise ValueError(f"MCP tool '{tool.name}' is already registered")
        self.registry.register(tool)
        self._temporary_tool_names.add(tool.name)
        return self._tool_monitoring_info(tool.name)

    def rebuild_hierarchy(self) -> Dict[str, Any]:
        self._next_recluster_reason = "development_manual_rebuild"
        self.fit_tool_clusters()
        return self.get_monitoring_snapshot()

    def cleanup_temporary_tools(self) -> Dict[str, Any]:
        removed = []
        for name in sorted(tuple(self._temporary_tool_names)):
            if self.registry.unregister(name):
                removed.append(name)
            self._temporary_tool_names.discard(name)
        if not removed:
            return {"removed": [], "hierarchy_available": self.is_trained}
        removed_set = set(removed)
        self.newly_registered_tools = [
            item for item in self.newly_registered_tools
            if item.get("name") not in removed_set
        ]
        self._next_recluster_reason = "temporary_tools_cleanup"
        self.fit_tool_clusters()
        return {"removed": removed, "hierarchy_available": self.is_trained}

    def _category_counts(self, tool_names: List[str]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for name in tool_names:
            tool = self.registry.get(name)
            if tool is not None:
                counts[tool.category] = counts.get(tool.category, 0) + 1
        return counts


# ---------------------------------------------------------------------------
# Convenience function for LangGraph integration
# ---------------------------------------------------------------------------

def route_via_mcp_clustering(
    query: str,
    router: Optional[MCPToolRouter] = None,
) -> str:
    """
    Route a query using MCP tool clustering and return the target agent name.

    This is the primary integration point with the LangGraph supervisor.

    Args:
        query: User query text.
        router: MCPToolRouter instance (uses global singleton if None).

    Returns:
        Agent node name: 'retrieval_agent', 'summary_agent', 'comparison_agent',
        'citation_agent', 'memory_agent', or 'verification_node'.
    """
    router = router or mcp_tool_router
    decision = router.route_query(query)

    # Map MCP tool categories to LangGraph agent nodes
    category_to_agent = {
        "retrieval": "retrieval_agent",
        "summary": "summary_agent",
        "comparison": "comparison_agent",
        "citation": "citation_agent",
        "memory": "memory_node",
        "verification": "verification_node",
    }

    agent = category_to_agent.get(decision.category, "retrieval_agent")
    logger.info(
        f"MCP Clustering Router: query='{query[:50]}...' → "
        f"category={decision.category}, tool={decision.tool_name}, "
        f"confidence={decision.confidence:.3f}, fallback={decision.is_fallback}"
    )
    return agent


# ---------------------------------------------------------------------------
# Singleton instance
# ---------------------------------------------------------------------------

mcp_tool_router = MCPToolRouter(
    registry=agent_tool_registry,
    embedding_model_name="all-MiniLM-L6-v2",
    n_tool_clusters=_env_int("MCP_ROUTER_DOMAIN_CLUSTERS", 5),
    routing_mode="cluster",
    confidence_threshold=0.35,
    low_entropy_threshold=_env_float("MCP_ROUTER_LOW_ENTROPY_THRESHOLD", 0.35),
    high_entropy_threshold=_env_float("MCP_ROUTER_HIGH_ENTROPY_THRESHOLD", 0.70),
    softmax_temperature=_env_float("MCP_ROUTER_SOFTMAX_TEMPERATURE", 0.15),
    n_subdomain_clusters=_env_int("MCP_ROUTER_SUBDOMAIN_CLUSTERS", 3),
    drift_threshold=_env_float("MCP_ROUTER_DRIFT_THRESHOLD", 0.25),
    drift_metric=os.getenv("MCP_ROUTER_DRIFT_METRIC", "cosine"),
    persist_path=os.getenv("MCP_ROUTER_HIERARCHY_PATH") or None,
)

# Fit only if no matching persisted hierarchy was loaded.
if not mcp_tool_router.is_trained:
    try:
        mcp_tool_router.fit_tool_clusters()
        logger.info("MCP Tool Router initialized and tool clusters fitted.")
    except Exception as e:
        logger.warning(f"Could not fit tool router: {e}. Will retry at runtime.")

