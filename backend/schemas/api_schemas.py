from pydantic import BaseModel, EmailStr, Field
from typing import List, Optional
from datetime import datetime

# Auth Schemas
class UserRegister(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    email: EmailStr
    password: str = Field(..., min_length=6)

class UserLogin(BaseModel):
    email: EmailStr
    password: str

class Token(BaseModel):
    access_token: str
    token_type: str
    name: str
    email: str

# Document Schemas
class DocumentResponse(BaseModel):
    id: int
    filename: str
    filepath: str
    upload_time: datetime
    suggested_questions: Optional[str] = None

    class Config:
        from_attributes = True

class DocumentRename(BaseModel):
    filename: str

# Chat Schemas
class ChatSessionResponse(BaseModel):
    id: int
    session_name: str
    created_at: datetime

    class Config:
        from_attributes = True

class ChatMessageResponse(BaseModel):
    id: int
    session_id: int
    question: str
    answer: str
    created_at: datetime

    class Config:
        from_attributes = True

class ChatRequest(BaseModel):
    session_id: Optional[int] = None
    question: str
    # If provided, only search in these documents
    selected_document_ids: Optional[List[int]] = None

class CitationSchema(BaseModel):
    filename: str
    page: int
    score: float

class TemporaryMCPToolRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=150)
    description: str = Field(..., min_length=1, max_length=1000)
    category: str = Field(default="retrieval", min_length=1, max_length=100)
    priority: int = Field(default=1, ge=0, le=1000)


class RoutingClusterInfo(BaseModel):
    id: int
    label: str
    probability: Optional[float] = None


class MCPRoutingMonitor(BaseModel):
    available: bool = True
    status: Optional[str] = None
    routing_method: Optional[str] = None
    original_query: Optional[str] = None
    rewritten_query: Optional[str] = None
    query: Optional[str] = None
    routing_query: Optional[str] = None
    normalized_entropy: Optional[float] = None
    selected_cluster_ids: List[int] = Field(default_factory=list)
    selected_clusters: List[RoutingClusterInfo] = Field(default_factory=list)
    cluster_probabilities: dict = Field(default_factory=dict)
    cosine_similarity_scores: dict = Field(default_factory=dict)
    candidate_tool_names: List[str] = Field(default_factory=list)
    candidate_tool_scores: dict = Field(default_factory=dict)
    entropy_thresholds: dict = Field(default_factory=dict)
    tool_name: Optional[str] = None
    category: Optional[str] = None
    confidence: Optional[float] = None
    is_fallback: Optional[bool] = None
    fallback_reason: Optional[str] = None
    executed_agent: Optional[str] = None
    execution_status: Optional[str] = None
    multi_cluster_execution_supported: bool = False
    multiple_clusters_selected: bool = False
    multiple_clusters_executed: bool = False
    request_id: Optional[str] = None
    timestamp: Optional[str] = None


class ChatResponse(BaseModel):
    id: int  # Message ID
    session_id: int
    session_name: str
    question: str
    answer: str
    citations: List[CitationSchema]
    created_at: datetime
    routing_monitor: Optional[MCPRoutingMonitor] = None

class MCPToolMonitor(BaseModel):
    name: str
    category: str
    description: Optional[str] = ""
    domain_tags: List[str] = Field(default_factory=list)
    priority: Optional[int] = None
    domain_id: Optional[int] = None
    subdomain_id: Optional[int] = None
    newly_registered: bool = False


class MCPCentroidMonitor(BaseModel):
    dimensions: int
    l2_norm: float
    values: List[float]


class MCPSubdomainMonitor(BaseModel):
    id: int
    label: str
    tool_count: int
    tools: List[MCPToolMonitor] = Field(default_factory=list)
    centroid: MCPCentroidMonitor


class MCPDomainMonitor(BaseModel):
    id: int
    label: str
    tool_count: int
    category_counts: dict = Field(default_factory=dict)
    centroid: MCPCentroidMonitor
    subdomains: List[MCPSubdomainMonitor] = Field(default_factory=list)


class MCPReclusteringMonitor(BaseModel):
    status: str
    count: int
    last_at: Optional[str] = None
    last_reason: str


class MCPDriftMonitor(BaseModel):
    metric: str
    threshold: float
    last_score: Optional[float] = None
    incremental_update_count: int = 0
    last_incremental_update_at: Optional[str] = None


class NewMCPToolMonitor(BaseModel):
    name: str
    category: str
    registered_at: Optional[str] = None


class MCPHierarchyMonitor(BaseModel):
    available: bool
    status: str
    message: Optional[str] = None
    registered_tool_count: int = 0
    indexed_tool_count: int = 0
    embedding_model: Optional[str] = None
    selected_domain_k: int = 0
    domain_silhouette_score: Optional[float] = None
    selected_subdomain_k: dict = Field(default_factory=dict)
    subdomain_silhouette_scores: dict = Field(default_factory=dict)
    drift: Optional[MCPDriftMonitor] = None
    incremental_update_count: int = 0
    dev_tools_enabled: bool = False
    reclustering: Optional[MCPReclusteringMonitor] = None
    newly_registered_tools: List[NewMCPToolMonitor] = Field(default_factory=list)
    domains: List[MCPDomainMonitor] = Field(default_factory=list)


class TemporaryMCPCleanupResponse(BaseModel):
    removed: List[str]
    hierarchy_available: bool


# Dashboard Schemas
class RecentDocumentSchema(BaseModel):
    id: int
    filename: str
    upload_time: datetime

class RecentQuestionSchema(BaseModel):
    session_id: int
    question: str
    created_at: datetime

class DashboardMetrics(BaseModel):
    total_pdfs: int
    total_chunks: int
    total_conversations: int
    recent_documents: List[RecentDocumentSchema]
    recent_questions: List[RecentQuestionSchema]
    storage_used_mb: float


# Evaluation Schemas
class EvalSampleItem(BaseModel):
    question: str
    answer: str
    contexts: List[str]
    ground_truth: str

class EvaluationRequest(BaseModel):
    """Inline evaluation request (alternative to file upload)."""
    report_name: str = "Unnamed Report"
    samples: List[EvalSampleItem] = Field(..., min_length=1)
    judge_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

class EvaluationResponse(BaseModel):
    id: int
    report_name: str
    summary: dict
    dataset_size: int
    judge_model: Optional[str] = None
    embedding_model: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True

class EvaluationReportListItem(BaseModel):
    id: int
    report_name: str
    dataset_size: int
    created_at: datetime

    class Config:
        from_attributes = True
