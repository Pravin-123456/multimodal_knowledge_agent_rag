from typing import Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict):
    query: str
    active_query: str
    route: str
    route_confidence: float
    text_results: List[Dict[str, Any]]
    image_results: List[Dict[str, Any]]
    visual_analysis: Optional[str]
    evidence_sufficient: bool
    retry_count: int
    max_retries: int
    final_answer: str
    citations: List[Dict[str, Any]]
    trace: List[str]