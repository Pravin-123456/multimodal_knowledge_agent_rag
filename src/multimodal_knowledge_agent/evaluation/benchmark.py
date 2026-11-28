import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from multimodal_knowledge_agent.agent import MultimodalKnowledgeAgent


@dataclass
class EvalCase:
    query: str
    expected_route: str
    expected_pages: List[int]
    expected_keywords: List[str]


class AgentEvaluator:
    def __init__(self, agent: MultimodalKnowledgeAgent):
        self.agent = agent

    def evaluate(self, cases: List[EvalCase]) -> Dict[str, Any]:
        results = []
        route_hits = 0
        recall_hits = 0
        citation_hits = 0
        keyword_scores = []
        latencies = []

        for case in cases:
            t0 = time.perf_counter()
            state = self.agent.ask(case.query)
            latency_s = round(time.perf_counter() - t0, 3)
            latencies.append(latency_s)

            route_correct = state["route"] == case.expected_route
            if route_correct:
                route_hits += 1

            retrieved_pages = {c["page_number"] for c in state["citations"]}
            page_recall = (
                len(set(case.expected_pages) & retrieved_pages) / len(case.expected_pages)
                if case.expected_pages
                else 1.0
            )
            if page_recall == 1.0:
                recall_hits += 1

            answer_lower = state["final_answer"].lower()
            kw_matched = sum(
                1 for kw in case.expected_keywords if kw.lower() in answer_lower
            )
            kw_score = (
                kw_matched / len(case.expected_keywords)
                if case.expected_keywords
                else 1.0
            )
            keyword_scores.append(kw_score)

            has_inline_citation = any(
                f"page {p}" in answer_lower for p in case.expected_pages
            )
            if has_inline_citation:
                citation_hits += 1

            results.append(
                {
                    "query": case.query,
                    "expected_route": case.expected_route,
                    "actual_route": state["route"],
                    "route_correct": route_correct,
                    "expected_pages": case.expected_pages,
                    "retrieved_pages": sorted(retrieved_pages),
                    "page_recall": round(page_recall, 3),
                    "keyword_coverage": round(kw_score, 3),
                    "has_inline_citation": has_inline_citation,
                    "latency_s": latency_s,
                    "trace": state["trace"],
                }
            )

        n = len(cases)
        summary = {
            "total_cases": n,
            "routing_accuracy": round(route_hits / n, 3),
            "full_page_recall_at_k": round(recall_hits / n, 3),
            "inline_citation_rate": round(citation_hits / n, 3),
            "avg_keyword_coverage": round(sum(keyword_scores) / n, 3),
            "avg_latency_s": round(sum(latencies) / n, 3),
        }

        report = {"summary": summary, "cases": results}
        out_path = Path("artifacts/eval_report.json")
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report