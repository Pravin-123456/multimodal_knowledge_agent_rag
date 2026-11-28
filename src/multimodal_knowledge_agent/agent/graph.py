from typing import Any, Dict, List
import torch
from langgraph.graph import END, StateGraph

from multimodal_knowledge_agent.agent.state import AgentState
from multimodal_knowledge_agent.retrieval import MultimodalVectorStore
from multimodal_knowledge_agent.routing import QueryRouter
from multimodal_knowledge_agent.vision import VisionModel, VisualQA


class MultimodalKnowledgeAgent:
    def __init__(
        self,
        router: QueryRouter,
        vector_store: MultimodalVectorStore,
        vision_model: VisionModel,
        max_retries: int = 1,
    ):
        self.router = router
        self.vector_store = vector_store
        self.vision_model = vision_model
        self.visual_qa = VisualQA(vision_model)
        self.max_retries = max_retries
        self.graph = self._build_graph()

    def _route_node(self, state: AgentState) -> Dict[str, Any]:
        decision = self.router.predict(state["query"])
        return {
            "active_query": state["query"],
            "route": decision["route"],
            "route_confidence": decision["confidence"],
            "trace": state.get("trace", [])
            + [f"route_query -> {decision['route']} (conf={decision['confidence']})"],
        }

    def _retrieve_node(self, state: AgentState) -> Dict[str, Any]:
        route = state["route"]
        q = state["active_query"]

        text_hits = state.get("text_results", [])
        image_hits = state.get("image_results", [])

        if route in ("text", "multimodal"):
            new_text = self.vector_store.search_text_hybrid(q, top_k=3)
            seen_ids = {r["record_id"] for r in text_hits}
            for item in new_text:
                if item["record_id"] not in seen_ids:
                    text_hits.append(item)

        if route in ("visual", "multimodal"):
            new_imgs = self.vector_store.search_images(q, top_k=2)
            seen_imgs = {r["image_id"] for r in image_hits}
            for item in new_imgs:
                if item["image_id"] not in seen_imgs:
                    image_hits.append(item)

        return {
            "text_results": text_hits,
            "image_results": image_hits,
            "trace": state["trace"]
            + [f"retrieve_evidence -> text={len(text_hits)}, images={len(image_hits)}"],
        }

    def _grade_evidence_node(self, state: AgentState) -> Dict[str, Any]:
        route = state["route"]
        has_text = len(state.get("text_results", [])) > 0
        has_images = len(state.get("image_results", [])) > 0

        if route == "text":
            sufficient = has_text
        elif route == "visual":
            sufficient = has_images
        else:
            sufficient = has_text and has_images

        return {
            "evidence_sufficient": sufficient,
            "trace": state["trace"] + [f"grade_evidence -> sufficient={sufficient}"],
        }

    def _should_retry(self, state: AgentState) -> str:
        if not state["evidence_sufficient"] and state["retry_count"] < state["max_retries"]:
            return "retry"
        if state["route"] in ("visual", "multimodal") and state.get("image_results"):
            return "visual_qa"
        return "synthesize"

    def _broaden_query_node(self, state: AgentState) -> Dict[str, Any]:
        keywords = [
            w for w in state["query"].replace("?", "").split() if len(w) > 3
        ]
        broadened = " ".join(keywords) if keywords else state["query"]
        return {
            "active_query": broadened,
            "retry_count": state["retry_count"] + 1,
            "trace": state["trace"] + [f"broaden_query -> '{broadened}'"],
        }

    def _visual_qa_node(self, state: AgentState) -> Dict[str, Any]:
        images = [img["image_path"] for img in state["image_results"][:2]]
        text_snippet = "\n".join(
            f"[Page {r['page_number']}] {r['content']}"
            for r in state.get("text_results", [])[:3]
        )
        analysis = self.visual_qa.answer(
            question=state["query"],
            images=images,
            text_context=text_snippet or None,
        )
        return {
            "visual_analysis": analysis,
            "trace": state["trace"]
            + [f"analyze_visuals -> inspected {len(images)} image(s)"],
        }

    def _synthesize_node(self, state: AgentState) -> Dict[str, Any]:
        if not self.vision_model.is_loaded:
            self.vision_model.load()

        context_blocks: List[str] = []
        citations: List[Dict[str, Any]] = []

        for r in state.get("text_results", []):
            context_blocks.append(
                f"[Source: {r['doc_name']}, Page {r['page_number']}] {r['content']}"
            )
            citations.append(
                {
                    "type": r["source_type"],
                    "doc_name": r["doc_name"],
                    "page_number": r["page_number"],
                    "id": r["record_id"],
                }
            )

        for img in state.get("image_results", []):
            citations.append(
                {
                    "type": "image",
                    "doc_name": img["doc_name"],
                    "page_number": img["page_number"],
                    "id": img["image_id"],
                    "image_path": img["image_path"],
                }
            )

        if state.get("visual_analysis"):
            context_blocks.append(
                f"[Visual Analysis Findings]\n{state['visual_analysis']}"
            )

        evidence_text = (
            "\n\n".join(context_blocks)
            if context_blocks
            else "No relevant evidence found in the knowledge base."
        )

        prompt = (
            "You are a precise technical knowledge assistant. Answer the user's question "
            "strictly using the retrieved evidence below. Cite page numbers inline like [Page 1]. "
            "If the evidence does not contain the answer, state that clearly.\n\n"
            f"Retrieved Evidence:\n{evidence_text}\n\n"
            f"Question: {state['query']}\n\nAnswer:"
        )

        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        processor = self.vision_model.processor
        model = self.vision_model.model

        text_prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=[text_prompt], padding=True, return_tensors="pt"
        ).to(model.device)

        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs, max_new_tokens=256, do_sample=False
            )

        trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        answer = processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

        return {
            "final_answer": answer,
            "citations": citations,
            "trace": state["trace"] + ["synthesize_answer -> complete"],
        }

    def _build_graph(self):
        workflow = StateGraph(AgentState)

        workflow.add_node("route_query", self._route_node)
        workflow.add_node("retrieve_evidence", self._retrieve_node)
        workflow.add_node("grade_evidence", self._grade_evidence_node)
        workflow.add_node("broaden_query", self._broaden_query_node)
        workflow.add_node("analyze_visuals", self._visual_qa_node)
        workflow.add_node("synthesize_answer", self._synthesize_node)

        workflow.set_entry_point("route_query")
        workflow.add_edge("route_query", "retrieve_evidence")
        workflow.add_edge("retrieve_evidence", "grade_evidence")

        workflow.add_conditional_edges(
            "grade_evidence",
            self._should_retry,
            {
                "retry": "broaden_query",
                "visual_qa": "analyze_visuals",
                "synthesize": "synthesize_answer",
            },
        )

        workflow.add_edge("broaden_query", "retrieve_evidence")
        workflow.add_edge("analyze_visuals", "synthesize_answer")
        workflow.add_edge("synthesize_answer", END)

        return workflow.compile()

    def ask(self, query: str) -> AgentState:
        initial_state: AgentState = {
            "query": query,
            "active_query": query,
            "route": "multimodal",
            "route_confidence": 0.0,
            "text_results": [],
            "image_results": [],
            "visual_analysis": None,
            "evidence_sufficient": False,
            "retry_count": 0,
            "max_retries": self.max_retries,
            "final_answer": "",
            "citations": [],
            "trace": [],
        }
        return self.graph.invoke(initial_state)