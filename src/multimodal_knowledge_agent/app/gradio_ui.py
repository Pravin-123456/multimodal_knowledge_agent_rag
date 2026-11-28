import os
import shutil
from pathlib import Path
import gradio as gr
import torch

from multimodal_knowledge_agent.agent import MultimodalKnowledgeAgent
from multimodal_knowledge_agent.embeddings import TextEmbedder, VisualEmbedder
from multimodal_knowledge_agent.ingestion import IngestionPipeline, PDFParser
from multimodal_knowledge_agent.retrieval import MultimodalVectorStore
from multimodal_knowledge_agent.routing import QueryRouter
from multimodal_knowledge_agent.vision import ImageCaptioner, VisionModel


def create_demo(
    agent: MultimodalKnowledgeAgent,
    pipeline: IngestionPipeline,
    vector_store: MultimodalVectorStore,
) -> gr.Blocks:
    def ingest_pdf(file_obj):
        if file_obj is None:
            return "Please upload a PDF first."
        dest = Path("data/raw") / Path(file_obj.name).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(file_obj.name, dest)

        processed = pipeline.run(dest)
        vector_store.add_document(processed)
        vector_store.save()
        return (
            f"Ingested '{processed.doc_name}' ({processed.total_pages} pages): "
            f"{len(processed.chunks)} text chunks, {len(processed.images)} visual elements indexed."
        )

    def answer_question(query: str):
        if not query.strip():
            return "Please enter a question.", "", []
        state = agent.ask(query)
        trace_str = " -> ".join(state["trace"])

        gallery_items = []
        seen = set()
        for c in state["citations"]:
            if c["type"] == "image" and c["image_path"] not in seen:
                seen.add(c["image_path"])
                gallery_items.append(
                    (c["image_path"], f"{c['doc_name']} — Page {c['page_number']}")
                )

        return state["final_answer"], trace_str, gallery_items

    with gr.Blocks(title="Multimodal Knowledge Agent") as demo:
        gr.Markdown("# Multimodal Knowledge Agent (LangGraph + Qwen2.5-VL + FAISS)")

        with gr.Row():
            with gr.Column(scale=1):
                pdf_input = gr.File(label="Upload Technical PDF", file_types=[".pdf"])
                ingest_btn = gr.Button("Ingest & Index PDF", variant="secondary")
                ingest_status = gr.Textbox(label="Ingestion Status", interactive=False)

            with gr.Column(scale=2):
                query_box = gr.Textbox(
                    label="Ask about text, charts, or architecture diagrams",
                    placeholder="e.g., Compare the architecture on page 1 with page 2.",
                )
                ask_btn = gr.Button("Ask Agent", variant="primary")
                answer_out = gr.Markdown(label="Grounded Answer")
                trace_out = gr.Textbox(label="LangGraph Execution Trace", interactive=False)
                gallery_out = gr.Gallery(label="Cited Diagrams & Pages", columns=2, height=260)

        ingest_btn.click(ingest_pdf, inputs=[pdf_input], outputs=[ingest_status])
        ask_btn.click(
            answer_question,
            inputs=[query_box],
            outputs=[answer_out, trace_out, gallery_out],
        )

    return demo


def build_default_app(load_in_4bit: bool = True) -> gr.Blocks:
    project_root = Path(__file__).resolve().parents[3]

    vision_model = VisionModel(load_in_4bit=load_in_4bit)
    captioner = ImageCaptioner(vision_model)
    parser = PDFParser(output_image_dir=project_root / "data" / "processed" / "images")
    pipeline = IngestionPipeline(
        parser=parser,
        captioner=captioner,
        processed_dir=project_root / "data" / "processed",
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    text_embedder = TextEmbedder(device=device)
    visual_embedder = VisualEmbedder(device=device)
    vector_store = MultimodalVectorStore(
        text_embedder,
        visual_embedder,
        index_dir=project_root / "artifacts" / "indexes",
    )
    text_index = project_root / "artifacts" / "indexes" / "text.index"
    visual_index = project_root / "artifacts" / "indexes" / "visual.index"
    if text_index.exists() and visual_index.exists():
        vector_store.load()

    router = QueryRouter(confidence_threshold=0.45)
    router_path = project_root / "artifacts" / "classifier" / "query_router.joblib"
    if router_path.exists():
        router.load(router_path)
    else:
        router.train()
        router.save(router_path)

    agent = MultimodalKnowledgeAgent(
        router=router,
        vector_store=vector_store,
        vision_model=vision_model,
    )
    return create_demo(agent, pipeline, vector_store)


if __name__ == "__main__":
    use_4bit = os.getenv("LOAD_IN_4BIT", "true").lower() == "true"
    app = build_default_app(load_in_4bit=use_4bit)
    app.launch(server_name="0.0.0.0", server_port=7860)