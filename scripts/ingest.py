import argparse
from pathlib import Path
import torch

from multimodal_knowledge_agent.embeddings import TextEmbedder, VisualEmbedder
from multimodal_knowledge_agent.ingestion import IngestionPipeline, PDFParser
from multimodal_knowledge_agent.retrieval import MultimodalVectorStore
from multimodal_knowledge_agent.routing import QueryRouter
from multimodal_knowledge_agent.vision import ImageCaptioner, VisionModel


def main():
    parser = argparse.ArgumentParser(description="Ingest and index a technical PDF.")
    parser.add_argument("--pdf", type=Path, required=True, help="Path to input PDF")
    parser.add_argument("--load-in-4bit", action="store_true", help="Quantize VLM to 4-bit")
    args = parser.parse_args()

    vision_model = VisionModel(load_in_4bit=args.load_in_4bit)
    captioner = ImageCaptioner(vision_model)
    pipeline = IngestionPipeline(parser=PDFParser(), captioner=captioner)

    processed = pipeline.run(args.pdf, generate_captions=True)
    print(f"Parsed '{processed.doc_name}': {len(processed.chunks)} chunks, {len(processed.images)} images.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vector_store = MultimodalVectorStore(
        text_embedder=TextEmbedder(device=device),
        visual_embedder=VisualEmbedder(device=device),
    )
    if Path("artifacts/indexes/text.index").exists():
        vector_store.load()

    vector_store.add_document(processed)
    vector_store.save()

    router_path = Path("artifacts/classifier/query_router.joblib")
    if not router_path.exists():
        router = QueryRouter(confidence_threshold=0.45)
        router.train()
        router.save(router_path)

    print("Index and router artifacts saved.")


if __name__ == "__main__":
    main()