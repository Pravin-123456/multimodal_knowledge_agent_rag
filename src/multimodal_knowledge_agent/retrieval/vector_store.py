import json
from pathlib import Path
from typing import Any, Dict, List, Union
import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from multimodal_knowledge_agent.embeddings import TextEmbedder, VisualEmbedder
from multimodal_knowledge_agent.schemas.document import ProcessedDocument


class MultimodalVectorStore:
    def __init__(
        self,
        text_embedder: TextEmbedder,
        visual_embedder: VisualEmbedder,
        index_dir: Union[str, Path] = "artifacts/indexes",
    ):
        self.text_embedder = text_embedder
        self.visual_embedder = visual_embedder
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.text_index = faiss.IndexFlatIP(self.text_embedder.dimension)
        self.visual_index = faiss.IndexFlatIP(self.visual_embedder.dimension)

        self.text_records: List[Dict[str, Any]] = []
        self.visual_records: List[Dict[str, Any]] = []
        self.bm25: BM25Okapi | None = None

    def _rebuild_bm25(self):
        if not self.text_records:
            self.bm25 = None
            return
        tokenized = [rec["content"].lower().split() for rec in self.text_records]
        self.bm25 = BM25Okapi(tokenized)

    def add_document(self, doc: ProcessedDocument):
        existing_doc_ids = {r["doc_id"] for r in self.text_records}
        existing_doc_ids.update(r["doc_id"] for r in self.visual_records)
        if doc.doc_id in existing_doc_ids:
            return

        new_text_records: List[Dict[str, Any]] = []
        for chunk in doc.chunks:
            new_text_records.append(
                {
                    "record_id": chunk.chunk_id,
                    "source_type": "text_chunk",
                    "doc_id": chunk.doc_id,
                    "doc_name": chunk.doc_name,
                    "page_number": chunk.page_number,
                    "content": chunk.text,
                    "image_path": None,
                }
            )

        for img in doc.images:
            if img.caption:
                new_text_records.append(
                    {
                        "record_id": f"{img.image_id}_caption",
                        "source_type": "image_caption",
                        "doc_id": img.doc_id,
                        "doc_name": img.doc_name,
                        "page_number": img.page_number,
                        "content": f"[Image on Page {img.page_number}]: {img.caption}",
                        "image_path": img.image_path,
                    }
                )

        if new_text_records:
            texts = [r["content"] for r in new_text_records]
            text_vecs = self.text_embedder.embed_documents(texts)
            self.text_index.add(text_vecs)
            self.text_records.extend(new_text_records)
            self._rebuild_bm25()

        if doc.images:
            img_paths = [img.image_path for img in doc.images]
            img_vecs = self.visual_embedder.embed_images(img_paths)
            self.visual_index.add(img_vecs)

            for img in doc.images:
                self.visual_records.append(
                    {
                        "image_id": img.image_id,
                        "doc_id": img.doc_id,
                        "doc_name": img.doc_name,
                        "page_number": img.page_number,
                        "image_path": img.image_path,
                        "extraction_type": img.extraction_type,
                        "caption": img.caption or "",
                    }
                )

    def search_text_hybrid(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        if not self.text_records:
            return []

        n_items = len(self.text_records)
        k_fetch = min(max(top_k * 2, 6), n_items)

        q_vec = self.text_embedder.embed_query(query)
        _, dense_indices = self.text_index.search(q_vec, k_fetch)
        dense_ranks = {int(idx): rank for rank, idx in enumerate(dense_indices[0]) if idx >= 0}

        bm25_scores = self.bm25.get_scores(query.lower().split())
        sparse_order = np.argsort(bm25_scores)[::-1][:k_fetch]
        sparse_ranks = {int(idx): rank for rank, idx in enumerate(sparse_order) if bm25_scores[idx] > 0}

        rrf_scores: Dict[int, float] = {}
        for idx in set(dense_ranks.keys()) | set(sparse_ranks.keys()):
            score = 0.0
            if idx in dense_ranks:
                score += 1.0 / (60 + dense_ranks[idx])
            if idx in sparse_ranks:
                score += 1.0 / (60 + sparse_ranks[idx])
            rrf_scores[idx] = score

        ranked_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:top_k]

        results = []
        for idx in ranked_indices:
            item = dict(self.text_records[idx])
            item["score"] = round(rrf_scores[idx], 5)
            results.append(item)
        return results

    def search_images(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not self.visual_records:
            return []

        n_items = len(self.visual_records)
        k_fetch = min(max(top_k * 2, 5), n_items)

        # 1. Dense CLIP visual similarity ranks
        q_vec = self.visual_embedder.embed_text_query(query)
        _, indices = self.visual_index.search(q_vec, k_fetch)
        clip_ranks = {int(idx): rank for rank, idx in enumerate(indices[0]) if idx >= 0}

        # 2. Text/Caption similarity ranks (uses Qwen2.5-VL's detailed diagram captions)
        caption_hits = self.search_text_hybrid(query, top_k=max(top_k * 10, 30))
        path_to_vis_idx = {rec["image_path"]: i for i, rec in enumerate(self.visual_records)}
        caption_ranks: Dict[int, int] = {}
        rank_counter = 0
        for hit in caption_hits:
            if hit.get("source_type") != "image_caption":
                continue
            img_path = hit.get("image_path")
            if img_path and img_path in path_to_vis_idx:
                vis_idx = path_to_vis_idx[img_path]
                if vis_idx not in caption_ranks:
                    caption_ranks[vis_idx] = rank_counter
                    rank_counter += 1

        # 3. Fuse CLIP + Caption ranks (weight captions higher for technical diagrams)
        rrf_scores: Dict[int, float] = {}
        for idx in set(clip_ranks.keys()) | set(caption_ranks.keys()):
            score = 0.0
            if idx in clip_ranks:
                score += 1.0 / (60 + clip_ranks[idx])
            if idx in caption_ranks:
                score += 3.0 / (60 + caption_ranks[idx])
            rrf_scores[idx] = score

        ranked_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:top_k]

        results = []
        for idx in ranked_indices:
            item = dict(self.visual_records[idx])
            item["score"] = round(rrf_scores[idx], 5)
            results.append(item)
        return results

    def save(self):
        faiss.write_index(self.text_index, str(self.index_dir / "text.index"))
        faiss.write_index(self.visual_index, str(self.index_dir / "visual.index"))
        (self.index_dir / "text_records.json").write_text(
            json.dumps(self.text_records, indent=2), encoding="utf-8"
        )
        (self.index_dir / "visual_records.json").write_text(
            json.dumps(self.visual_records, indent=2), encoding="utf-8"
        )

    def load(self):
        text_idx_path = self.index_dir / "text.index"
        vis_idx_path = self.index_dir / "visual.index"
        if not text_idx_path.exists() or not vis_idx_path.exists():
            raise FileNotFoundError(f"Saved indexes not found in {self.index_dir}")

        self.text_index = faiss.read_index(str(text_idx_path))
        self.visual_index = faiss.read_index(str(vis_idx_path))
        self.text_records = json.loads(
            (self.index_dir / "text_records.json").read_text(encoding="utf-8")
        )
        self.visual_records = json.loads(
            (self.index_dir / "visual_records.json").read_text(encoding="utf-8")
        )
        self._rebuild_bm25()