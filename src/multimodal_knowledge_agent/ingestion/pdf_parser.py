import hashlib
from pathlib import Path
from typing import List, Union
import pymupdf

from multimodal_knowledge_agent.schemas.document import (
    ExtractedImage,
    ProcessedDocument,
    TextChunk,
)


class PDFParser:
    def __init__(
        self,
        output_image_dir: Union[str, Path] = "data/processed/images",
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        min_image_dim: int = 120,
        min_vector_primitives: int = 25,
    ):
        self.output_image_dir = Path(output_image_dir)
        self.output_image_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_image_dim = min_image_dim
        self.min_vector_primitives = min_vector_primitives

    def _generate_doc_id(self, pdf_path: Path) -> str:
        digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()[:12]
        return f"doc_{digest}"

    def _chunk_text(self, text: str) -> List[str]:
        cleaned = " ".join(text.split())
        if not cleaned:
            return []

        chunks = []
        start = 0
        text_len = len(cleaned)

        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            if end < text_len:
                last_space = cleaned.rfind(" ", start, end)
                if last_space > start + (self.chunk_size // 2):
                    end = last_space

            chunk = cleaned[start:end].strip()
            if chunk:
                chunks.append(chunk)

            if end >= text_len:
                break
            start = max(end - self.chunk_overlap, start + 1)

        return chunks

    def _extract_page_visuals(
        self,
        doc: pymupdf.Document,
        page: pymupdf.Page,
        doc_id: str,
        doc_name: str,
        page_num: int,
    ) -> List[ExtractedImage]:
        extracted: List[ExtractedImage] = []
        seen_xrefs = set()

        for img_idx, img_info in enumerate(page.get_images(full=True)):
            xref = img_info[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)

            base_image = doc.extract_image(xref)
            width = base_image.get("width", 0)
            height = base_image.get("height", 0)

            if width < self.min_image_dim or height < self.min_image_dim:
                continue

            ext = base_image.get("ext", "png")
            image_id = f"{doc_id}_p{page_num}_img{img_idx}"
            image_path = self.output_image_dir / f"{image_id}.{ext}"
            image_path.write_bytes(base_image["image"])

            extracted.append(
                ExtractedImage(
                    image_id=image_id,
                    doc_id=doc_id,
                    doc_name=doc_name,
                    page_number=page_num,
                    image_path=str(image_path),
                    width=width,
                    height=height,
                    extraction_type="embedded",
                )
            )

        if not extracted:
            drawings = page.get_drawings()
            primitive_count = sum(len(d.get("items", [])) for d in drawings)
            if primitive_count >= self.min_vector_primitives:
                pix = page.get_pixmap(matrix=pymupdf.Matrix(2.0, 2.0), alpha=False)
                image_id = f"{doc_id}_p{page_num}_render"
                image_path = self.output_image_dir / f"{image_id}.png"
                pix.save(str(image_path))

                extracted.append(
                    ExtractedImage(
                        image_id=image_id,
                        doc_id=doc_id,
                        doc_name=doc_name,
                        page_number=page_num,
                        image_path=str(image_path),
                        width=pix.width,
                        height=pix.height,
                        extraction_type="page_render",
                    )
                )

        return extracted

    def parse(self, pdf_path: Union[str, Path]) -> ProcessedDocument:
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        doc_id = self._generate_doc_id(path)
        doc_name = path.name
        all_chunks: List[TextChunk] = []
        all_images: List[ExtractedImage] = []

        with pymupdf.open(path) as doc:
            total_pages = len(doc)
            for page_idx in range(total_pages):
                page_num = page_idx + 1
                page = doc[page_idx]

                raw_text = page.get_text("text")
                page_chunks = self._chunk_text(raw_text)
                for chunk_idx, chunk_text in enumerate(page_chunks):
                    all_chunks.append(
                        TextChunk(
                            chunk_id=f"{doc_id}_p{page_num}_c{chunk_idx}",
                            doc_id=doc_id,
                            doc_name=doc_name,
                            page_number=page_num,
                            text=chunk_text,
                            chunk_index=chunk_idx,
                        )
                    )

                page_images = self._extract_page_visuals(
                    doc=doc,
                    page=page,
                    doc_id=doc_id,
                    doc_name=doc_name,
                    page_num=page_num,
                )
                all_images.extend(page_images)

        return ProcessedDocument(
            doc_id=doc_id,
            doc_name=doc_name,
            total_pages=total_pages,
            chunks=all_chunks,
            images=all_images,
        )