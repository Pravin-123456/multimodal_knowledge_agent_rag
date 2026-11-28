from pathlib import Path
from typing import Optional, Union

from multimodal_knowledge_agent.ingestion.pdf_parser import PDFParser
from multimodal_knowledge_agent.schemas.document import ProcessedDocument
from multimodal_knowledge_agent.vision.captioner import ImageCaptioner


class IngestionPipeline:
    def __init__(
        self,
        parser: PDFParser,
        captioner: Optional[ImageCaptioner] = None,
        processed_dir: Union[str, Path] = "data/processed",
    ):
        self.parser = parser
        self.captioner = captioner
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        pdf_path: Union[str, Path],
        generate_captions: bool = True,
    ) -> ProcessedDocument:
        processed_doc = self.parser.parse(pdf_path)

        if generate_captions and processed_doc.images:
            if self.captioner is None:
                raise ValueError("ImageCaptioner is required when generate_captions=True")

            for img_record in processed_doc.images:
                img_record.caption = self.captioner.generate_caption(
                    img_record.image_path
                )

        manifest_path = self.processed_dir / f"{processed_doc.doc_id}.json"
        manifest_path.write_text(
            processed_doc.model_dump_json(indent=2), encoding="utf-8"
        )

        return processed_doc