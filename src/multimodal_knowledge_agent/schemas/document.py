from typing import List, Optional
from pydantic import BaseModel, Field


class TextChunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int
    text: str
    chunk_index: int


class ExtractedImage(BaseModel):
    image_id: str
    doc_id: str
    doc_name: str
    page_number: int
    image_path: str
    width: int
    height: int
    extraction_type: str = Field(
        description="'embedded' for raster images or 'page_render' for vector diagrams"
    )
    caption: Optional[str] = None


class ProcessedDocument(BaseModel):
    doc_id: str
    doc_name: str
    total_pages: int
    chunks: List[TextChunk] = Field(default_factory=list)
    images: List[ExtractedImage] = Field(default_factory=list)