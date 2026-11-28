from multimodal_knowledge_agent.vision.captioner import ImageCaptioner
from multimodal_knowledge_agent.vision.model import VisionModel
from multimodal_knowledge_agent.vision.visual_qa import VisualQA

__all__ = ["VisionModel", "ImageCaptioner", "VisualQA"]


def main() -> None:
    import os

    from multimodal_knowledge_agent.app.gradio_ui import build_default_app

    use_4bit = os.getenv("LOAD_IN_4BIT", "true").lower() == "true"
    app = build_default_app(load_in_4bit=use_4bit)
    app.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
    )