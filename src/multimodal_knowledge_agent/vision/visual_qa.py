from pathlib import Path
from typing import List, Optional, Union
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info

from multimodal_knowledge_agent.vision.model import VisionModel

ImageInput = Union[str, Path, Image.Image]


class VisualQA:
    def __init__(self, vision_model: VisionModel):
        self.vision_model = vision_model

    def _load_image(self, source: ImageInput) -> Image.Image:
        if isinstance(source, (str, Path)):
            return Image.open(source).convert("RGB")
        if isinstance(source, Image.Image):
            return source.convert("RGB")
        raise ValueError("Each image must be a file path or PIL.Image.Image")

    def answer(
        self,
        question: str,
        images: Union[ImageInput, List[ImageInput]],
        text_context: Optional[str] = None,
        max_new_tokens: int = 256,
    ) -> str:
        if not self.vision_model.is_loaded:
            self.vision_model.load()

        image_list = images if isinstance(images, list) else [images]
        if not image_list:
            raise ValueError("At least one image must be provided for VisualQA.")

        pil_images = [self._load_image(img) for img in image_list]

        content = []
        for idx, img in enumerate(pil_images, start=1):
            if len(pil_images) > 1:
                content.append({"type": "text", "text": f"[Image {idx}]"})
            content.append(
                {
                    "type": "image",
                    "image": img,
                    "min_pixels": 128 * 28 * 28,
                    "max_pixels": 512 * 28 * 28,
                }
            )

        prompt_parts = [
            "Answer the user's question strictly based on the provided image(s) and context.",
            "If the answer cannot be determined from the visual or textual evidence, say so explicitly.",
        ]
        if text_context:
            prompt_parts.append(f"\nDocument Context:\n{text_context}")
        prompt_parts.append(f"\nQuestion: {question}")

        content.append({"type": "text", "text": "\n".join(prompt_parts)})

        messages = [{"role": "user", "content": content}]

        processor = self.vision_model.processor
        model = self.vision_model.model

        text_prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = processor(
            text=[text_prompt],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(model.device)

        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        output_text = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        return output_text[0].strip()