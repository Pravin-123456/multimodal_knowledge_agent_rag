from pathlib import Path
from typing import Union
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info

from multimodal_knowledge_agent.vision.model import VisionModel


class ImageCaptioner:
    def __init__(self, vision_model: VisionModel):
        self.vision_model = vision_model

    def generate_caption(
        self,
        image_source: Union[str, Path, Image.Image],
        prompt: str = (
            "Describe this image in detail. If it is a diagram, chart, or screenshot, "
            "identify its components, labels, relationships, and key data points."
        ),
        max_new_tokens: int = 128,
    ) -> str:
        if not self.vision_model.is_loaded:
            self.vision_model.load()

        if isinstance(image_source, (str, Path)):
            image = Image.open(image_source).convert("RGB")
        elif isinstance(image_source, Image.Image):
            image = image_source.convert("RGB")
        else:
            raise ValueError("image_source must be a file path or PIL.Image.Image")

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image,
                        "min_pixels": 128 * 28 * 28,
                        "max_pixels": 512 * 28 * 28,
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]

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