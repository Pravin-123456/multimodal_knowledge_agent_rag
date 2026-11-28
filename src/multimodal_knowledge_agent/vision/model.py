import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration


class VisionModel:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        load_in_4bit: bool = False,
    ):
        self.model_id = model_id
        self.load_in_4bit = load_in_4bit
        self.model = None
        self.processor = None

    def load(self):
        if self.model is not None:
            return

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is not available.")

        self.processor = AutoProcessor.from_pretrained(self.model_id)

        model_kwargs = {"device_map": "auto"}
        if self.load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        else:
            model_kwargs["torch_dtype"] = torch.float16

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id,
            **model_kwargs,
        )
        self.model.eval()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None