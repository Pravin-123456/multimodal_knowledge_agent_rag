import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration


class VisionModel:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        load_in_4bit: bool = True,
    ):
        self.model_id = model_id
        self.load_in_4bit = load_in_4bit
        self.model = None
        self.processor = None

    def load(self):
        if self.model is not None:
            return

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available. Install a CUDA-enabled PyTorch build "
                "and verify that an NVIDIA GPU driver is installed."
            )

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        model_kwargs = {"device_map": {"": 0}}
        if self.load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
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