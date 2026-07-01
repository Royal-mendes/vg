from __future__ import annotations
from typing import Optional
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration


class VLMClient:
    def __init__(self, model_name: str, device: str = "cuda", dtype=torch.bfloat16):
        self.device = device
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=dtype,
            trust_remote_code=True,
            _attn_implementation="flash_attention_2" if _has_flash() else "eager",
        ).to(device).eval()

    @torch.inference_mode()
    def chat(
        self,
        prompt: str,
        image: Optional[Image.Image] = None,
        max_new_tokens: int = 256,
        do_sample: bool = False,
    ) -> str:
        content = []
        if image is not None:
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        from qwen_vl_utils import process_vision_info
        images, _ = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=images,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=0.1 if do_sample else 1.0,
        )
        gen = out[:, inputs.input_ids.shape[1]:]
        return self.processor.batch_decode(gen, skip_special_tokens=True)[0].strip()

    def yes_no(self, image: Image.Image, question: str) -> float:
        prompt = (
            f"{question}\n"
            "Look at the image and answer with a single word: YES or NO.\n"
            "Answer:"
        )
        resp = self.chat(prompt, image=image, max_new_tokens=6).strip().lower()
        if resp.startswith("yes"):
            return 1.0
        if resp.startswith("no"):
            return 0.0
        yes_kw = ["yes", "true", "correct", "indeed"]
        return 0.5 if not any(k in resp for k in ["no", "false"]) else 0.0

    def caption_brief(self, image: Image.Image) -> str:
        return self.chat("Describe this image region in one short sentence.",
                         image=image, max_new_tokens=64)


def _has_flash() -> bool:
    try:
        import flash_attn  # noqa: F401
        return True
    except Exception:
        return False
