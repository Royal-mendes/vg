from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Config:
    vlm_model: str = "Qwen/Qwen2-VL-2B-Instruct"
    vlm_7b_model: str = "Qwen/Qwen2-VL-7B-Instruct"
    detector_model: str = "IDEA-Research/grounding-dino-tiny"

    device: str = "cuda"
    dtype: str = "bf16"

    use_7b: bool = False

    box_threshold: float = 0.20
    text_threshold: float = 0.20
    nms_threshold: float = 0.50
    topk_per_phrase: int = 6

    w_attr: float = 0.5
    w_rel: float = 0.5
    confidence_tau: float = 0.55

    max_rectify_steps: int = 2
    early_stop_on_easy: bool = True

    use_geometry: bool = True
    use_decompose: bool = True
    use_rectify: bool = True

    max_new_tokens_decompose: int = 384
    max_new_tokens_verify: int = 16
    image_short_side: int = 448

    @property
    def torch_dtype(self):
        import torch
        if self.dtype == "bf16":
            return torch.bfloat16
        if self.dtype == "fp16":
            return torch.float16
        return torch.float32

    @property
    def active_vlm_model(self) -> str:
        return self.vlm_7b_model if self.use_7b else self.vlm_model

    @classmethod
    def from_args(cls, **kwargs) -> "Config":
        cfg = cls()
        for k, v in kwargs.items():
            if hasattr(cfg, k) and v is not None:
                setattr(cfg, k, v)
        return cfg

    def ablate(self, **flags) -> "Config":
        import copy
        c = copy.deepcopy(self)
        for k, v in flags.items():
            if hasattr(c, k):
                setattr(c, k, v)
        return c

    def tag(self) -> str:
        parts = []
        if not self.use_decompose:
            parts.append("noDecomp")
        if not self.use_rectify:
            parts.append("noRect")
        if not self.use_geometry:
            parts.append("noGeom")
        if self.use_7b:
            parts.append("7B")
        parts.append(f"K{self.max_rectify_steps}")
        if not parts:
            return "full"
        return "_".join(parts)
