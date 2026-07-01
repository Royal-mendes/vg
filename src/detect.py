from __future__ import annotations
from typing import Optional
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

from .config import Config
from .geometry import nms, Box
from .types import ObjectRef


class Detector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = cfg.device
        self.dtype = cfg.torch_dtype
        self.processor = AutoProcessor.from_pretrained(cfg.detector_model)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            cfg.detector_model, torch_dtype=self.dtype
        ).to(self.device).eval()

    @torch.inference_mode()
    def detect(
        self,
        image: Image.Image,
        phrases: list[str],
        box_threshold: Optional[float] = None,
        text_threshold: Optional[float] = None,
    ) -> dict[str, list[tuple[Box, float]]]:
        if not phrases:
            return {}
        box_threshold = box_threshold or self.cfg.box_threshold
        text_threshold = text_threshold or self.cfg.text_threshold
        unique = list(dict.fromkeys(p.lower().strip(". ") for p in phrases if p))
        text = ". ".join(unique) + "."

        W, H = image.size
        inputs = self.processor(
            images=image, text=text, return_tensors="pt"
        ).to(self.device)
        outputs = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(H, W)],
        )[0]

        out: dict[str, list[tuple[Box, float]]] = {p: [] for p in unique}
        for box, score, label in zip(
            results["boxes"].tolist(),
            results["scores"].tolist(),
            results["text_labels"] if "text_labels" in results else results["labels"],
        ):
            label = label.lower().strip(". ")
            key = self._match_phrase(label, unique)
            if key is None:
                continue
            out[key].append((tuple(box), float(score)))

        kept: dict[str, list[tuple[Box, float]]] = {}
        for p, dets in out.items():
            if not dets:
                kept[p] = []
                continue
            boxes = [d[0] for d in dets]
            scores = [d[1] for d in dets]
            keep_idx = nms(boxes, scores, self.cfg.nms_threshold)
            dets_sorted = sorted([dets[i] for i in keep_idx], key=lambda x: -x[1])
            kept[p] = dets_sorted[: self.cfg.topk_per_phrase]
        return kept

    @staticmethod
    def _match_phrase(label: str, phrases: list[str]) -> Optional[str]:
        if label in phrases:
            return label
        for p in phrases:
            if p in label or label in p:
                return p
        return None

    def detect_for_object(self, image: Image.Image, obj: ObjectRef):
        phrases = [obj.name] + [a.text for a in obj.attributes if " " not in a.text]
        phrases = list(dict.fromkeys(phrases))
        return self.detect(image, phrases)
