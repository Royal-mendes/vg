from __future__ import annotations
from typing import Optional
from PIL import Image

from .config import Config
from .geometry import (
    Box, relation_satisfied, center, crop_box, iou,
)
from .types import ConstraintGraph, ObjectRef, Candidate, Relation
from .vlm import VLMClient


class Verifier:
    def __init__(self, vlm: VLMClient, cfg: Config):
        self.vlm = vlm
        self.cfg = cfg
        self._attr_cache: dict[tuple, float] = {}

    def verify(
        self,
        image: Image.Image,
        graph: ConstraintGraph,
        detections: dict[str, list[tuple[Box, float]]],
    ) -> list[Candidate]:
        head = graph.head
        head_dets = detections.get(head.name.lower(), [])
        if not head_dets:
            head_dets = self._best_alt(head, detections)
        if not head_dets:
            return []

        candidates: list[Candidate] = []
        for box, det_score in head_dets:
            c = Candidate(box=box, label=head.name, object_ref=head, det_score=det_score)
            attr_detail, c.attr_score = self._attr_score(image, head, box)
            rel_detail, c.rel_score = self._rel_score(graph, box, detections)
            c.attr_detail = attr_detail
            c.rel_detail = rel_detail
            c.update_total(self.cfg.w_attr, self.cfg.w_rel)
            candidates.append(c)

        candidates.sort(key=lambda c: (-c.total_score, -c.det_score))
        return candidates

    def _attr_score(self, image: Image.Image, obj: ObjectRef, box: Box) -> tuple[dict[str, float], float]:
        if not obj.attributes:
            return {}, 0.6
        crop = image.crop(crop_box(image.size, box, pad_frac=0.08))
        detail: dict[str, float] = {}
        for a in obj.attributes:
            key = (round(box[0]), round(box[1]), round(box[2]), round(box[3]), a.text)
            if key in self._attr_cache:
                s = self._attr_cache[key]
            else:
                q = f"Is there a {obj.name} that is {a.text} in this image?"
                s = self.vlm.yes_no(crop, q)
                self._attr_cache[key] = s
            detail[a.text] = s
        return detail, sum(detail.values()) / len(detail)

    def _rel_score(
        self,
        graph: ConstraintGraph,
        subj_box: Box,
        detections: dict[str, list[tuple[Box, float]]],
    ) -> tuple[dict[str, float], float]:
        head = graph.head
        if not head.relations:
            return {}, 0.6
        if not self.cfg.use_geometry:
            return {}, 0.5
        detail: dict[str, float] = {}
        for rel in head.relations:
            tgt_boxes = self._resolve_target_boxes(rel, detections)
            if not tgt_boxes:
                detail[str(rel)] = 0.3
                continue
            detail[str(rel)] = max(relation_satisfied(rel.rel_type, subj_box, tb) for tb in tgt_boxes)
        return detail, sum(detail.values()) / len(detail)

    def _resolve_target_boxes(
        self, rel: Relation, detections: dict[str, list[tuple[Box, float]]]
    ) -> list[Box]:
        names = [n.strip() for n in rel.target_name.replace(" and ", ",").split(",") if n.strip()]
        boxes: list[Box] = []
        for n in names:
            dets = detections.get(n.lower())
            if dets:
                boxes.extend(b for b, _ in dets)
                continue
            for key, dets2 in detections.items():
                if n.lower() in key or key in n.lower():
                    boxes.extend(b for b, _ in dets2)
                    break
        return boxes

    @staticmethod
    def _best_alt(obj: ObjectRef, detections: dict[str, list[tuple[Box, float]]]) -> list[tuple[Box, float]]:
        for a in obj.attributes:
            dets = detections.get(a.text.lower())
            if dets:
                return dets
        return []

    def confidence(self, candidates: list[Candidate]) -> float:
        if not candidates:
            return 0.0
        if len(candidates) == 1:
            return candidates[0].total_score
        top1 = candidates[0].total_score
        top2 = candidates[1].total_score
        margin = top1 - top2
        return top1 * 0.7 + min(margin, 0.5) * 0.6
