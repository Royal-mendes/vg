from __future__ import annotations
from typing import Optional
from PIL import Image

from .config import Config
from .detect import Detector
from .geometry import Box, crop_box, iou
from .types import ConstraintGraph, ObjectRef, Candidate, RectifyAction
from .verify import Verifier

import copy

_SYNONYMS = {
    "person": ["person", "man", "woman", "people", "guy", "child", "boy", "girl"],
    "man": ["man", "person", "guy", "boy"],
    "woman": ["woman", "person", "lady", "girl"],
    "dog": ["dog", "puppy", "canine"],
    "cat": ["cat", "kitten"],
    "car": ["car", "vehicle", "automobile"],
    "cup": ["cup", "mug", "glass"],
    "bottle": ["bottle", "container"],
    "chair": ["chair", "seat"],
    "table": ["table", "desk"],
    "plate": ["plate", "dish"],
    "bird": ["bird", "sparrow"],
}


class Rectifier:
    def __init__(self, detector: Detector, verifier: Verifier, cfg: Config):
        self.detector = detector
        self.verifier = verifier
        self.cfg = cfg

    def plan_and_apply(
        self,
        image: Image.Image,
        graph: ConstraintGraph,
        detections: dict[str, list[tuple[Box, float]]],
        candidates: list[Candidate],
        step: int,
    ) -> tuple[ConstraintGraph, dict[str, list[tuple[Box, float]]], RectifyAction]:
        head = graph.head

        if not candidates:
            return self._expand_vocab(image, graph, detections)

        top = candidates[0]
        weakest = self._weakest_constraint(top)

        if step == 0:
            if top.rel_score < 0.4 and graph.head.relations:
                return self._expand_vocab(image, graph, detections)
            return self._expand_vocab(image, graph, detections)

        if step == 1:
            if top.rel_score < 0.45 and graph.head.relations:
                return self._relax(image, graph, detections, weakest)
            return self._roi_zoom(image, graph, detections, top.box)

        return self._relax(image, graph, detections, weakest)

    def _expand_vocab(
        self, image, graph, detections
    ) -> tuple[ConstraintGraph, dict, RectifyAction]:
        head = graph.head
        syns = _SYNONYMS.get(head.name, [head.name])
        new_phrases = list(dict.fromkeys([head.name] + syns))
        new_dets = self.detector.detect(image, new_phrases)
        merged = dict(detections)
        cur = list(detections.get(head.name.lower(), []))
        for p, ds in new_dets.items():
            for b, s in ds:
                if not any(iou(b, eb) > 0.5 for eb, _ in cur):
                    cur.append((b, s))
        cur.sort(key=lambda x: -x[1])
        merged[head.name.lower()] = cur
        action = RectifyAction(kind="expand_vocab",
                               detail=f"added synonyms: {syns}",
                               extra_phrases=syns)
        return graph, merged, action

    def _roi_zoom(
        self, image, graph, detections, box: Box
    ) -> tuple[ConstraintGraph, dict, RectifyAction]:
        roi = crop_box(image.size, box, pad_frac=0.6)
        rx1, ry1, rx2, ry2 = [int(round(v)) for v in roi]
        crop = image.crop((rx1, ry1, rx2, ry2))
        head = graph.head
        new_dets = self.detector.detect(crop, [head.name])
        mapped: list[tuple[Box, float]] = []
        for (b, s) in new_dets.get(head.name.lower(), []):
            bx1, by1, bx2, by2 = b
            mapped.append(((bx1 + rx1, by1 + ry1, bx2 + rx1, by2 + ry1), s))
        merged = dict(detections)
        cur = list(detections.get(head.name.lower(), []))
        for b, s in mapped:
            if not any(iou(b, eb) > 0.5 for eb, _ in cur):
                cur.append((b, s * 0.9))
        cur.sort(key=lambda x: -x[1])
        merged[head.name.lower()] = cur
        action = RectifyAction(kind="roi_zoom", detail=f"zoom @ {roi}", roi_box=roi)
        return graph, merged, action

    def _relax(
        self, image, graph, detections, weakest: str
    ) -> tuple[ConstraintGraph, dict, RectifyAction]:
        g = copy.deepcopy(graph)
        removed = False
        if weakest.startswith("rel:") and g.head.relations:
            idx = int(weakest.split(":")[1])
            if 0 <= idx < len(g.head.relations):
                g.head.relations.pop(idx)
                removed = True
        elif weakest.startswith("attr:") and g.head.attributes:
            idx = int(weakest.split(":")[1])
            if 0 <= idx < len(g.head.attributes):
                g.head.attributes.pop(idx)
                removed = True
        action = RectifyAction(kind="relax",
                               detail=f"dropped {weakest}",
                               dropped_constraint=weakest)
        if not removed:
            action.detail = "no constraint droppable"
        return g, detections, action

    @staticmethod
    def _weakest_constraint(c: Candidate) -> str:
        rel_vals = list(c.rel_detail.items())
        attr_vals = list(c.attr_detail.items())
        worst_rel = min(rel_vals, key=lambda kv: kv[1])[0] if rel_vals else None
        worst_attr = min(attr_vals, key=lambda kv: kv[1])[0] if attr_vals else None
        rel_min = min((v for _, v in rel_vals), default=1.0)
        attr_min = min((v for _, v in attr_vals), default=1.0)
        if worst_rel is not None and rel_min <= attr_min:
            idx = list(c.rel_detail.keys()).index(worst_rel)
            return f"rel:{idx}"
        if worst_attr is not None:
            idx = list(c.attr_detail.keys()).index(worst_attr)
            return f"attr:{idx}"
        return "rel:0"
