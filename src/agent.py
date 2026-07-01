from __future__ import annotations
from typing import Optional
from PIL import Image

from .config import Config
from .vlm import VLMClient
from .detect import Detector
from .decompose import Decomposer, _guess_head, _scan_relations
from .verify import Verifier
from .rectify import Rectifier
from .types import (
    ConstraintGraph, ObjectRef, Candidate, GroundingResult, RectifyAction,
)


class GroundingAgent:
    def __init__(self, cfg: Optional[Config] = None,
                 vlm: Optional[VLMClient] = None,
                 detector: Optional[Detector] = None):
        self.cfg = cfg or Config()
        self.vlm = vlm or VLMClient(self.cfg.active_vlm_model, self.cfg.device, self.cfg.torch_dtype)
        self.detector = detector or Detector(self.cfg)
        self.decomposer = Decomposer(self.vlm)
        self.verifier = Verifier(self.vlm, self.cfg)
        self.rectifier = Rectifier(self.detector, self.verifier, self.cfg)

    def ground(self, image: Image.Image, sentence: str) -> GroundingResult:
        cfg = self.cfg
        trace: list[dict] = []

        graph = self._build_graph(sentence)
        trace.append({"phase": "decompose", "head": graph.head.name,
                      "n_attrs": len(graph.head.attributes),
                      "n_rels": len(graph.head.relations)})

        detections = self._detect_all(image, graph)
        trace.append({"phase": "detect",
                      "n_head": len(detections.get(graph.head.name.lower(), []))})

        candidates = self.verifier.verify(image, graph, detections)
        conf = self.verifier.confidence(candidates)
        trace.append({"phase": "verify", "top_score": conf,
                      "n_cand": len(candidates)})

        steps = 0
        while (cfg.use_rectify and conf < cfg.confidence_tau
               and steps < cfg.max_rectify_steps and candidates):
            if cfg.early_stop_on_easy and conf >= cfg.confidence_tau + 0.2:
                break
            new_graph, new_dets, action = self.rectifier.plan_and_apply(
                image, graph, detections, candidates, steps)
            graph = new_graph
            if action.kind == "expand_vocab" or action.kind == "roi_zoom":
                detections = new_dets
            candidates = self.verifier.verify(image, graph, detections)
            conf = self.verifier.confidence(candidates)
            steps += 1
            trace.append({"phase": f"rectify_{steps}", "action": action.kind,
                          "detail": action.detail, "top_score": conf})

        if candidates:
            best = candidates[0]
            return GroundingResult(
                box=best.box, score=conf, graph=graph, candidates=candidates,
                n_rectify_steps=steps, trace=trace, success=True,
            )
        return self._fallback_baseline(image, sentence, graph, trace)

    def _build_graph(self, sentence: str) -> ConstraintGraph:
        if self.cfg.use_decompose:
            try:
                g = self.decomposer.decompose(sentence)
                if g.head.name:
                    return g
            except Exception:
                pass
        head_name = _guess_head(sentence)
        rels = _scan_relations(sentence)
        others = [ObjectRef(name=r.target_name) for r in rels if r.target_name]
        return ConstraintGraph(
            sentence=sentence,
            head=ObjectRef(name=head_name, is_head=True, relations=rels),
            others=others,
        )

    def _detect_all(self, image: Image.Image, graph: ConstraintGraph) -> dict:
        names = [o.name for o in graph.all_objects if o.name]
        names = list(dict.fromkeys(names))
        dets = self.detector.detect(image, names)
        return {k.lower(): v for k, v in dets.items()}

    def _fallback_baseline(self, image, sentence, graph, trace) -> GroundingResult:
        dets = self.detector.detect(image, [graph.head.name or "object"])
        boxes = dets.get((graph.head.name or "object").lower(), [])
        if boxes:
            box, s = boxes[0]
            trace.append({"phase": "fallback_detector", "score": s})
            return GroundingResult(box=box, score=s, graph=graph, candidates=[],
                                   n_rectify_steps=0, trace=trace,
                                   success=False, fallback="detector_top1")
        W, H = image.size
        trace.append({"phase": "fallback_full_image"})
        return GroundingResult(box=(0.0, 0.0, float(W), float(H)), score=0.0,
                               graph=graph, candidates=[], n_rectify_steps=0,
                               trace=trace, success=False, fallback="full_image")
