from __future__ import annotations
import json
import os
from dataclasses import dataclass, asdict
from typing import Callable, Optional
from collections import defaultdict
from PIL import Image
from tqdm import tqdm

from .data import RefCocoDataset
from .geometry import iou, Box


@dataclass
class SampleResult:
    ref_id: int
    sentence: str
    pred_box: tuple
    gt_box: tuple
    iou: float
    correct: bool
    word_count: int
    has_relation: bool
    n_rectify: int
    success: bool
    meta: dict


def evaluate(
    predictor: Callable[[Image.Image, str], tuple[Box, dict]],
    dataset: RefCocoDataset,
    limit: Optional[int] = None,
    desc: str = "eval",
) -> dict:
    n = len(dataset) if limit is None else min(limit, len(dataset))
    results: list[SampleResult] = []
    for i in tqdm(range(n), desc=desc):
        s = dataset.get(i)
        try:
            img = Image.open(s.image_path).convert("RGB")
        except Exception as e:
            results.append(SampleResult(
                s.ref_id, s.sentence, (0, 0, 0, 0), s.gt_box, 0.0, False,
                s.word_count, s.has_relation, 0, False, {"error": str(e)}))
            continue
        try:
            pred_box, meta = predictor(img, s.sentence)
        except Exception as e:
            results.append(SampleResult(
                s.ref_id, s.sentence, (0, 0, 0, 0), s.gt_box, 0.0, False,
                s.word_count, s.has_relation, 0, False, {"error": str(e)}))
            continue
        v = iou(pred_box, s.gt_box)
        results.append(SampleResult(
            s.ref_id, s.sentence, tuple(pred_box), s.gt_box, v, v >= 0.5,
            s.word_count, s.has_relation,
            int(meta.get("n_rectify", 0)), bool(meta.get("success", True)),
            meta))

    return summarize(results)


def summarize(results: list[SampleResult]) -> dict:
    def acc(sub: list[SampleResult]) -> float:
        return sum(1 for r in sub if r.correct) / max(1, len(sub))

    def mean_iou(sub: list[SampleResult]) -> float:
        return sum(r.iou for r in sub) / max(1, len(sub))

    by_rel = {"with_relation": [r for r in results if r.has_relation],
              "no_relation": [r for r in results if not r.has_relation]}
    by_len = {"short(<=4)": [r for r in results if r.word_count <= 4],
              "long(>4)": [r for r in results if r.word_count > 4]}
    by_len3 = {
        "<=3": [r for r in results if r.word_count <= 3],
        "4-6": [r for r in results if 4 <= r.word_count <= 6],
        ">=7": [r for r in results if r.word_count >= 7],
    }
    by_rectify = {f"rectify={k}": [r for r in results if r.n_rectify == k]
                  for k in sorted({r.n_rectify for r in results})}

    stats = {
        "n": len(results),
        "accuracy@0.5": acc(results),
        "mean_iou": mean_iou(results),
        "stratified": {
            "by_relation": {k: {"n": len(v), "acc": acc(v), "miou": mean_iou(v)}
                            for k, v in by_rel.items()},
            "by_length": {k: {"n": len(v), "acc": acc(v), "miou": mean_iou(v)}
                          for k, v in by_len.items()},
            "by_length3": {k: {"n": len(v), "acc": acc(v), "miou": mean_iou(v)}
                           for k, v in by_len3.items()},
            "by_rectify_steps": {k: {"n": len(v), "acc": acc(v), "miou": mean_iou(v)}
                                 for k, v in by_rectify.items()},
        },
        "fallback_rate": sum(1 for r in results if not r.success) / max(1, len(results)),
    }
    return stats


def dump_predictions(results_path: str, stats: dict, tag: str) -> None:
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    out = {"tag": tag, "stats": stats}
    with open(results_path, "w") as f:
        json.dump(out, f, indent=2)


def print_stats(tag: str, stats: dict) -> None:
    print(f"\n===== {tag} =====")
    print(f"N={stats['n']}  Acc@0.5={stats['accuracy@0.5']:.4f}  mIoU={stats['mean_iou']:.4f}  "
          f"fallback={stats['fallback_rate']:.4f}")
    for grp, d in stats["stratified"].items():
        print(f"  [{grp}]")
        for k, v in d.items():
            print(f"    {k:<16} n={v['n']:<6} acc={v['acc']:.4f}  miou={v['miou']:.4f}")
