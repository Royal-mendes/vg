#!/usr/bin/env python3
"""Baselines: (1) Grounding DINO top-1, (2) Qwen2-VL zero-shot bbox."""
from __future__ import annotations
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image
from src.config import Config
from src.detect import Detector
from src.vlm import VLMClient
from src.data import RefCocoDataset
from src.eval import evaluate, dump_predictions, print_stats


def grounding_dino_baseline(cfg: Config):
    det = Detector(cfg)

    def predictor(img: Image.Image, sentence: str):
        dets = det.detect(img, [sentence])
        boxes = dets.get(sentence.lower().strip(". "), [])
        if not boxes:
            dets = det.detect(img, _extract_noun(sentence))
            for k, v in dets.items():
                if v:
                    boxes = v
                    break
        if boxes:
            b, s = boxes[0]
            return b, {"score": s, "n_rectify": 0, "success": True}
        W, H = img.size
        return (0.0, 0.0, float(W), float(H)), {"score": 0.0, "n_rectify": 0, "success": False}
    return predictor


def qwen_vl_zeroshot_baseline(cfg: Config):
    vlm = VLMClient(cfg.active_vlm_model, cfg.device, cfg.torch_dtype)

    def predictor(img: Image.Image, sentence: str):
        W, H = img.size
        prompt = (
            f"Locate the object described by: \"{sentence}\". "
            "Output ONLY the bounding box as four normalized numbers in [0,1] "
            "in the format <x1> <y1> <x2> <y2>. Do not output anything else."
        )
        resp = vlm.chat(prompt, image=img, max_new_tokens=32)
        nums = [float(x) for x in re.findall(r"0?\.\d+|\d+\.?\d*", resp)]
        if len(nums) >= 4:
            x1, y1, x2, y2 = nums[:4]
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)
            box = (x1 * W, y1 * H, x2 * W, y2 * H)
            return box, {"score": 0.0, "n_rectify": 0, "success": True, "raw": resp}
        W, H = img.size
        return (0.0, 0.0, float(W), float(H)), {"score": 0.0, "n_rectify": 0,
                                                 "success": False, "raw": resp}
    return predictor


def _extract_noun(sentence: str) -> list[str]:
    from src.decompose import _guess_head
    return [_guess_head(sentence)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", default="refcoco")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--image_dir", default=None)
    ap.add_argument("--baseline", required=True, choices=["grounding_dino", "qwen_vl"])
    ap.add_argument("--use_7b", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    cfg = Config.from_args(use_7b=args.use_7b)
    if args.baseline == "qwen_vl" and not args.use_7b:
        cfg = Config.from_args(use_7b=False)

    tag = f"{args.baseline}_{args.dataset}_{args.split}"
    ds = RefCocoDataset(args.root, args.dataset, args.split, args.image_dir)
    print(f"[data] {len(ds)} samples  baseline={args.baseline}", flush=True)

    if args.baseline == "grounding_dino":
        predictor = grounding_dino_baseline(cfg)
    else:
        predictor = qwen_vl_zeroshot_baseline(cfg)

    stats = evaluate(predictor, ds, limit=args.limit, desc=tag)
    print_stats(tag, stats)
    dump_predictions(os.path.join(args.out, f"{tag}.json"), stats, tag)


if __name__ == "__main__":
    main()
