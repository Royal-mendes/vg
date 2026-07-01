#!/usr/bin/env python3
"""Run all ablations on one split. Models load once, reused across ablations."""
from __future__ import annotations
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image
from src.config import Config
from src.vlm import VLMClient
from src.detect import Detector
from src.agent import GroundingAgent
from src.data import RefCocoDataset
from src.eval import evaluate, dump_predictions, print_stats

ABLATIONS = [
    ("full", {}),
    ("noDecomp", {"use_decompose": False}),
    ("noRect", {"use_rectify": False}),
    ("noGeom", {"use_geometry": False}),
    ("K0", {"max_rectify_steps": 0}),
    ("K1", {"max_rectify_steps": 1}),
    ("K3", {"max_rectify_steps": 3}),
    ("7B", {"use_7b": True}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", default="refcoco")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--image_dir", default=None)
    ap.add_argument("--tau", type=float, default=0.55)
    ap.add_argument("--only", nargs="+", default=None, help="subset of ablation tags")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    ds = RefCocoDataset(args.root, args.dataset, args.split, args.image_dir)
    print(f"[data] {args.dataset}/{args.split}: {len(ds)} samples", flush=True)

    base = Config.from_args(confidence_tau=args.tau)
    print("[load] Qwen2-VL-2B + Grounding DINO (shared across ablations)", flush=True)
    vlm2b = VLMClient(base.vlm_model, base.device, base.torch_dtype)
    det = Detector(base)
    vlm7b = None
    if "7B" in ([a[0] for a in ABLATIONS] if not args.only else args.only):
        print("[load] Qwen2-VL-7B (for 7B ablation)", flush=True)
        vlm7b = VLMClient(base.vlm_7b_model, base.device, base.torch_dtype)

    all_stats = {}
    for name, flags in ABLATIONS:
        if args.only and name not in args.only:
            continue
        cfg = base.ablate(**flags)
        vlm = vlm7b if flags.get("use_7b") else vlm2b
        agent = GroundingAgent(cfg, vlm=vlm, detector=det)
        tag = f"ablation_{args.dataset}_{args.split}_{name}"

        def predictor(img: Image.Image, sentence: str, _a=agent):
            res = _a.ground(img, sentence)
            return res.box, {"score": res.score, "n_rectify": res.n_rectify_steps,
                             "success": res.success, "fallback": res.fallback,
                             "head": res.graph.head.name}

        stats = evaluate(predictor, ds, limit=args.limit, desc=tag)
        print_stats(tag, stats)
        dump_predictions(os.path.join(args.out, f"{tag}.json"), stats, tag)
        all_stats[name] = stats

    summary = {k: {"acc": v["accuracy@0.5"], "miou": v["mean_iou"], "n": v["n"]}
               for k, v in all_stats.items()}
    dump_predictions(os.path.join(args.out, f"ablation_summary_{args.dataset}_{args.split}.json"),
                     summary, "ablation_summary")
    print("\n===== ABLATION SUMMARY =====")
    print(f"{'variant':<10} {'acc':>8} {'miou':>8}")
    for k, v in summary.items():
        print(f"{k:<10} {v['acc']:>8.4f} {v['miou']:>8.4f}")


if __name__ == "__main__":
    main()
