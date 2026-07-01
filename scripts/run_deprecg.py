#!/usr/bin/env python3
"""Run DeRecG (full or ablated) on a RefCOCO split."""
from __future__ import annotations
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image
from src.config import Config
from src.agent import GroundingAgent
from src.data import RefCocoDataset
from src.eval import evaluate, dump_predictions, print_stats


def build_cfg(args) -> Config:
    return Config.from_args(
        use_7b=args.use_7b,
        use_decompose=not args.no_decompose,
        use_rectify=not args.no_rectify,
        use_geometry=not args.no_geom,
        max_rectify_steps=args.max_rectify,
        confidence_tau=args.tau,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", default="refcoco", choices=["refcoco", "refcoco+", "refcocog"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--image_dir", default=None)
    ap.add_argument("--use_7b", action="store_true")
    ap.add_argument("--no_decompose", action="store_true")
    ap.add_argument("--no_rectify", action="store_true")
    ap.add_argument("--no_geom", action="store_true")
    ap.add_argument("--max_rectify", type=int, default=2)
    ap.add_argument("--tau", type=float, default=0.55)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    cfg = build_cfg(args)
    tag = f"deprecg_{args.dataset}_{args.split}_{cfg.tag()}"
    print(f"[cfg] vlm={cfg.active_vlm_model}  tag={tag}", flush=True)

    ds = RefCocoDataset(args.root, args.dataset, args.split, args.image_dir)
    print(f"[data] {args.dataset}/{args.split}: {len(ds)} samples", flush=True)

    agent = GroundingAgent(cfg)

    def predictor(img: Image.Image, sentence: str):
        res = agent.ground(img, sentence)
        return res.box, {"score": res.score, "n_rectify": res.n_rectify_steps,
                         "success": res.success,
                         "fallback": res.fallback,
                         "head": res.graph.head.name}

    stats = evaluate(predictor, ds, limit=args.limit, desc=tag)
    print_stats(tag, stats)
    dump_predictions(os.path.join(args.out, f"{tag}.json"), stats, tag)


if __name__ == "__main__":
    main()
