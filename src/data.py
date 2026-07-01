from __future__ import annotations
import os
import json
import pickle
from dataclasses import dataclass
from typing import Optional, Iterator
from PIL import Image


@dataclass
class RefSample:
    ref_id: int
    image_id: int
    image_path: str
    sentence: str
    gt_box: tuple[float, float, float, float]
    category: str
    split: str
    ann_id: int

    @property
    def word_count(self) -> int:
        return len(self.sentence.split())

    @property
    def has_relation(self) -> bool:
        rels = {
            "left", "right", "above", "below", "under", "behind",
            "front", "between", "near", "next", "beside", "on top",
            "inside", "surround",
        }
        low = self.sentence.lower()
        return any(r in low for r in rels)


class RefCocoDataset:
    def __init__(self, root: str, dataset: str, split: str, image_dir: Optional[str] = None):
        assert dataset in {"refcoco", "refcoco+", "refcocog"}, dataset
        self.root = root
        self.dataset = dataset
        self.split = split

        ds_dir = os.path.join(root, dataset)
        if image_dir is None:
            image_dir = os.path.join(root, "images", "train2014")
        self.image_dir = image_dir

        self.instances = self._load_json(os.path.join(ds_dir, "instances.json"))
        self.refs = self._load_refs(ds_dir)

        self.img_map = {img["id"]: img for img in self.instances["images"]}
        self.ann_map = {ann["id"]: ann for ann in self.instances["annotations"]}

        self.samples = self._collect()
        self._cat_map = {c["id"]: c["name"] for c in self.instances["categories"]}

    def _load_json(self, path: str) -> dict:
        with open(path, "r") as f:
            return json.load(f)

    def _load_refs(self, ds_dir: str) -> list:
        cands = [
            os.path.join(ds_dir, "refs(dataset).p"),
            os.path.join(ds_dir, "refs(coco).p"),
            os.path.join(ds_dir, f"refs({self.dataset.split('coco')[0]}).p")
            if "coco" in self.dataset else os.path.join(ds_dir, "refs.p"),
            os.path.join(ds_dir, "refs.json"),
        ]
        for c in cands:
            if os.path.exists(c):
                if c.endswith(".json"):
                    with open(c) as f:
                        return json.load(f)
                with open(c, "rb") as f:
                    return pickle.load(f)
        raise FileNotFoundError(
            f"refs file not found in {ds_dir}. Expected one of {[os.path.basename(c) for c in cands]}. "
            f"Run scripts/download_refcoco.py first."
        )

    def _collect(self) -> list[dict]:
        out = []
        for r in self.refs:
            if r["split"] != self.split:
                continue
            ann = self.ann_map.get(r["ann_id"])
            if ann is None:
                continue
            for sent in r["sentences"]:
                bx, by, bw, bh = ann["bbox"]
                gt_box = (bx, by, bx + bw, by + bh)
                out.append({
                    "ref_id": r["ref_id"],
                    "ann_id": r["ann_id"],
                    "image_id": r["image_id"],
                    "sentence": sent.get("sent", sent.get("raw", "")) if isinstance(sent, dict) else sent,
                    "gt_box": gt_box,
                    "category_id": ann["category_id"],
                    "split": r["split"],
                })
        return out

    def __len__(self) -> int:
        return len(self.samples)

    def category_name(self, cat_id: int) -> str:
        return self._cat_map.get(cat_id, "unknown")

    def get(self, idx: int) -> RefSample:
        s = self.samples[idx]
        img_info = self.img_map[s["image_id"]]
        fname = img_info["file_name"]
        img_path = os.path.join(self.image_dir, fname)
        return RefSample(
            ref_id=s["ref_id"],
            image_id=s["image_id"],
            image_path=img_path,
            sentence=s["sentence"],
            gt_box=s["gt_box"],
            category=self.category_name(s["category_id"]),
            split=s["split"],
            ann_id=s["ann_id"],
        )

    def __iter__(self) -> Iterator[RefSample]:
        for i in range(len(self)):
            yield self.get(i)


SPLITS = {
    "refcoco": ["train", "val", "testA", "testB"],
    "refcoco+": ["train", "val", "testA", "testB"],
    "refcocog": ["train", "val", "test"],
}
