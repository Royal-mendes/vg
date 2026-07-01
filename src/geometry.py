from __future__ import annotations
from typing import Iterable

Box = tuple[float, float, float, float]


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def center(box: Box) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def area(box: Box) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def width(box: Box) -> float:
    return max(0.0, box[2] - box[0])


def height(box: Box) -> float:
    return max(0.0, box[3] - box[1])


def contains(outer: Box, inner: Box, thresh: float = 0.6) -> bool:
    return iou(outer, inner) / max(area(inner), 1e-6) >= thresh


def horizontal_relation(a: Box, b: Box, margin_frac: float = 0.15) -> str:
    ax, _ = center(a)
    bx, by = center(b)
    ref = width(b) * margin_frac + 1e-6
    if ax < bx - ref:
        return "left_of"
    if ax > bx + ref:
        return "right_of"
    return "aligned_x"


def vertical_relation(a: Box, b: Box, margin_frac: float = 0.15) -> str:
    _, ay = center(a)
    _, by = center(b)
    ref = height(b) * margin_frac + 1e-6
    if ay < by - ref:
        return "above"
    if ay > by + ref:
        return "below"
    return "aligned_y"


def is_between(target: Box, b1: Box, b2: Box) -> bool:
    tx, _ = center(target)
    b1x, _ = center(b1)
    b2x, _ = center(b2)
    x_separated = (b1x < tx < b2x) or (b2x < tx < b1x)
    _, ty = center(target)
    _, b1y = center(b1)
    _, b2y = center(b2)
    y_separated = (b1y < ty < b2y) or (b2y < ty < b1y)
    return x_separated or y_separated


_REL_OPP = {
    "left_of": "right_of", "right_of": "left_of",
    "above": "below", "below": "above",
}


def relation_satisfied(rel_type: str, subj: Box, obj: Box) -> float:
    if rel_type in ("left_of", "right_of"):
        h = horizontal_relation(subj, obj)
        if h == rel_type:
            return 1.0
        if h == "aligned_x":
            return 0.5
        return 0.0
    if rel_type in ("above", "below"):
        v = vertical_relation(subj, obj)
        if v == rel_type:
            return 1.0
        if v == "aligned_y":
            return 0.5
        return 0.0
    if rel_type in ("inside", "in"):
        return 1.0 if contains(obj, subj) else 0.0
    if rel_type in ("on",):
        v = vertical_relation(subj, obj)
        on_top = v == "above"
        touching = abs(center(subj)[1] - center(obj)[1]) <= height(obj)
        return 1.0 if (on_top and touching) else 0.3
    if rel_type in ("next_to", "near", "beside"):
        cx1, cy1 = center(subj)
        cx2, cy2 = center(obj)
        dist = ((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) ** 0.5
        scale = (width(obj) + height(obj)) / 2.0 + 1e-6
        return 1.0 if dist < 2.5 * scale else 0.0
    return 0.5


def nms(boxes: list[Box], scores: list[float], iou_thresh: float = 0.5) -> list[int]:
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep: list[int] = []
    while order:
        i = order.pop(0)
        keep.append(i)
        order = [j for j in order if iou(boxes[i], boxes[j]) < iou_thresh]
    return keep


def crop_box(image_size: tuple[int, int], box: Box, pad_frac: float = 0.1) -> Box:
    w, h = image_size
    x1, y1, x2, y2 = box
    bw, bh = (x2 - x1), (y2 - y1)
    px, py = bw * pad_frac, bh * pad_frac
    return (
        max(0.0, x1 - px),
        max(0.0, y1 - py),
        min(float(w), x2 + px),
        min(float(h), y2 + py),
    )
