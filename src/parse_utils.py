from __future__ import annotations
import json
import re
from typing import Optional

from .types import ConstraintGraph, ObjectRef, Attribute, Relation


FEWSHOT = [
    (
        "the person wearing red on the left of the car",
        {
            "head": {"name": "person", "attributes": ["red"],
                     "relations": [{"type": "left_of", "target": "car"}]},
            "others": [{"name": "car", "attributes": [], "relations": []}],
        },
    ),
    (
        "a dog sitting between the sofa and the table",
        {
            "head": {"name": "dog", "attributes": ["sitting"],
                     "relations": [{"type": "between", "target": "sofa and table"}]},
            "others": [
                {"name": "sofa", "attributes": [], "relations": []},
                {"name": "table", "attributes": [], "relations": []},
            ],
        },
    ),
    (
        "the left cup",
        {
            "head": {"name": "cup", "attributes": [], "relations": []},
            "others": [],
        },
    ),
]

_REL_PATTERNS = [
    (r"\bleft of\b|\bon the left of\b|\bto the left of\b", "left_of"),
    (r"\bright of\b|\bon the right of\b|\bto the right of\b", "right_of"),
    (r"\babove\b|\bon top of\b", "above"),
    (r"\bbelow\b|\bunder\b|\bbeneath\b", "below"),
    (r"\bbetween\b", "between"),
    (r"\binside\b", "inside"),
    (r"\bnext to\b|\bbeside\b", "next_to"),
    (r"\bnear\b|\bclose to\b", "near"),
]

_STOP = {
    "the", "a", "an", "this", "that", "these", "those", "of", "on", "in",
    "to", "left", "right", "above", "below", "under", "near", "next",
    "between", "and", "wearing", "with", "who", "is", "are", "sitting",
    "standing", "holding", "there", "front", "behind", "beside", "top",
}


def norm_rel(t: str) -> str:
    t = t.strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "to_the_left_of": "left_of", "left": "left_of", "on_the_left_of": "left_of",
        "to_the_right_of": "right_of", "right": "right_of", "on_the_right_of": "right_of",
        "on_top_of": "on", "on_top": "on", "under": "below", "beneath": "below",
        "in_front_of": "near", "behind": "near", "beside": "next_to",
        "inside_of": "inside", "in": "inside",
    }
    return mapping.get(t, t)


def guess_head(sentence: str) -> str:
    s = sentence.lower()
    cut = len(s)
    spaced = " " + s + " "
    for pat, _ in _REL_PATTERNS:
        m = re.search(pat, spaced)
        if m:
            cut = min(cut, m.start())
    pre = s[:cut]
    words = re.findall(r"[a-zA-Z]+", pre)
    cand = [w for w in words if w not in _STOP]
    if cand:
        return cand[0]
    words = re.findall(r"[a-zA-Z]+", s)
    cand = [w for w in words if w not in _STOP]
    return cand[0] if cand else (words[-1] if words else "object")


def scan_relations(sentence: str) -> list[Relation]:
    s = " " + sentence.lower() + " "
    found = []
    for pat, rtype in _REL_PATTERNS:
        if re.search(pat, s):
            tail = re.split(pat, s, maxsplit=1)[-1]
            tgt = re.findall(r"[a-zA-Z]+", tail)
            tgt = [w for w in tgt if w not in {"the", "a", "an", "of", "and", "this", "that"}]
            target = tgt[0] if tgt else ""
            found.append(Relation(rel_type=rtype, target_name=target))
    return found


def extract_json(text: str) -> Optional[dict]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return None


def parse_obj(d: dict, is_head: bool = False) -> ObjectRef:
    name = str(d.get("name", "")).strip().lower()
    attrs = [Attribute(text=str(a).strip().lower()) for a in d.get("attributes", []) if str(a).strip()]
    rels = []
    for r in d.get("relations", []):
        rtype = norm_rel(str(r.get("type", "")).strip())
        tgt = str(r.get("target", "")).strip().lower()
        if rtype and tgt:
            rels.append(Relation(rel_type=rtype, target_name=tgt))
    return ObjectRef(name=name, attributes=attrs, relations=rels, is_head=is_head)


def parse_response(raw: str, sentence: str) -> ConstraintGraph:
    obj = extract_json(raw)
    if obj is None:
        return fallback_graph(sentence)
    try:
        head = parse_obj(obj.get("head", {"name": guess_head(sentence)}), is_head=True)
        others = [parse_obj(o) for o in obj.get("others", [])]
        if not head.name:
            head.name = guess_head(sentence)
        return ConstraintGraph(sentence=sentence, head=head, others=others)
    except Exception:
        return fallback_graph(sentence)


def fallback_graph(sentence: str) -> ConstraintGraph:
    head_name = guess_head(sentence)
    rels = scan_relations(sentence)
    others = [ObjectRef(name=r.target_name) for r in rels if r.target_name]
    return ConstraintGraph(
        sentence=sentence,
        head=ObjectRef(name=head_name, is_head=True, relations=rels),
        others=others,
    )
