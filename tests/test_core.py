"""Pure-Python unit tests (no torch/transformers needed)."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import geometry as G
from src.parse_utils import (
    guess_head, scan_relations, extract_json, parse_response, fallback_graph, norm_rel,
)
from src.types import ConstraintGraph, ObjectRef, Attribute, Relation


def test_iou():
    assert G.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert G.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    v = G.iou((0, 0, 10, 10), (5, 5, 15, 15))
    assert 0.13 < v < 0.17, v


def test_relations():
    a = (0, 0, 10, 10)
    b = (50, 0, 60, 10)
    assert G.relation_satisfied("left_of", a, b) == 1.0
    assert G.relation_satisfied("right_of", b, a) == 1.0
    assert G.relation_satisfied("right_of", a, b) == 0.0
    c = (0, 50, 10, 60)
    assert G.relation_satisfied("above", a, c) == 1.0
    assert G.relation_satisfied("below", c, a) == 1.0


def test_between():
    t = (50, 0, 60, 10)
    b1 = (0, 0, 10, 10)
    b2 = (100, 0, 110, 10)
    assert G.is_between(t, b1, b2) is True
    assert G.is_between(b1, t, b2) is False


def test_nms():
    boxes = [(0, 0, 10, 10), (1, 1, 11, 11), (50, 50, 60, 60)]
    scores = [0.9, 0.8, 0.7]
    keep = G.nms(boxes, scores, 0.5)
    assert 0 in keep and 2 in keep and 1 not in keep


def test_guess_head():
    assert guess_head("the person wearing red") == "person"
    assert guess_head("a dog sitting") == "dog"
    assert guess_head("the left cup") == "cup"


def test_scan_relations():
    rels = scan_relations("the person on the left of the car")
    assert any(r.rel_type == "left_of" and r.target_name == "car" for r in rels)
    rels2 = scan_relations("the cup above the plate")
    assert any(r.rel_type == "above" for r in rels2)
    assert scan_relations("a red apple") == []


def test_norm_rel():
    assert norm_rel("to the left of") == "left_of"
    assert norm_rel("under") == "below"
    assert norm_rel("on-top-of") == "on"


def test_extract_json():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('text before {"a": 1} after') == {"a": 1}
    assert extract_json("not json at all") is None


def test_parse_response_full():
    raw = '{"head": {"name": "person", "attributes": ["red"], "relations": [{"type": "left_of", "target": "car"}]}, "others": [{"name": "car", "attributes": [], "relations": []}]}'
    g = parse_response(raw, "the person wearing red on the left of the car")
    assert g.head.name == "person"
    assert g.head.attributes[0].text == "red"
    assert g.head.relations[0].rel_type == "left_of"
    assert g.others[0].name == "car"


def test_parse_response_fallback():
    g = parse_response("garbage output", "the dog on the left of the cat")
    assert g.head.name == "dog"
    assert any(r.rel_type == "left_of" for r in g.head.relations)


def test_fallback_graph():
    g = fallback_graph("the cup above the plate")
    assert g.head.name == "cup"
    assert any(o.name == "plate" for o in g.others)


def test_graph_find():
    g = ConstraintGraph(
        sentence="x",
        head=ObjectRef(name="person", is_head=True),
        others=[ObjectRef(name="car")],
    )
    assert g.find("car") is not None
    assert g.find("person") is not None
    assert g.find("dog") is None
    assert len(g.all_objects) == 2


def test_candidate_scoring():
    from src.types import Candidate
    c = Candidate(box=(0, 0, 1, 1), label="x", object_ref=ObjectRef(name="x"))
    c.attr_score = 0.8
    c.rel_score = 0.4
    c.update_total(0.5, 0.5)
    assert abs(c.total_score - 0.6) < 1e-6


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{passed}/{len(fns)} tests passed")
    sys.exit(0 if passed == len(fns) else 1)
