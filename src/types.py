from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Attribute:
    text: str
    modality: str = "visual"


@dataclass
class Relation:
    rel_type: str
    target_name: str

    @property
    def is_spatial(self) -> bool:
        return self.rel_type in {
            "left_of", "right_of", "above", "below",
            "between", "inside", "on", "next_to", "near",
        }


@dataclass
class ObjectRef:
    name: str
    attributes: list[Attribute] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    is_head: bool = False

    @property
    def constraint_count(self) -> int:
        return len(self.attributes) + len(self.relations)


@dataclass
class ConstraintGraph:
    sentence: str
    head: ObjectRef
    others: list[ObjectRef] = field(default_factory=list)

    @property
    def all_objects(self) -> list[ObjectRef]:
        return [self.head] + self.others

    def find(self, name: str) -> ObjectRef | None:
        name_l = name.lower().strip()
        for o in self.all_objects:
            if o.name.lower().strip() == name_l:
                return o
        for o in self.all_objects:
            if name_l in o.name.lower() or o.name.lower() in name_l:
                return o
        return None


@dataclass
class Candidate:
    box: tuple[float, float, float, float]
    label: str
    object_ref: ObjectRef
    det_score: float = 0.0
    attr_score: float = 0.0
    rel_score: float = 0.0
    total_score: float = 0.0
    attr_detail: dict[str, float] = field(default_factory=dict)
    rel_detail: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def update_total(self, w_attr: float, w_rel: float) -> None:
        self.total_score = (
            w_attr * self.attr_score + w_rel * self.rel_score
        )


@dataclass
class GroundingResult:
    box: tuple[float, float, float, float]
    score: float
    graph: ConstraintGraph
    candidates: list[Candidate]
    n_rectify_steps: int = 0
    trace: list[dict[str, Any]] = field(default_factory=list)
    success: bool = True
    fallback: str = ""


@dataclass
class RectifyAction:
    kind: str
    detail: str = ""
    dropped_constraint: str = ""
    roi_box: tuple[float, float, float, float] | None = None
    extra_phrases: list[str] = field(default_factory=list)
