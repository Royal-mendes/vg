from __future__ import annotations

from .types import ConstraintGraph
from .vlm import VLMClient
from .parse_utils import (
    FEWSHOT, guess_head, scan_relations, fallback_graph, parse_response,
)
import json

SYSTEM = (
    "You are a precise language parser for visual referring expressions. "
    "Given a referring expression that describes ONE target object, decompose it "
    "into a constraint graph in strict JSON. The 'head' is the target object to "
    "localize. 'attributes' are visual properties of that object (color, size, "
    "clothing, state). 'relations' are spatial relations linking the head to "
    "other referenced objects; each relation has a type in "
    "{left_of,right_of,above,below,between,inside,on,next_to,near} and a 'target' "
    "object name. Put all OTHER referenced objects (relation targets) in 'others', "
    "each with their own attributes/relations (usually empty). Output ONLY JSON."
)


class Decomposer:
    def __init__(self, vlm: VLMClient):
        self.vlm = vlm

    def decompose(self, sentence: str) -> ConstraintGraph:
        prompt = self._build_prompt(sentence)
        raw = self.vlm.chat(prompt, image=None, max_new_tokens=384)
        return parse_response(raw, sentence)

    def _build_prompt(self, sentence: str) -> str:
        examples = []
        for s, o in FEWSHOT:
            examples.append(f"Expression: {s}\nJSON: {json.dumps(o)}")
        ex = "\n\n".join(examples)
        return f"{SYSTEM}\n\nExamples:\n{ex}\n\nExpression: {sentence}\nJSON:"


_guess_head = guess_head
_scan_relations = scan_relations
