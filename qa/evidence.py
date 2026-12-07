"""Per-method evidence floors for grounded answers (issue #11).

Retrieval scores are not answer-confidence probabilities, and each method uses
a different scale (keyword counts shared words, TF-IDF is a cosine in [0, 1],
mean GloVe cosines sit close to 1). One global raw-score cutoff would be
meaningless, so this module never applies one.

Instead, each method gets its own *floor*, calibrated on the development split
only (never the held-out split): the lowest score at which that method still
returned the correct passage in its top-k during the official development run.
A passage scoring below its method's floor is weaker than every correct dev hit
for that method, so it is dropped before the LLM sees it. If nothing remains,
answer_question returns insufficient_evidence without calling the provider.

The floor is a conservative filter for clearly unrelated retrievals. It does
not prove that a passage above it supports an answer; that judgement stays with
the grounded prompt and the source validation in qa.answering.

Floors live in qa/evidence_floors.json, produced by:

    python -m qa.calibrate

A method missing from that file, or with too few dev hits to calibrate, is not
gated at all (no default number is ever substituted).
"""

import json
import math
from pathlib import Path

FLOORS_PATH = Path(__file__).with_name("evidence_floors.json")


def load_floors(path=None):
    """Return {method: floor} from the calibration file, or {} if it is absent."""
    path = FLOORS_PATH if path is None else Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    floors = {}
    for method, entry in data.get("methods", {}).items():
        floor = entry.get("floor") if isinstance(entry, dict) else None
        if isinstance(floor, (int, float)) and not isinstance(floor, bool) and math.isfinite(floor):
            floors[method] = float(floor)
    return floors


def apply_floor(passages, method, floors):
    """Split passages into (kept, dropped) using only this method's floor.

    Returns all passages as kept when method is None, has no calibrated floor,
    or a passage has no numeric score (the gate cannot judge it).
    """
    floor = floors.get(method) if method is not None else None
    if floor is None:
        return list(passages), []
    kept, dropped = [], []
    for passage in passages:
        score = passage.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            kept.append(passage)
        elif score >= floor:
            kept.append(passage)
        else:
            dropped.append(passage)
    return kept, dropped
