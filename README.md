# DeRecG — Decompose–Verify–Rectify Agentic Visual Grounding

Training-free agentic visual grounding for complex referring expressions, designed
to run on a **single RTX 4090 (24 GB)**. An LLM/VLM agent decomposes a referring
expression into a constraint graph, calls an open-vocabulary detector as a tool,
scores candidates with a hybrid **VLM attribute + geometric relation** verifier,
and self-rectifies via replanning when confidence is low.

Target venue: MDPI *Technologies*, Special Issue **Advanced Technologies in
Computer Vision and Applications**.

## Pipeline

```
sentence ─▶ Decompose(Qwen2-VL) ─▶ constraint graph {head, attrs, relations}
                │
                ▼
        Candidate Gen (Grounding DINO) ─▶ top-m boxes per noun
                │
                ▼
        Verify: attribute(VLM yes/no) + relation(box geometry) ─▶ ranked
                │
           conf ≥ τ? ──yes──▶ output box
                │ no
                ▼
        Rectify: expand vocab / ROI zoom / relax weakest constraint (≤K steps)
```

## Setup

```bash
pip install -r requirements.txt
# optional, for faster attention:
pip install flash-attn --no-build-isolation
```

Models auto-download from HuggingFace on first run:
- `Qwen/Qwen2-VL-2B-Instruct` (main VLM; Decompose + Verify)
- `IDEA-Research/grounding-dino-tiny` (open-vocabulary detector)
- `Qwen/Qwen2-VL-7B-Instruct` (only for the 2B-vs-7B ablation)

## Data

```bash
python scripts/download_refcoco.py --root ./data
```

Produces:
```
data/images/train2014/          # shared COCO images (~13 GB)
data/refcoco/instances.json
data/refcoco/refs(dataset).p
data/refcoco+/
data/refcocog/
```

If the mirror is down, download `refcoco.zip / refcoco+.zip / refcocog.zip` from
http://web.eecs.umich.edu/~pliang/data/processed/ and `train2014.zip` from
http://images.cocodataset.org/zips/train2014.zip manually.

## Quick run

DeRecG full on RefCOCO val (debug with `--limit 100`):
```bash
python scripts/run_deprecg.py --root ./data --dataset refcoco --split val
```

Baselines:
```bash
python scripts/run_baseline.py --root ./data --dataset refcoco --split val --baseline grounding_dino
python scripts/run_baseline.py --root ./data --dataset refcoco --split val --baseline qwen_vl
```

All ablations on one split (models load once, reused):
```bash
python scripts/run_ablation.py --root ./data --dataset refcoco --split val
```

Run the 7B comparison alone:
```bash
python scripts/run_deprecg.py --root ./data --dataset refcoco --split val --use_7b
```

## Full experiment sweep (matches paper tables)

```bash
# main results — all datasets / splits
for ds in refcoco refcoco+ refcocog; do
  for sp in val testA testB test; do
    python scripts/run_deprecg.py --root ./data --dataset $ds --split $sp
  done
done
# baselines
for ds in refcoco refcoco+ refcocog; do
  python scripts/run_baseline.py --root ./data --dataset $ds --split val --baseline grounding_dino
  python scripts/run_baseline.py --root ./data --dataset $ds --split val --baseline qwen_vl
done
# ablations (on refcoco val is enough; add refcocog for hard-case evidence)
python scripts/run_ablation.py --root ./data --dataset refcoco --split val
python scripts/run_ablation.py --root ./data --dataset refcocog --split val
```

Results are written to `results/*.json` with overall Acc@0.5 IoU, mean IoU,
fallback rate, and stratified breakdowns (by relation presence, by sentence
length, by rectify-step count).

## Project structure

```
src/
  config.py        Config dataclass + ablation flags + tag()
  types.py         ConstraintGraph / ObjectRef / Candidate / GroundingResult
  geometry.py      IoU, NMS, spatial-relation scoring, box utils
  parse_utils.py   pure-Python expression parser (no torch dep; unit-tested)
  vlm.py           Qwen2-VL client (chat / yes_no)
  decompose.py     VLM few-shot decomposer → constraint graph
  detect.py        Grounding DINO candidate generator (multi-phrase, NMS, top-k)
  verify.py        hybrid verifier: VLM attribute + geometric relation scoring
  rectify.py       replanning: vocab expansion / ROI zoom / constraint relaxation
  agent.py         GroundingAgent: Decompose→Verify→Rectify loop + fallback
  data.py          RefCOCO/+g loader
  eval.py          Acc@0.5 IoU + difficulty stratification
scripts/
  download_refcoco.py
  run_deprecg.py   main run (full or single ablation)
  run_baseline.py  Grounding DINO / Qwen2-VL zero-shot baselines
  run_ablation.py  all ablations, shared models
tests/
  test_core.py     pure-Python unit tests (geometry + parser): python tests/test_core.py
```

## Config knobs (src/config.py)

| flag | meaning |
|---|---|
| `confidence_tau` | rectify triggers when top-1 confidence < τ (default 0.55) |
| `max_rectify_steps` | K (default 2) |
| `w_attr` / `w_rel` | attribute / relation weights in total score |
| `use_decompose` / `use_rectify` / `use_geometry` | ablation switches |
| `use_7b` | swap 2B → 7B main VLM (ablation) |
| `box_threshold` / `text_threshold` | Grounding DINO thresholds |
| `topk_per_phrase` | candidates kept per noun |

## 4090 notes

- 2B + Grounding DINO co-resident ≈ 9–10 GB; 7B ≈ 15 GB. Both fit in 24 GB.
- bf16 + flash-attention-2 auto-enabled when available.
- Attribute VLM queries are cached per (box, attribute) to avoid recomputation
  across rectify iterations.
- For fastest iteration use `--limit 200` on val, then full runs overnight.

## Tests

```bash
python tests/test_core.py   # 13/13 pure-Python tests, no GPU needed
```