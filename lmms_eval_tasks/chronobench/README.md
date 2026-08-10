# ChronoBench

Long-term temporal understanding in remote sensing, over sequences of 4–19
high-resolution NAIP frames spanning roughly two decades.

- **Paper:** [GeoChrono: Benchmarking and Rethinking Long-Term Temporal Understanding in Remote Sensing](https://arxiv.org/abs/2607.15768) (ACM MM 2026)
- **Annotations:** [🤗 Davidup1/GeoChrono-Data](https://huggingface.co/datasets/Davidup1/GeoChrono-Data)
- **Imagery:** [DVL-Suite](https://github.com/weihao1115/dynamicvl) — see below, this is a prerequisite
- **Reference harness:** [IntelliSensing/GeoChrono](https://github.com/IntelliSensing/GeoChrono)

17,689 QA pairs over 3,469 images from 500 regions across 39 U.S. cities,
organised as a four-level cognitive hierarchy of 12 sub-tasks in 19 task files.

## Setup

The annotations download automatically. **The imagery does not** — it belongs to
DVL-Suite and is not redistributed, so it has to be fetched separately:

```bash
# 1. Get the DVL-Suite *test* split (~14.6 GB, 3,469 GeoTIFFs)
#    https://github.com/weihao1115/dynamicvl

# 2. Arrange it so paths resolve as $CHRONOBENCH_IMAGE_ROOT/images/<city>/<tile_id>/<name>.tif
export CHRONOBENCH_IMAGE_ROOT=/path/to/ChronoBench
```

If the variable is unset or a frame is missing, the task fails immediately with a
message pointing back here rather than scoring a partial run.

## Running

```bash
# The whole benchmark
python -m lmms_eval --model qwen3_vl --model_args pretrained=Qwen/Qwen3-VL-8B-Instruct \
  --tasks chronobench --batch_size 1 --log_samples --output_path ./logs

# One competency level, or a single sub-task
python -m lmms_eval --model qwen3_vl --model_args pretrained=... --tasks chronobench_l2
python -m lmms_eval --model qwen3_vl --model_args pretrained=... --tasks chronobench_ohm_hbb
```

## Tasks

`chronobench` runs all 19; `chronobench_l0`…`chronobench_l3` run one level each.

| Level | Task | Sub-task | Localisation | Format | # QA |
|---|---|---|---|---|---|
| L0 Land Cover Perception | `chronobench_op_coord` | Object Perception | Geo Coordinate | Single | 665 |
| L0 | `chronobench_op_hbb` | Object Perception | HBB Box | Single | 665 |
| L1 Temporal Recognition | `chronobench_bcc` | Bi-Temporal Class-Level Change Recognition | Image | Multiple | 1,314 |
| L1 | `chronobench_bcac` | Bi-Temporal Class-Level Area Change Recognition | Image | Single | 3,914 |
| L1 | `chronobench_lcc` | Long-Temporal Class-Level Change Recognition | Image | Multiple | 737 |
| L1 | `chronobench_boc_coord` | Bi-Temporal Object-Level Change Recognition | Geo Coordinate | Multiple | 1,795 |
| L1 | `chronobench_boc_hbb` | Bi-Temporal Object-Level Change Recognition | HBB Box | Multiple | 1,835 |
| L2 Long-Term Memory | `chronobench_oam_coord` | Object Appear Memory | Geo Coordinate | Single | 1,103 |
| L2 | `chronobench_oam_hbb` | Object Appear Memory | HBB Box | Single | 1,103 |
| L2 | `chronobench_ocm_coord` | Object Change Memory | Geo Coordinate | Single | 755 |
| L2 | `chronobench_ocm_hbb` | Object Change Memory | HBB Box | Single | 755 |
| L2 | `chronobench_ohm_coord` | Object History Memory | Geo Coordinate | Ordered | 440 |
| L2 | `chronobench_ohm_hbb` | Object History Memory | HBB Box | Ordered | 440 |
| L3 Spatio-Temporal Reasoning | `chronobench_oco_coord` | Object Construction Ordering | Geo Coordinate | Single | 483 |
| L3 | `chronobench_oco_hbb` | Object Construction Ordering | HBB Box | Single | 483 |
| L3 | `chronobench_csoco_coord` | Cross-Sequence Object Construction Ordering | Geo Coordinate | Single | 206 |
| L3 | `chronobench_csoco_hbb` | Cross-Sequence Object Construction Ordering | HBB Box | Single | 204 |
| L3 | `chronobench_rdc` | Region Development Comparison | HBB Box | Single | 177 |
| L3 | `chronobench_ccme` | Class-Level Change Magnitude Estimation | Image | Single | 615 |

The `dataset_name` in each YAML is the working file name the task was built
under, kept so that these results line up with the released annotations.

## Metrics

- **`chronobench_acc`** — the headline number, reported for every task. Exact
  match for multiple-choice and ordered tasks; for single choice a gold letter
  counts as correct if it appears in the parsed answer.
- **`chronobench_hit_rate`** — at least one option right. Multiple-choice and
  ordered tasks only.
- **`chronobench_concentration`** — mean per-sample precision of the selected
  options. Multiple-choice and ordered tasks only.

The two Object History Memory tasks are scored as *sequences*: order matters and
repeated phases are meaningful, so a prediction only counts as correct when the
whole chronology matches.

Group scores aggregate `chronobench_acc` weighted by task size, which reproduces
the micro-averaging used in the paper.

## Reproducing the published numbers

`doc_to_messages` is the path that matches the paper. It interleaves each frame
directly after its year label and carries the per-task system prompt in a system
turn — a plain "all images, then the question" layout is a different prompt and
scores differently. `doc_to_text` exists for backends that cannot consume
interleaved messages and is not guaranteed to match.

Two details are deliberate and load-bearing:

- Frames are fed at a fixed **1024×1024** (converted from 4-band GeoTIFF to RGB,
  LANCZOS). Leaving the resize to a backend's own preprocessing changes results.
- The answer parser is a **verbatim port** of the reference implementation,
  quirks included. It is covered by a parity test that replays recorded model
  outputs through both implementations; please don't "fix" it in isolation.
