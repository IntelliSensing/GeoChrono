# ChronoBench

Long-term temporal understanding in remote sensing, over sequences of 4–19
high-resolution NAIP frames spanning roughly two decades.

- **Paper:** [GeoChrono: Benchmarking and Rethinking Long-Term Temporal Understanding in Remote Sensing](https://arxiv.org/abs/2607.15768) (ACM MM 2026)
- **Annotations:** [🤗 Davidup1/GeoChrono-Data](https://huggingface.co/datasets/Davidup1/GeoChrono-Data)
- **Imagery:** [DVL-Suite](https://github.com/weihao1115/dynamicvl) — see below, this is a prerequisite
- **Reference harness:** [IntelliSensing/GeoChrono](https://github.com/IntelliSensing/GeoChrono)

17,689 QA pairs over 3,469 images from 500 regions across 39 U.S. cities,
organised as a four-level cognitive hierarchy of 12 sub-tasks in 19 task files.

> **Scope.** This pack evaluates *other* models on ChronoBench. The **GeoChrono
> model itself cannot be run here** — TempEnc and C2FComp patch the Qwen3-VL
> forward pass and need cross-region frame grouping passed out of band, which
> lmms-eval has no way to express. Reproduce GeoChrono with
> [`ottc-novel/scripts/eval_ottc.sh`](https://github.com/IntelliSensing/GeoChrono/tree/main/ottc-novel)
> (or `coarse-to-fine/scripts/eval_c2f.sh`) instead.

## Setup

Install lmms-eval **from source**. The PyPI wheel ships 1,818 task files but none
of the shared templates they `include:`, so 811 of its own tasks cannot load and
the task index fails to build:

```bash
git clone https://github.com/EvolvingLMMs-Lab/lmms-eval.git
pip install -e "./lmms-eval[all]"   # [all] pulls decord, needed by the qwen2_5_vl backend
```

Tested against lmms-eval 0.7.2.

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

This pack is not part of lmms-eval yet, so point `--include_path` at this
directory (contributing it upstream is planned; the flag becomes unnecessary once
it lands).

```bash
PACK=/path/to/GeoChrono/lmms_eval_tasks/chronobench

# The whole benchmark
python -m lmms_eval --model qwen3_vl --model_args pretrained=Qwen/Qwen3-VL-8B-Instruct \
  --tasks chronobench --batch_size 1 --log_samples --output_path ./logs \
  --include_path $PACK

# One competency level, or a single sub-task
python -m lmms_eval --model qwen3_vl --model_args pretrained=... --tasks chronobench_l2   --include_path $PACK
python -m lmms_eval --model qwen3_vl --model_args pretrained=... --tasks chronobench_ohm_hbb --include_path $PACK
```

### On a cluster

Two lmms-eval behaviours bite on multi-node clusters, and neither is obvious from the error message:

- **The datasets cache silently moves.** If the Hugging Face cache sits on a shared filesystem that lmms-eval classifies as remote — which is what a login node's NFS mount usually looks like from a compute node — it redirects to node-local scratch (`/tmp/lmms_eval_hf_datasets/$USER`) and your warm cache is ignored. Pin it:

  ```bash
  export LMMS_EVAL_DATASETS_CACHE=$HF_HOME/datasets
  ```

- **Compute nodes are often air-gapped.** Warm the cache from a machine that has network, then run with `HF_HUB_OFFLINE=1`:

  ```python
  from datasets import load_dataset
  load_dataset("Davidup1/GeoChrono-Data", "Object_Classification_HBB_Box", split="test")
  ```

  Without the pin above, `HF_HUB_OFFLINE=1` fails with `Couldn't reach ... (OfflineModeIsEnabled)` even when the cache is populated, because the redirected directory is empty.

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

## Relation to the published numbers

The paper's numbers come from the reference harness in
[`test/`](https://github.com/IntelliSensing/GeoChrono/tree/main/test), and this
pack is a port of it. Answer parsing and metrics are verbatim, quirks included
(484,736 recorded model outputs replayed through both implementations, zero
disagreement), and the prompt carries the same instructions, year labels, frames
and trailing question in the same order (checked over all 17,689 records).

The one thing that varies is **where the task instructions sit**, and that
depends on the backend.

### Default: the system prompt is prepended to the user prompt

Rather than emit a system turn of its own, the task **injects the per-task system
prompt at the very start of the user turn**, ahead of the year-labelled frames.
The backend is then free to add whatever system message it likes; nothing of ours
can be displaced by it.

```
                reference harness                     this pack, by default
  system   ChronoBench task instructions        (whatever the backend adds)
  user     2005: <image>                        ChronoBench task instructions
           2012: <image>                        2005: <image>
           …                                    2012: <image>
           <question> / Choose from: …          …
                                                <question> / Choose from: …
```

Works on every backend, `qwen3_vl` included. Nothing to set:

```bash
python -m lmms_eval --model qwen3_vl --model_args pretrained=Qwen/Qwen3-VL-8B-Instruct \
  --tasks chronobench --batch_size 1 --include_path $PACK
```

The rendered prompt then differs from the reference harness only by that added
system message — 30 characters. On a four-task smoke test with
Qwen3-VL-4B-Instruct covering all three scoring paths and both input layouts,
78 of 80 samples scored identically and per-task accuracy stayed within ±0.05
(n=20, standard error ±0.11).

### `CHRONOBENCH_SYSTEM_TURN=1`: instructions in a real system turn

Makes the prompt **byte-identical** to the reference harness, on backends that
pass a task's messages through untouched — `qwen2_5_vl` and `internvl_hf`
among them:

```bash
CHRONOBENCH_SYSTEM_TURN=1 python -m lmms_eval --model qwen2_5_vl \
  --model_args pretrained=Qwen/Qwen2.5-VL-7B-Instruct \
  --tasks chronobench --batch_size 1 --include_path $PACK
```

**On `qwen3_vl`, please leave it unset.** That backend prepends a system message
of its own, and Qwen's chat template renders only the first system message — so
the task's own system turn is dropped, answer-format instruction included, and
the model starts writing paragraphs instead of `B.` with no warning. Prepending
the instructions to the user prompt is exactly what sidesteps that, which is why
it is the default. This is an upstream limitation affecting any task that
supplies its own system turn; rather than ask anyone to patch an installed
dependency, the pack works around it, and we intend to propose a fix to
lmms-eval.

For numbers reported against the paper — and for Qwen3-VL in particular — use
[`test/`](https://github.com/IntelliSensing/GeoChrono/tree/main/test), and say
which path produced a number when publishing.

### Checking that the instructions arrived

Not by reading the logged prompt: the `input` field in a sample log is the
flat-text context, which chat backends never send, so it shows the instructions
whether or not the model received them. Look at the answers instead
(`--log_samples`, then `filtered_resps`) — about 2–15 characters each when the
instructions land, versus 295–368 when they are dropped and the model reasons
out loud.

`doc_to_text` is a flat-text fallback for backends that cannot consume
interleaved messages; it is further from the reference and not validated.
