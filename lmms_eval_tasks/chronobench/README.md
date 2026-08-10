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
[`test/`](https://github.com/IntelliSensing/GeoChrono/tree/main/test). This pack
is a faithful port, and the layers that decide a score are exact:

- **Answer parsing and metrics** are a verbatim port, quirks included, verified
  by replaying 484,736 recorded model outputs through both implementations with
  zero disagreement. Please don't "fix" the parser in isolation.
- **Prompt content** carries the same instructions, year labels, frames and
  trailing question in the same order, verified over all 17,689 records.

**Image preprocessing is bit-identical.** Both paths decode the GeoTIFF to RGB and
resize to 1024×1024 with LANCZOS, and 1024 is already a whole number of Qwen3-VL
patch-merge units (16×2), so nothing rescales it afterwards. Verified frame by
frame against the reference harness on 40 frames spanning both source modes
(94% of the imagery is 4-band RGBA, the rest RGB), with and without
`max_pixels`/`min_pixels` pinned: the pixel tensors handed to the model are equal
in every case.

**What can differ is where the instructions sit.** Under the default placement
they lead the user turn instead of occupying a system turn, and the backend adds
a generic system message of its own — 30 characters more than the reference
prompt. Measured on Qwen3-VL-4B-Instruct under that default, over four tasks
covering all three scoring paths and both input layouts, 20 samples each: 78/80
samples scored identically and per-task accuracy landed within ±0.05 (n=20,
standard error ±0.11). On a backend where `CHRONOBENCH_SYSTEM_TURN=1` applies,
the prompt is byte-identical too and this last difference disappears.

Report which path produced a number when publishing results.

For **Qwen3-VL** we recommend the [`test/`](https://github.com/IntelliSensing/GeoChrono/tree/main/test)
pipeline, which is what the paper's numbers come from. Evaluating it through
lmms-eval is fine too — keep the default settings, which carry the instructions
at the head of the user turn; that is what makes this backend work. See
*Where the instructions live* below.

### Where the instructions live, and why

By default the task instructions sit at the head of the user turn rather than in
a system turn. That is a workaround for a limitation in lmms-eval, not a design
preference:

`lmms_eval/models/chat/qwen3_vl.py` prepends a system message of its own to
whatever a task returns, unconditionally. Qwen's chat template then renders only
the first system message and discards the rest — so a task that supplies its own
system turn has it silently deleted, answer-format instruction included. Of the
31 chat backends, only `qwen3_vl` and `nanovlm` do this; the rest pass a task's
messages through untouched.

Putting the instructions in the user turn sidesteps this entirely and delivers
them intact on **every** backend, which is why it is the default. The cost is the
one generic system message the backend adds, so the prompt is 30 characters
longer than the reference harness's.

We would rather not ask anyone to patch an installed dependency, so the pack
works around it instead. It is an upstream issue affecting any task that supplies
its own system turn, and we intend to propose a fix to lmms-eval; until then the
workaround keeps results correct on every backend.

### Optional: a real system turn on backends that allow it

`CHRONOBENCH_SYSTEM_TURN=1` moves the instructions into a system turn, which
makes the rendered prompt **byte-identical** to the reference harness:

```bash
CHRONOBENCH_SYSTEM_TURN=1 python -m lmms_eval --model qwen2_5_vl \
  --model_args pretrained=Qwen/Qwen2.5-VL-7B-Instruct --tasks chronobench \
  --include_path $PACK
```

It applies to backends that pass a task's messages through untouched —
`qwen2_5_vl` and `internvl_hf` among them.

**On `qwen3_vl`, please leave it unset.** That backend is the one that displaces
a task's system turn, so enabling the flag there is what loses the instructions:
the model starts writing paragraphs instead of `B.` and the score drops, with no
warning. The default placement works correctly on `qwen3_vl`, so simply not
setting the variable is all that is needed.

Check before trusting it on an untested backend, but **do not check by reading
the logged prompt**: the `input` field in the sample log is the flat-text context,
which chat backends never send, so it shows the instructions whether or not the
model received them. Look at the answers instead — `--log_samples --limit 20`,
then at `filtered_resps`:

| instructions arrived | dropped |
|---|---|
| `"B."`, `"A, B, D."` — a couple of characters | paragraphs of reasoning, hundreds of characters |

Measured on this benchmark: about 2–15 characters per answer when the
instructions land, versus 295–368 when they are dropped.

`doc_to_text` is a flat-text fallback for backends that cannot consume
interleaved messages; it is further from the reference and not validated.

### Two things that must not be "simplified"

Both look redundant and both silently corrupt results if removed — neither
raises an error:

- **Frames are attached as decoded images, not paths.** 94% of ChronoBench
  imagery is 4-band NAIP GeoTIFF, where the near-infrared band sits in the alpha
  channel. A backend handed a path loads the file itself and composites that band
  away, changing the picture by a mean of 66/255 across most of its area.
- **The instructions default to the user turn, not a system turn.** Some backends
  prepend their own system message, and a chat template that keeps only the first
  system message then drops ours — taking the answer-format instruction with it,
  after which the model writes essays instead of `B.` and accuracy collapses.
  `CHRONOBENCH_SYSTEM_TURN=1` opts back in where the backend allows it.
