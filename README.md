<p align="center">
  <img src="assets/logo.png" width="180">
</p>

# ✨🌍 GeoChrono✨: Benchmarking and Rethinking Long-Term Temporal Understanding in Remote Sensing

<p align="center">
  <b>🔥 Accepted at ACM MM 2026 🔥</b>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.15768"><img src="https://img.shields.io/badge/arXiv-2607.15768-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://davidup1.github.io/papers/geochrono/"><img src="https://img.shields.io/badge/🌐%20Project-Page-1f8b4c" alt="Project Page"></a>
  <img src="https://img.shields.io/badge/ACM%20MM-2026-8A2BE2" alt="ACM MM 2026">
  <a href="https://huggingface.co/datasets/Davidup1/GeoChrono-Data"><img src="https://img.shields.io/badge/🤗%20Benchmark-ChronoBench-yellow" alt="ChronoBench"></a>
  <a href="https://huggingface.co/datasets/Davidup1/GeoChrono-Data"><img src="https://img.shields.io/badge/🤗%20SFT%20Data-ChronoInstruct-yellow" alt="ChronoInstruct"></a>
  <a href="https://huggingface.co/Davidup1/GeoChrono"><img src="https://img.shields.io/badge/🤗%20Model-GeoChrono-yellow" alt="Model"></a>
  <br>
  <a href="https://modelscope.cn/datasets/Davidup1/GeoChrono-Data"><img src="https://img.shields.io/badge/ModelScope-GeoChrono--Data-624aff" alt="ModelScope Dataset"></a>
  <a href="https://modelscope.cn/models/Davidup1/GeoChrono"><img src="https://img.shields.io/badge/ModelScope-GeoChrono-624aff" alt="ModelScope Model"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue" alt="License"></a>
</p>

<p align="center">
  <img src="assets/teaser.png" width="90%">
</p>

Earth's surface undergoes continuous long-term transformation, yet existing interpretation methods largely confine themselves to static snapshots or bi-temporal comparisons, leaving the rich temporal trajectory of landscape evolution untapped. This repository provides the full stack for studying **long-term temporal understanding in remote sensing**:

- 📊 **ChronoBench** — a four-level cognitive benchmark (Land Cover Perception → Temporal Recognition → Long-Term Memory → Spatio-Temporal Reasoning) with **12 sub-tasks and 17,689 rigorously validated QA pairs** over 3,469 high-resolution images spanning 500 regions across 39 major U.S. cities.
- 📚 **ChronoInstruct** — a large-scale instruction-tuning dataset with **104,949 QA pairs** in three answer formats (multiple-choice, short-text, and free-form natural language).
- 🤖 **GeoChrono** — an MLLM tailored for long-term remote sensing interpretation, built on Qwen3-VL-4B-Instruct with a **Temporal Trajectory Encoder (TempEnc)** and a **Coarse-to-Fine Token Compressor (C2FComp)**, achieving **78.34%** overall accuracy on ChronoBench — surpassing the leading commercial MLLMs by over 20%.

## 📢 News

- **[2026/07]** 🔥🔥🔥 GeoChrono is accepted at **ACM MM 2026**!
- **[2026/07]** 🎉 ChronoBench & ChronoInstruct released on [Hugging Face](https://huggingface.co/datasets/Davidup1/GeoChrono-Data)!
- **[2026/07]** 🎉 GeoChrono model weights (LoRA + TempEnc) released on [Hugging Face](https://huggingface.co/Davidup1/GeoChrono)!
- **[2026/07]** 🎉 Code for benchmark construction, evaluation, and training is open-sourced in this repository.

## 🌟 Overview

### 🔹 ChronoBench: a four-level cognitive hierarchy

ChronoBench decomposes long-term remote sensing understanding into four progressively demanding competency levels, each framed by a core question:

| Level | Competency | Core Question |
|:---:|:---|:---|
| **L0** | Land Cover Perception | *What is here at a given time?* |
| **L1** | Temporal Recognition | *What changed between specified time points?* |
| **L2** | Long-Term Memory | *When did changes occur, and what is the complete evolution history?* |
| **L3** | Spatio-Temporal Reasoning | *What can be inferred by comparing across locations and time?* |

All QA pairs are produced by a fully rule-based pipeline grounded in human-annotated semantic change masks, followed by a two-stage human quality-control process. See [`data_construction/`](data_construction/) for the complete construction code and [its README](data_construction/README.md) for the per-task generation logic.

### 🔹 GeoChrono: temporal trajectory modeling

GeoChrono leverages the physical prior that each geographic parcel remains spatially fixed while its semantics evolve. **TempEnc** decouples the spatio-temporal feature volume into per-location temporal trajectories through three stages — Spatial Context Aggregation, Hybrid Temporal Attention (bidirectional + causal), and text-guided Semantic Focusing. **C2FComp** exploits the strong foreground-background imbalance of remote sensing imagery: prompt-guided saliency selectively preserves full-resolution fine tokens for task-relevant regions while condensing the static background into compact coarse tokens, reducing visual tokens by over 56% while retaining 94.6% of the full model's performance.

<p align="center">
  <img src="assets/framework.png" width="90%">
</p>

## 📁 Repository Structure

```
GeoChrono/
├── data_construction/       # ChronoBench / ChronoInstruct construction code
│   ├── perception/          #   L0 tasks (rule-based QA generation from change masks)
│   ├── relation_assessment/ #   L1 tasks
│   ├── memory/              #   L2 tasks
│   ├── Spatio-TemporalReasoning/  # L3 tasks
│   ├── train_set_summary/   #   ChronoInstruct assembly (3 answer formats → SFT JSON)
│   └── README.md            #   Full construction logic documentation
├── test/                    # ChronoBench evaluation harness
│   ├── run_eval.sh          #   Main entry point
│   ├── evaluate.py          #   Evaluation loop
│   ├── config.py            #   Data paths & model registry
│   ├── metrics.py           #   Single-choice / multiple-choice / ordered-sequence metrics
│   └── models/              #   Model wrappers (Qwen3-VL, InternVL3.5, EarthDial, ...)
├── ottc-novel/              # GeoChrono core: TempEnc training & evaluation
│   ├── ottc_module.py       #   TempEnc implementation ("OTTC" is its internal codename)
│   ├── ottc_wrapper.py      #   Injection into the Qwen3-VL forward pass
│   ├── train/  test/  scripts/
├── coarse-to-fine/          # GeoChrono + C2FComp: token compression variant
│   ├── c2f_module.py        #   C2FComp implementation
│   ├── saliency_module.py   #   Prompt-guided saliency scoring
│   └── train/  test/  scripts/
├── qwenvl/                  # Qwen3-VL fine-tuning framework (data pipeline & trainer)
├── scripts/zero2.json       # DeepSpeed ZeRO-2 config
└── requirements.txt
```

> **Naming note:** throughout the code, `ottc` is the internal codename of **TempEnc** and `c2f` of **C2FComp**.

## ⚙️ Getting Started

### 1. Installation

```bash
conda create -n geochrono python=3.12 -y
conda activate geochrono

# PyTorch 2.8.0 + CUDA 12.8
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
```

> FlashAttention 2 (`flash_attn==2.8.3`) is required for both training and evaluation. If the pip build fails, install a prebuilt wheel matching your CUDA/torch version from the [official releases](https://github.com/Dao-AILab/flash-attention/releases).

### 2. Data preparation

Download the annotations from [🤗 Davidup1/GeoChrono-Data](https://huggingface.co/datasets/Davidup1/GeoChrono-Data) and the imagery from [DVL-Suite](https://github.com/weihao1115/dynamicvl):

```bash
hf download Davidup1/GeoChrono-Data --repo-type dataset --local-dir /path/to/ChronoBench-data
```

Then place the DVL-Suite **test-split** images under `ChronoBench/images/` and the **train-split** images under `ChronoInstruct/images/`, following the *Image Preparation* section of the [dataset card](https://huggingface.co/datasets/Davidup1/GeoChrono-Data). The expected layout is:

```
ChronoBench-data/
├── ChronoBench/
│   ├── images/<city>/<tile_id>/*.tif      # DVL-Suite test split (3,469 images)
│   └── *.json                             # 19 benchmark task files
└── ChronoInstruct/
    ├── images/<city>/<tile_id>/*.tif      # DVL-Suite train split
    ├── *_train.json                       # + text / short variants
    └── qwen3vl_mixed_train_v2.json        # merged SFT file (ready to train)
```

### 3. Configuration

Point the evaluation harness to your data (or edit the defaults in [`test/config.py`](test/config.py)):

```bash
export CHRONOBENCH_DATA_ROOT=/path/to/ChronoBench-data/ChronoBench   # image root
export CHRONOBENCH_JSON_DIR=/path/to/ChronoBench-data/ChronoBench    # benchmark JSONs
export EVAL_OUTPUT_DIR=./results                                     # optional
```

Model checkpoint paths are registered in `MODEL_CONFIGS` inside [`test/config.py`](test/config.py) — edit `model_path` entries to match your local checkpoints.

## 📊 Evaluating on ChronoBench

### Baseline MLLMs

```bash
cd test

# Evaluate a model on all 19 task files
bash run_eval.sh -m qwen3vl-8b

# Evaluate on specific tasks / quick smoke test
bash run_eval.sh -m internvl3_5-8b -t "Object_Classification_HBB_Box.json" -n 5
```

All images are fed at a fixed 1024×1024 resolution with year-labeled interleaved prompting (`2005: <image> ...`). Results (per-task accuracy + level-wise aggregation) are written to `test/results/`.

### GeoChrono

Download the released weights from [🤗 Davidup1/GeoChrono](https://huggingface.co/Davidup1/GeoChrono) (or use your own training output), then:

```bash
hf download Davidup1/GeoChrono --local-dir ./output/ottc

# Edit MODEL_PATH in the script to your Qwen3-VL-4B-Instruct checkpoint, then:
bash ottc-novel/scripts/eval_ottc.sh
```

The script loads the base model, applies the LoRA adapter, injects TempEnc (`ottc_weights.pt`) into the forward pass, and runs the full benchmark. For the C2FComp variant use `coarse-to-fine/scripts/eval_c2f.sh`.

## 🚀 Training

GeoChrono is trained in a single stage on ChronoInstruct: the vision encoder and projector are frozen, TempEnc is randomly initialized and fully fine-tuned, and the LLM backbone is tuned with LoRA (r=32, α=64). Edit the paths at the top of the script, then launch from the repository root:

```bash
# GeoChrono (TempEnc)
# Set MODEL_PATH / DATA_PATH / IMAGE_FOLDER first:
#   MODEL_PATH   → Qwen3-VL-4B-Instruct checkpoint
#   DATA_PATH    → ChronoInstruct/qwen3vl_mixed_train_v2.json
#   IMAGE_FOLDER → ChronoInstruct/ (directory containing images/)
NPROC_PER_NODE=4 bash ottc-novel/scripts/train_ottc.sh

# GeoChrono + C2FComp
NPROC_PER_NODE=4 bash coarse-to-fine/scripts/train_c2f.sh
```

Training uses DeepSpeed ZeRO-2 (`scripts/zero2.json`), bf16, one epoch, LR 1e-4 for LoRA and 5e-4 for TempEnc, and `--max_pixels 1048576` (1024×1024 input). The reference setup is 4× H100 80GB.

## 🔨 Building the Data from Scratch

The complete rule-based construction pipeline is provided in [`data_construction/`](data_construction/). It requires a few extra geospatial dependencies on top of the base environment — most notably [`rasterio`](https://rasterio.readthedocs.io/) for pixel ↔ geographic coordinate projection over the NAIP GeoTIFFs:

```bash
pip install -r data_construction/requirements.txt
```

Pipeline components:

- Per-level generation scripts consume DVL-Suite semantic change masks and emit task JSONs (see [`data_construction/README.md`](data_construction/README.md) for the mask encoding rules and per-task logic).
- [`train_set_summary/convert_to_llava_v2.py`](data_construction/train_set_summary/convert_to_llava_v2.py) assembles the three answer-format variants into the final SFT file.
- Appendix docs cover the [benchmark construction](data_construction/APPENDIX_BENCHMARK_CONSTRUCTION.md), [prompt templates](data_construction/APPENDIX_PROMPT_TEMPLATES.md), and [evaluation setup](data_construction/APPENDIX_EVALUATION_SETUP.md).

> Note: several construction steps involve unseeded random sampling, so regenerated JSONs will not be byte-identical to the released ones. For reproducible comparison, evaluate on the released ChronoBench JSONs.

## 📈 Results

| Method | LCP | TR | LTM | STR | OA |
|:---|---:|---:|---:|---:|---:|
| Human | 97.04 | 89.78 | 91.73 | 95.56 | 92.28 |
| Gemini-3-Flash | 65.51 | 61.38 | 47.52 | 59.89 | 57.48 |
| GPT-5.4 | 43.53 | 67.57 | 39.21 | 50.42 | 56.29 |
| Qwen3-VL-32B | 43.76 | 57.88 | 24.06 | 47.23 | 46.73 |
| DVLChat-4B | 47.74 | 34.21 | 22.91 | 40.59 | 44.07 |
| **GeoChrono (ours)** | **88.65** | **83.03** | **68.10** | **72.92** | **78.34** |

(LCP: Land Cover Perception, TR: Temporal Recognition, LTM: Long-Term Memory, STR: Spatio-Temporal Reasoning, OA: Overall Accuracy. Full comparison across 19 MLLMs in the paper.)

## 📚 Citation

If you find ChronoBench, ChronoInstruct, or GeoChrono useful, please cite our paper:

```bibtex
@article{li2026geochrono,
  title   = {GeoChrono: Benchmarking and Rethinking Long-Term Temporal Understanding in Remote Sensing},
  author  = {Li, Yujie and Pan, Jiancheng and Wei, Zhiwei and Wang, Jiuniu and Peng, Mugen and Xu, Wenjia},
  journal = {arXiv preprint arXiv:2607.15768},
  year    = {2026}
}
```

## 📖 References and Acknowledgements

- **Code**: our fine-tuning framework builds on the official [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) fine-tuning codebase; the base model is [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct).
- **Data**: ChronoBench and ChronoInstruct build on the human-annotated semantic change masks of [DVL-Suite / DynamicVL](https://github.com/weihao1115/dynamicvl); imagery originates from the USDA NAIP program.

The code in this repository, the ChronoBench / ChronoInstruct data, and the GeoChrono weights are all released under the **Apache License 2.0** (see [LICENSE](LICENSE)). The underlying DVL-Suite imagery and annotations remain subject to their own license terms.

## 📮 Contact

For questions or feedback, please open an issue or contact **liyujie2003@bupt.edu.cn**.
