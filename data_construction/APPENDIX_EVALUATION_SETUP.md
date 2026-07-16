# Appendix: Evaluation Setup

## B.1 Scope of the Evaluation Pipeline

This appendix summarizes the evaluation pipeline implemented in `summary/test` for benchmark testing. The codebase provides a unified evaluation protocol over the benchmark JSON files in `summary/`, while supporting multiple inference backends.

The main scripts serve the following roles:

| Script | Role in the evaluation pipeline |
|---|---|
| `summary/test/config.py` | Defines the benchmark file list, task grouping, local model registry, and output directory. |
| `summary/test/data_loader.py` | Loads benchmark samples and converts them into a unified `Sample` representation. |
| `summary/test/system_prompt.py` | Assigns one task-specific system prompt to each benchmark JSON file. |
| `summary/test/metrics.py` | Parses model outputs and computes all evaluation metrics. |
| `summary/test/evaluate.py` | Runs local checkpoint evaluation through model wrappers. |
| `summary/test/evaluate_api.py` | Runs the same benchmark through an OpenAI-compatible API interface. |
| `summary/test/evaluate_vllm.py` | Runs the same benchmark through a local vLLM server. |
| `summary/test/evaluate_genai.py` | Runs the same benchmark through the Google GenAI SDK. |
| `summary/test/test_pipeline.py` | Verifies data loading, prompt construction, and metric computation before full evaluation. |

In addition, `summary/test/prepare_gpt41_eval.py` and `summary/test/gpt41_eval/*` implement an auxiliary sampled evaluation path for GPT-4.1. This helper is not the default full-benchmark runner: it first prepares self-contained JSONL files, then performs API inference, and finally recomputes metrics from the saved predictions.

A separate branch of files, including `evaluate_dynamicvl.py`, `config_dynamicvl.py`, `data_loader_dynamicvl.py`, and `system_prompt_dynamicvl.py`, targets the independent DynamicVL benchmark rather than the benchmark under `summary/`. Therefore, those files are not included in the main evaluation setup described here.

## B.2 Benchmark Organization and Sample Representation

The benchmark runner evaluates 19 JSON task files grouped into four paper-level categories:

- `Land Cover Perception`
- `Temporal Recognition`
- `Long-Term Memory`
- `Spatio-Temporal Reasoning`

At the code level, these correspond to the categories `Perception`, `Relation_Assessment`, `Memory`, and `Spatio_Temporal_Reasoning` defined in `summary/test/config.py`.

Each benchmark instance is converted into a unified `Sample` object with the following fields:

- `sample_id`: sample index within the task file
- `task_file`: source JSON filename
- `image_paths`: ordered image sequence for the sample
- `time_stamps`: timestamps aligned with the image sequence
- `system_prompt`: task-specific instruction string
- `question`: natural-language question loaded from `prompt` or `prompts`
- `options_str`: serialized answer options, e.g., `A. ..., B. ...`
- `ground_truth`: gold option string, e.g., `B.` or `A, C.`
- `task_type`: `Single Choice` or `Multiple Choice`

For cross-sequence tasks, the loader creates a `CrossRegionSample` with two independent temporal streams:

- `image_paths_1`, `time_stamps_1` for `Region#1`
- `image_paths_2`, `time_stamps_2` for `Region#2`

The loader directly mirrors the benchmark JSON structure. Single-sequence tasks use fields such as `image_list` and `time_stamps`, while cross-sequence tasks use `image_list_1`, `time_stamps_1`, `image_list_2`, and `time_stamps_2`.

## B.3 Unified Evaluation Procedure

All evaluation backends follow the same high-level protocol:

```text
for each task_file in benchmark_file_list:
    load all samples from the JSON file
    for each sample:
        build a task-specific system prompt
        build a multimodal user prompt with year-tagged images
        generate one model response
        parse the predicted option letters
        compare with the gold answer under the task-specific metric
        update running task/category/overall statistics
    save predictions and metrics after each task
```

The benchmark is evaluated task by task, and each sample is processed independently. For local-model evaluation, inference is effectively performed with batch size 1. For API-based evaluation, samples are still evaluated independently, but multiple requests can be executed concurrently.

All runners support result persistence. Predictions are saved to `predictions.json`, aggregated scores are saved to `metrics.json`, and interrupted runs can be resumed from existing predictions.

## B.4 Model Setup

### B.4.1 Local checkpoint evaluation

`summary/test/evaluate.py` loads model configurations from `summary/test/config.py` and dispatches them through the wrapper registry in `summary/test/models/__init__.py`.

The local model registry includes the following checkpoints:

| Model family | Registered variants | Key settings |
|---|---|---|
| Qwen3-VL | `qwen3vl-32b`, `qwen3vl-30b-a3b`, `qwen3vl-8b`, `qwen3vl-8b-thinking`, `qwen3vl-4b` | `torch_dtype=bfloat16`, `attn_implementation=flash_attention_2`, `device_map=auto` |
| InternVL3.5 | `internvl3_5-38b`, `internvl3_5-14b`, `internvl3_5-8b`, `internvl3_5-4b` | `torch_dtype=bfloat16`, `attn_implementation=flash_attention_2`, `device_map=auto` |
| EarthDial | `earthdial-4b` | custom InternVL-based wrapper with EarthDial-consistent image preprocessing |

The default local model is `qwen3vl-8b`.

Unless otherwise specified, local decoding is greedy:

- `max_new_tokens = 128`
- `do_sample = False`

The only exception in the local registry is `qwen3vl-8b-thinking`, which uses:

- `max_new_tokens = 40960`
- `do_sample = True`
- `top_p = 0.95`
- `top_k = 20`
- `temperature = 1.0`
- `repetition_penalty = 1.0`

For thinking-style Qwen outputs, the wrapper removes the reasoning trace and only retains the final answer segment after the closing `</think>` tag.

### B.4.2 OpenAI-compatible API evaluation

`summary/test/evaluate_api.py` implements the same benchmark protocol through an OpenAI-compatible chat-completions interface. The main default settings are:

- API base: `https://api.openai.com/v1`
- image format: `png`
- maximum image size: `1024` pixels on the longer side
- vision detail flag: `auto`
- concurrent workers: `4`
- default retry count per request: `3`

The API runner accepts optional model-side reasoning controls, including `thinking`, `thinking_mode`, and `reasoning_effort`. If `reasoning_effort` is enabled, streaming is automatically turned on to reduce timeout risk.

The API runner also supports optional benchmark subsampling through a global `sample_ratio` or per-task overrides. This is an execution convenience and is not part of the default full-benchmark protocol.

### B.4.3 vLLM evaluation

`summary/test/evaluate_vllm.py` reuses the same OpenAI-style message builder but targets a local vLLM server. Its defaults are:

- API base: `http://localhost:8000/v1`
- image format: `png`
- maximum image size: `1024`
- vision detail flag: `auto`
- concurrent workers: `4`
- `max_tokens = 128`

Unlike the local greedy runner, the vLLM script exposes sampling hyperparameters explicitly. The default values are:

- `temperature = 1.0`
- `top_p = 1.0`
- `top_k = 40`
- `presence_penalty = 2.0`
- `repetition_penalty = 1.0`
- `min_p = 0.0`
- thinking disabled by default

### B.4.4 Google GenAI evaluation

`summary/test/evaluate_genai.py` applies the same benchmark protocol through the Google GenAI SDK. Its defaults are:

- model name: `gemini-3-flash-preview`
- image format: `png`
- maximum image size: `1024`
- concurrent workers: `4`
- optional `thinking_level` in `{minimal, low, medium, high}`

The system prompt is passed through `system_instruction`, while the user prompt is passed as a flat multimodal content sequence.

### B.4.5 GPT-4.1 helper pipeline

The GPT-4.1 helper pipeline is split into three stages:

1. `prepare_gpt41_eval.py` randomly samples up to 65 instances per task with seed 42 and writes self-contained JSONL files containing base64-encoded images and fully instantiated messages.
2. `gpt41_eval/run_gpt41.py` sends those JSONL messages to an OpenAI-compatible endpoint, with default model `gpt-4.1-2025-04-14` and worker count 4.
3. `gpt41_eval/evaluate_results.py` recomputes benchmark metrics from the saved predictions.

This helper is useful for controlled external-model evaluation, but it is a sampled protocol rather than the default full-set evaluation path.

## B.5 System Prompt Design

The benchmark uses a deterministic task-to-prompt mapping: each benchmark JSON file is assigned one fixed system prompt by `summary/test/system_prompt.py`.

Despite task-specific wording differences, all system prompts are built from the same five components.

### B.5.1 Expert role declaration

Each prompt starts by assigning the model an expert role in remote sensing image analysis, with emphasis on either land-cover classification, temporal change detection, or temporal reasoning depending on the task.

### B.5.2 Input-format specification

The prompt explicitly states the expected multimodal input format.

For ordinary single-sequence tasks, the prompt specifies that the input is a chronological image sequence:

```text
YYYY: [image]
YYYY: [image]
...
```

For cross-sequence tasks, the prompt specifies two region-specific sequences:

```text
Region#1:
YYYY: [image]
...

Region#2:
YYYY: [image]
...
```

### B.5.3 Grounding specification

Object-centric tasks include one of two grounding descriptions:

- HBB-based grounding: objects are localized by horizontal bounding boxes in normalized image coordinates `[0, 999]`
- coordinate-based grounding: objects are localized by geographic coordinates under a stated coordinate reference system

Thus, the grounding format is encoded in the system prompt rather than only in the user question.

### B.5.4 Land-cover taxonomy

The prompt explicitly defines the five land-cover categories used in the benchmark:

- vegetation
- buildings
- non-vegetated surface
- water
- playground

### B.5.5 Task instruction and response constraint

The final part of the system prompt describes the reasoning objective and constrains the answer format.

The output constraints are task dependent:

- single-choice tasks: respond with exactly one option letter followed by a period, e.g., `A.`
- multi-choice tasks: respond with all valid option letters separated by commas and followed by a period, e.g., `A, C.`
- ordered-sequence tasks: respond with the sequence of phase letters in exact chronological order, merge consecutive identical phases, and preserve non-consecutive recurrences, e.g., `A, B, A, D.`

Therefore, the system prompt defines not only the semantic task but also the expected answer serialization used by the metric parser.

## B.6 User Prompt Organization

The user prompt is constructed dynamically from the benchmark sample and always has two layers:

1. an interleaved image-time context
2. a textual QA suffix containing the instantiated question and answer options

A key implementation detail is that the prompt uses only the year extracted from each timestamp, i.e., `timestamp[:4]`, rather than the full date string.

### B.6.1 Single-sequence tasks

For ordinary tasks, the user prompt is organized as:

```text
YYYY_1: [IMAGE]
YYYY_2: [IMAGE]
...
YYYY_T: [IMAGE]

<Question text>
Choose from: <options_str>
```

The image sequence is ordered chronologically from the earliest observation to the latest observation.

### B.6.2 Cross-sequence tasks

For cross-sequence tasks, the prompt is organized as:

```text
Region#1:
YYYY_1: [IMAGE]
...
YYYY_m: [IMAGE]

Region#2:
YYYY_1: [IMAGE]
...
YYYY_n: [IMAGE]

<Question text>
Choose from: <options_str>
```

Each region preserves its own chronological order. The two sequences are not merged into a single global timeline.

### B.6.3 Backend-specific serialization

Although all backends use the same abstract prompt structure, the carrier format differs slightly by model interface.

- Qwen3-VL and InternVL3.5 wrappers serialize the prompt as chat messages with interleaved `{type: text}` and image entries referencing local file paths.
- OpenAI-compatible and vLLM runners convert each image to a base64 data URI and package the user content as alternating text and `image_url` blocks.
- Google GenAI builds a flat sequence of `Part.from_text(...)` and `Part.from_bytes(...)`, while the system prompt is passed separately as `system_instruction`.
- EarthDial constructs a textual question containing `<image>` placeholders and supplies the actual image tensors through a separate `pixel_values` argument.

At the semantic level, however, all backends receive the same chronological image context, the same question text, the same option string, and the same system instruction.

## B.7 Output Normalization and Parsing

The benchmark does not directly compare raw generations. Instead, it first parses answer letters from the model output.

The parser in `summary/test/metrics.py` is intentionally tolerant to minor formatting deviations. It extracts option letters from patterns such as:

- `A.`
- `B, C.`
- `The answer is A`
- `I think B and C are correct`

For API-based backends, any `<think>...</think>` block is stripped before answer parsing. This normalization is also applied in the thinking-enabled local Qwen wrapper.

## B.8 Evaluation Metrics

The benchmark reports metrics at three levels:

- overall performance across all evaluated samples
- category-level performance grouped by top-level task family
- task-level performance for each JSON file

### B.8.1 Single-choice tasks

For single-choice tasks, the benchmark reports accuracy.

Let `P` be the parsed prediction set and `G` be the gold option set. A prediction is marked correct if the gold option is contained in the parsed prediction set. In other words, if the model outputs multiple letters but includes the correct one, the sample is still counted as correct.

```text
Acc_single = correct_single / total_single
```

### B.8.2 Multi-choice tasks

For multi-choice tasks, the benchmark reports three metrics:

- exact-match accuracy
- hit rate
- concentration rate

Let `P` and `G` denote the parsed prediction set and gold set.

```text
ExactMatch = 1[P = G]
Hit = 1[P ∩ G is non-empty]
Concentration = |P ∩ G| / |P|, with 0 if |P| = 0
```

These sample-level values are averaged over all multi-choice samples:

```text
Acc_multi = sum(ExactMatch) / total_multi
HitRate = sum(Hit) / total_multi
ConcentrationRate = sum(Concentration) / total_multi
```

### B.8.3 Ordered-sequence tasks

The two `Object History Memory` files are evaluated as ordered-sequence tasks even though they are stored under `Multiple Choice` at the file level.

For these tasks, the parsed prediction and ground truth are ordered lists rather than sets. Consecutive identical phases must be merged, and repeated classes are allowed only when they reappear after a different phase.

For a predicted list `P = [p_1, ..., p_m]` and gold list `G = [g_1, ..., g_n]`, the benchmark computes:

```text
ExactMatch = 1[P = G]
Hit = 1[there exists i such that p_i = g_i]
Concentration = (# position-wise matches) / max(m, n)
```

Overall accuracy for an ordered-sequence task is still defined by exact match. The hit rate and concentration rate are reported as auxiliary partial-credit indicators.

### B.8.4 Aggregation

The overall benchmark accuracy is computed by combining:

- correct single-choice predictions
- exact-match-correct multi-choice predictions
- exact-match-correct ordered-sequence predictions

Thus, the headline accuracy corresponds to exact correctness under the task-specific answer format.

## B.9 Failure Handling, Retry Policy, and Logging

The API-based runners include explicit retry logic for transient failures.

- rate limits trigger waiting and retry
- 5xx server errors trigger exponential backoff retries
- connection errors trigger exponential backoff retries
- authentication and permission errors fail immediately

At the task level, failed samples are collected into a retry queue and retried for up to 10 rounds. If a sample still fails after the retry budget is exhausted, the pipeline records an empty prediction. Such samples remain in `predictions.json` and are scored as incorrect by the metric calculator.

To avoid masking API failures, resume mode skips empty predictions and only reuses non-empty prior generations.

## B.10 Sanity Checking Before Full Evaluation

`summary/test/test_pipeline.py` provides a lightweight sanity-check suite for the evaluation protocol. It verifies that:

- every benchmark file has a valid system prompt
- raw JSON samples are converted correctly into `Sample` objects
- cross-sequence tasks use the specialized sample structure
- the interleaved multimodal prompt structure is built as intended
- answer parsing behaves correctly on representative outputs
- metric computations match the expected behavior for single-choice and multi-choice cases

This script is useful for validating any modification to the benchmark loader, prompt builder, or metric implementation before launching full-model evaluation.

## B.11 Reproducibility Notes

Several implementation choices are fixed across the codebase to keep evaluation behavior consistent:

- benchmark file list and task grouping are defined centrally in `config.py`
- prompt assignment is deterministic through `get_system_prompt(json_file)`
- year labels are generated uniformly by truncating timestamps to the first four digits
- local non-thinking checkpoints use greedy decoding by default
- API image preprocessing uses deterministic resizing and format conversion
- GPT-4.1 helper sampling uses a fixed random seed of 42

For the paper, this setup can be summarized as a unified benchmark protocol with shared prompts, shared answer parsing, and shared metrics across all supported inference backends.
