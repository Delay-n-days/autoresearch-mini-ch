# AutoData Research

**Autonomous Synthetic Data Optimization for LLM Fine-Tuning**

Inspired by [karpathy/autoresearch](https://github.com/karpathy/autoresearch), this project flips the script: instead of an AI agent searching for better *model architectures*, it searches for better *training data*. A Claude-powered researcher agent iteratively discovers the optimal synthetic data generation prompts for fine-tuning a small LLM on any task you define.

> "Data-centric AI is the practice of systematically engineering the data used to build AI systems." — Andrew Ng

## Modular Architecture

Inspired by [karpathy/autoresearch](https://github.com/karpathy/autoresearch): **markdown program + Python files + thin runtime.**

| File | Role | Karpathy equivalent |
|------|------|-------------------|
| `program.md` | Research protocol + researcher instructions | `program.md` |
| `pipeline.py` | Fixed infrastructure (generate, train, eval) | `prepare.py` |
| `run.py` | Experiment loop + CLI entry point | orchestrator |
| `colab.ipynb` | Thin GPU runtime | H100 terminal |
| `examples/*.py` | Task definitions | -- |
| `autodata_research.ipynb` | Original monolithic notebook (reference) | -- |

### Quick Start (Colab)

1. Open `colab.ipynb` in Google Colab (T4 GPU)
2. Set your `ANTHROPIC_API_KEY`
3. Pick a task from `examples/`
4. Run all cells

### Quick Start (CLI)

```bash
python run.py --task examples/email_extraction.py
python run.py --task examples/email_extraction.py --experiments 5 --examples-per-experiment 50
```

### How it works

```
┌─────────────────────────────────────────────────────────────────────┐
│                     AUTODATA RESEARCH LOOP                         │
│                                                                     │
│  ┌──────────────┐    ┌───────────────┐    ┌──────────────────────┐  │
│  │  Researcher  │───>│   Generator   │───>│   Training Data      │  │
│  │  (Claude)    │    │   (Claude)    │    │   (100 examples)     │  │
│  │              │    │               │    │                      │  │
│  │  Analyzes    │    │  Creates syn- │    │  instruction/input/  │  │
│  │  history &   │    │  thetic data  │    │  output triples      │  │
│  │  proposes    │    │  using the    │    │                      │  │
│  │  prompt      │    │  prompt       │    │                      │  │
│  │  changes     │    │  config       │    │                      │  │
│  └──────┬───────┘    └───────────────┘    └──────────┬───────────┘  │
│         │                                            │              │
│         │  IF accuracy improved: KEEP                │              │
│         │  IF accuracy dropped:  DISCARD             ▼              │
│         │                                 ┌──────────────────────┐  │
│  ┌──────┴───────┐                         │   LoRA Fine-Tuning   │  │
│  │  Evaluation  │<────────────────────────│   (Unsloth)          │  │
│  │              │                         │                      │  │
│  │  Score on    │    ┌───────────────┐    │   Small model:       │  │
│  │  hidden val  │    │  Fine-tuned   │    │   Qwen2.5 / Llama   │  │
│  │  set (0-1)   │<───│  Model        │<───│   1-3B params       │  │
│  └──────────────┘    └───────────────┘    └──────────────────────┘  │
│                                                                     │
│  Repeat for N experiments. Best prompt config wins.                 │
└─────────────────────────────────────────────────────────────────────┘
```

## autoresearch vs AutoData Research

| Component | autoresearch (Karpathy) | AutoData Research |
|-----------|------------------------|-------------------|
| **Agent modifies** | `train.py` (architecture, hyperparams) | Prompt configuration (data generation instructions) |
| **Fixed constraint** | 5 min training budget | Fixed training steps + API budget |
| **Training** | Pretraining from scratch | LoRA fine-tuning with [Unsloth](https://github.com/unslothai/unsloth) |
| **Evaluation** | `val_bpb` (validation loss) | Task accuracy on hidden validation set |
| **The "Researcher"** | Claude writing PyTorch code | Claude doing prompt engineering |
| **Search space** | Model architecture & training code | Data generation strategy & instructions |
| **Insight** | Better architectures → lower loss | Better training data → higher task accuracy |

## Quick Start

### Option A: Modular (recommended)

Use `colab.ipynb` (thin GPU runtime) or the CLI:

```bash
# CLI (requires GPU machine)
python run.py --task examples/email_extraction.py

# Or open colab.ipynb in Google Colab (T4 GPU)
```

### Option B: Original notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/autoresearch-mini/blob/main/autodata_research.ipynb)

Open `autodata_research.ipynb` in Colab — everything in one file.

> **Both options require a T4 GPU runtime** and an [Anthropic API key](https://console.anthropic.com/).

### Setup

1. Set `ANTHROPIC_API_KEY`
2. Pick a task from `examples/` (or use the built-in email extraction)
3. Run — the experiment loop runs autonomously (~3-8 min per experiment)

## How the Experiment Loop Works

### Step-by-step walkthrough

1. **Baseline (Experiment 0):** The system runs the full pipeline with your initial prompt config to establish a baseline accuracy score. This is the number to beat.

2. **Researcher proposes a change:** Claude analyzes the full experiment history (what worked, what didn't, accuracy scores, eval details) and proposes a *single focused change* to the data generation prompt. It forms a hypothesis like "Adding chain-of-thought reasoning to outputs will improve accuracy."

3. **Data generation:** Claude generates N synthetic training examples (default: 100) using the modified prompt config. High temperature (0.95) ensures diversity.

4. **Fine-tuning:** The small model (e.g., Qwen2.5-1.5B) is LoRA fine-tuned on the synthetic data using Unsloth for ~60 training steps.

5. **Evaluation:** The fine-tuned model is tested on the hidden validation set. An LLM judge (or field-overlap metric) scores each output from 0.0 to 1.0.

6. **Keep or discard:** If accuracy improved over the previous best, the new prompt config becomes the current best. Otherwise it's discarded, and the researcher learns from the failure.

7. **Repeat** for N experiments. The researcher builds on successes and avoids repeating failures.

### What the researcher actually does

The researcher agent doesn't see the validation examples — it only receives the accuracy score and a few sample eval results. This prevents reward hacking. Instead, it reasons about *what kind of training data* would help the model improve.

Common strategies it discovers:
- Adding chain-of-thought reasoning to outputs
- Increasing edge case coverage
- Being more explicit about output schema
- Adding negative examples (what NOT to extract)
- Adjusting the complexity distribution of generated examples

## Example Experiment Progression

Here's a simulated 8-experiment run on the business email extraction task, illustrating the kind of improvements the researcher discovers:

```
═══════════════════════════════════════════════════════════════════════
AUTODATA RESEARCH - Experiment Results
═══════════════════════════════════════════════════════════════════════

 #  │ Accuracy │ Status  │ Description
────┼──────────┼─────────┼─────────────────────────────────────────────
 0  │  42.0%   │ KEEP    │ Baseline (unmodified prompt config)
 1  │  51.5%   │ KEEP    │ Added explicit JSON schema with field types
    │          │         │   and required/optional markers (+9.5%)
 2  │  48.0%   │ DISCARD │ Increased example complexity to all-hard
    │          │         │   scenarios (-3.5%) — too hard, model confused
 3  │  56.0%   │ KEEP    │ Added chain-of-thought: brief reasoning
    │          │         │   before JSON output (+4.5%)
 4  │  54.5%   │ DISCARD │ Switched to multi-step extraction (entities
    │          │         │   first, then relationships) (-1.5%)
 5  │  61.0%   │ KEEP    │ Added 5 common-mistake warnings (e.g., don't
    │          │         │   invent dates, omit empty fields) (+5.0%)
 6  │  63.5%   │ KEEP    │ Balanced complexity: 40% simple, 40% medium,
    │          │         │   20% hard examples (+2.5%)
 7  │  62.0%   │ DISCARD │ Added few-shot examples to generation prompt
    │          │         │   (-1.5%) — reduced output diversity
 8  │  67.5%   │ KEEP    │ Added specific formatting rules for dates
    │          │         │   (ISO), amounts ($X,XXX.XX), names (+4.0%)

Best: 67.5% (Experiment 8) — up from 42.0% baseline (+25.5%)
Kept: 5/9 experiments
═══════════════════════════════════════════════════════════════════════
```

Notice the pattern: the researcher makes small, testable changes. When something works (explicit schema, CoT, formatting rules), it builds on it. When something fails (all-hard examples, reduced diversity), it learns and pivots.

## Use Cases

Four example use cases are provided in [`examples/`](examples/) to demonstrate the system's versatility across different task types:

| Use Case | Task Type | File |
|----------|-----------|------|
| **Business Email Extraction** | Extraction | [`examples/email_extraction.py`](examples/email_extraction.py) |
| **Customer Support Routing** | Classification | [`examples/customer_support_classification.py`](examples/customer_support_classification.py) |
| **Natural Language to SQL** | Code Generation | [`examples/sql_query_generation.py`](examples/sql_query_generation.py) |
| **Product Review Analysis** | Analysis + Reasoning | [`examples/sentiment_analysis_with_reasoning.py`](examples/sentiment_analysis_with_reasoning.py) |

Each file defines the 4 variables you need. See [`examples/README.md`](examples/README.md) for usage instructions.

## Configuration Reference

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ANTHROPIC_API_KEY` | `""` | Your Anthropic API key |
| `BASE_MODEL` | `unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit` | Small model to fine-tune |
| `RESEARCHER_MODEL` | `claude-sonnet-4-5-20250514` | Claude model for the researcher agent |
| `GENERATOR_MODEL` | `claude-sonnet-4-5-20250514` | Claude model for data generation |
| `JUDGE_MODEL` | `claude-haiku-4-5-20251001` | Claude model for evaluation judging |
| `NUM_EXPERIMENTS` | `15` | Number of experiment iterations |
| `EXAMPLES_PER_EXPERIMENT` | `100` | Synthetic examples generated per experiment |
| `MAX_TRAINING_STEPS` | `60` | LoRA fine-tuning steps per experiment |
| `MAX_SEQ_LENGTH` | `1024` | Maximum token sequence length |
| `LORA_RANK` | `16` | LoRA adapter rank |
| `LEARNING_RATE` | `2e-4` | Training learning rate |
| `EVAL_MODE` | `"llm_judge"` | Evaluation method: `"llm_judge"` or `"field_overlap"` |

## Cost Estimates

| Component | Cost per Experiment | 15 Experiments |
|-----------|-------------------|----------------|
| Data generation (Sonnet, ~100 examples) | ~$0.15–0.30 | ~$2.25–4.50 |
| Researcher agent (Sonnet, 1 call) | ~$0.05–0.10 | ~$0.75–1.50 |
| Evaluation judge (Haiku, 10 calls) | ~$0.01–0.02 | ~$0.15–0.30 |
| **Total API cost** | **~$0.20–0.40** | **~$3–6** |

GPU compute is free on Google Colab (T4). Total cost for a full 15-experiment run: **~$3–6**.

Using `claude-haiku-4-5` for generation and research reduces costs to ~$1–2 total (at the expense of some quality).

## Customization Guide

### Adapting for your own domain

1. **Define your task** — Write a clear `TASK_DESCRIPTION` explaining what the model should do.

2. **Write the instruction** — `TASK_INSTRUCTION` is what the fine-tuned model receives as its user-facing prompt. Keep it concise.

3. **Create 8-12 validation examples** — These are your ground truth. The system never shows them to the researcher; it only reports the accuracy score. Include a mix of easy, medium, and hard cases.

4. **Write the initial prompt config** — `INITIAL_PROMPT_CONFIG` tells Claude how to generate training data. Include:
   - What kind of examples to generate
   - Output format/schema
   - Diversity guidelines
   - Quality rules

5. **Run the loop** — Let the researcher agent improve from there.

### Tips for good validation sets

- **10-12 examples** is the sweet spot (enough signal, fast to evaluate)
- Cover **easy** (obvious cases), **medium** (typical real-world), and **hard** (edge cases, ambiguity)
- Make expected outputs **deterministic** — avoid cases where multiple correct answers exist
- Use the same format consistently across all examples

## Troubleshooting

**"This notebook is designed for Google Colab"**
The notebook requires a Colab GPU runtime. Go to Runtime > Change runtime type > T4 GPU.

**"Only generated N examples. Need at least 20."**
The generator failed to produce enough valid examples. This usually means the prompt config has formatting issues. Check that your `INITIAL_PROMPT_CONFIG` clearly specifies the output format.

**JSON parse errors during data generation**
The generator sometimes wraps output in markdown code fences. The pipeline handles this automatically, but if it persists, add "Output ONLY raw JSON, no markdown" to your prompt config.

**Low baseline accuracy**
This is normal — the whole point is to improve from the baseline. If baseline is 0%, check that your `TASK_INSTRUCTION` matches what the validation set expects.

**Training loss doesn't decrease**
Try increasing `MAX_TRAINING_STEPS` or `LORA_RANK`. For very simple tasks, 30 steps may suffice; for complex tasks, try 100+.

**Researcher keeps proposing similar changes**
Increase `temperature` in the researcher call (currently 0.7) or switch to a more capable model (`claude-opus-4`).

## License

MIT
