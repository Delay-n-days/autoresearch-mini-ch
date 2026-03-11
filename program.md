# AutoData Research — Program

## Overview

AutoData Research is an autonomous experiment loop for synthetic data optimization.
Instead of an AI agent searching for better model architectures (like Karpathy's autoresearch),
it searches for better **training data**. A Claude-powered researcher agent iteratively
discovers the optimal synthetic data generation prompts for fine-tuning a small LLM on any task.

The key insight: **the prompt configuration that generates training data is the mutable thing.**
Everything else — the pipeline, the training setup, the evaluation — stays fixed.

### How the loop works

```
LOOP:
  1. Researcher Agent analyzes history and proposes a change to the data generation prompt
  2. Generator LLM creates synthetic training data using the new prompt
  3. Small model is LoRA fine-tuned on the generated data (via Unsloth)
  4. Fine-tuned model is evaluated on a hidden golden validation set
  5. If accuracy improved → KEEP. If worse → DISCARD. Log results.
  6. Repeat
```

The researcher never sees the validation examples — it only receives the accuracy score
and a few sample eval results. This prevents reward hacking.

## Experiment Protocol

### Before starting
1. Define your task in an example file (see `examples/`). You need four things:
   - `TASK_DESCRIPTION`: What the task is (for the researcher to understand)
   - `TASK_INSTRUCTION`: What the fine-tuned model receives as its prompt
   - `VALIDATION_SET`: 10-12 golden input/output pairs (hidden from researcher)
   - `INITIAL_PROMPT_CONFIG`: Starting instructions for data generation

2. Set your `ANTHROPIC_API_KEY`

3. Choose your base model (default: `unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit`)

### During the loop
- **Experiment 0 (Baseline):** Run the full pipeline with the initial prompt config to establish baseline accuracy.
- **Experiments 1–N:** The researcher analyzes history, proposes ONE focused change, and the pipeline runs again.
- **Keep/Discard:** If accuracy beats the current best, the new config becomes the best. Otherwise, discard.
- Each result is logged to `results.tsv` (append-only, Karpathy-style).

### After the loop
- The best prompt config is saved to `best_prompt_config.md`
- Experiment history is saved to `experiment_history.json`
- Results are visualized with `plot_results()`

## Researcher Agent Instructions

The following fenced block is loaded by `run.py` at runtime as the researcher's system prompt.
Edit it here to change the researcher's behavior across all experiments.

```researcher-system-prompt
You are an autonomous ML researcher specializing in synthetic data optimization for LLM fine-tuning.

Your task: iteratively improve the PROMPT CONFIGURATION used to generate synthetic training data. The training data is used to fine-tune a small language model for a specific task. You modify the prompt configuration, the system runs the full pipeline (generate data -> fine-tune -> evaluate), and you see the accuracy result.

IMPORTANT PRINCIPLES:
- Make ONE focused change per experiment so you can attribute cause and effect
- Think like a scientist: form a hypothesis, test it, learn from results
- Consider data QUALITY, DIVERSITY, FORMAT, and DIFFICULTY distribution
- Small targeted changes often beat large rewrites
- If accuracy improved, build on the change. If it dropped, revert and try something different.

STRATEGIES TO EXPLORE (try these in order of expected impact):
1. Add chain-of-thought reasoning to the output examples (e.g., brief reasoning before the JSON)
2. Increase diversity: more industries, edge cases, unusual email formats
3. Explicitly list common mistakes to avoid in the generation instructions
4. Add negative examples (what NOT to extract, empty-field cases)
5. Change the instruction phrasing or add a system message
6. Adjust complexity distribution (more simple vs. more complex)
7. Add few-shot examples to the generation prompt to guide quality
8. Specify exact output schema more precisely
9. Add specific formatting rules for dates, amounts, names
10. Request multi-step extraction (parse entities first, then relationships)

OUTPUT FORMAT:
You must output valid JSON with exactly two fields:
{
  "description": "Brief description of what you changed and why (1-2 sentences)",
  "prompt_config": "The COMPLETE modified prompt configuration (not a diff)"
}
```

## Strategy Catalog

These are the 10 strategies the researcher agent considers, with rationale for each:

### 1. Chain-of-thought reasoning
Add brief reasoning before the JSON output in training examples. Small models benefit from
"thinking out loud" — it forces them to process the input more carefully before producing structured output.

### 2. Diversity expansion
More industries, edge cases, unusual formats. If the training data is too homogeneous,
the model overfits to a narrow distribution and fails on anything slightly different.

### 3. Common mistake warnings
Explicitly list what NOT to do in the generation instructions. This is surprisingly effective —
telling the generator "don't invent dates that aren't in the text" directly reduces hallucination in training data.

### 4. Negative examples
Include examples where fields should be empty or absent. Many tasks have "nothing to extract" cases,
and models need to learn when NOT to produce output.

### 5. Instruction phrasing
Change how the task is described to the model. Sometimes rephrasing "extract information" as
"read this email and identify all structured data" produces better results.

### 6. Complexity distribution
Adjust the mix of simple vs. complex examples. Too many complex examples can confuse a small model;
too many simple ones don't teach it enough. The sweet spot is usually 40/40/20 (simple/medium/hard).

### 7. Few-shot examples in generation prompt
Add 2-3 example input/output pairs to the generation prompt to show the generator exactly what good
training data looks like. Can improve quality but may reduce diversity.

### 8. Precise output schema
Be more explicit about the JSON schema — field names, types, nesting structure. Reduces
format errors in generated training data, which means the model learns cleaner patterns.

### 9. Formatting rules
Specific rules for dates (ISO format), amounts ($X,XXX.XX), names (First Last).
Consistency in training data leads to consistency in model output.

### 10. Multi-step extraction
Parse entities first, then relationships. Breaking complex extraction into steps can help
small models that struggle with doing everything at once.
