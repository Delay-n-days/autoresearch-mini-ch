# Example Use Cases

Each file in this directory defines a complete use case you can plug into `autodata_research.ipynb`. Every file exports exactly **4 variables**:

| Variable | What it controls |
|----------|-----------------|
| `TASK_DESCRIPTION` | Tells the researcher agent what the task is, so it can reason about improvements |
| `TASK_INSTRUCTION` | The prompt the fine-tuned model receives at inference time (user-facing instruction) |
| `VALIDATION_SET` | 10 golden input/output pairs used to score each experiment (hidden from the researcher) |
| `INITIAL_PROMPT_CONFIG` | Starting instructions for synthetic data generation (this is what the researcher iterates on) |

## Available Examples

| File | Task Type | Description |
|------|-----------|-------------|
| `email_extraction.py` | Extraction | Extract structured info from business emails |
| `customer_support_classification.py` | Classification | Route support tickets by category, priority, and sentiment |
| `sql_query_generation.py` | Code generation | Convert natural language questions to SQL queries |
| `sentiment_analysis_with_reasoning.py` | Analysis + CoT | Analyze product reviews with structured reasoning |

## How to Use

### With the modular architecture (recommended)

```python
from run import run_experiment_loop, load_task

task = load_task("examples/sentiment_analysis_with_reasoning.py")
history, best = run_experiment_loop(**task)
```

Or from the command line:

```bash
python run.py --task examples/sentiment_analysis_with_reasoning.py
```

### With the original notebook

1. **Open** `autodata_research.ipynb` in Google Colab

2. **Pick an example** from this directory and open the `.py` file

3. **Copy the 4 variables** into the notebook:
   - `TASK_DESCRIPTION` and `TASK_INSTRUCTION` → paste into **Cell: "2. Define Your Task"**
   - `VALIDATION_SET` → paste into the same cell, replacing the existing validation set
   - `INITIAL_PROMPT_CONFIG` → paste into **Cell: "3. Initial Prompt Configuration"**

4. **Run all cells** — the experiment loop will use your new task

## Creating Your Own Use Case

Use these examples as templates. To create your own:

1. **Start with the task description.** What should the fine-tuned model do? Be specific.

2. **Write the instruction.** This is what users will send to the model. Keep it concise — the model sees this for every input at inference time.

3. **Create 10-12 validation examples.** This is the most important part:
   - Include 3-4 easy examples (clear-cut, common cases)
   - Include 3-4 medium examples (typical real-world inputs)
   - Include 3-4 hard examples (edge cases, ambiguity, unusual formats)
   - Make expected outputs deterministic — avoid cases with multiple valid answers
   - Use consistent JSON formatting across all examples

4. **Write the initial prompt config.** Tell Claude how to generate training data:
   - Describe the output schema explicitly
   - List diversity guidelines (what variety should the generated data cover?)
   - Add quality rules (what makes a good vs. bad example?)
   - Specify the exact format: `{"instruction": "...", "input": "...", "output": "..."}`

## Tips

- The researcher agent never sees `VALIDATION_SET` — it only gets accuracy scores. This prevents overfitting to the validation examples.
- Start with a simple `INITIAL_PROMPT_CONFIG`. The researcher agent's job is to improve it.
- If your baseline accuracy is very low (< 20%), your task might be too hard for the small model, or your prompt config may have formatting issues.
- Keep `TASK_INSTRUCTION` identical between your prompt config's instruction field and the notebook variable — mismatches hurt accuracy.
