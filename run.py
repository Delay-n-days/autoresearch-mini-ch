"""
AutoData Research — Entry Point + Experiment Loop

Loads a task, reads program.md for the researcher prompt, runs the
experiment loop, and tracks results. Equivalent to the orchestrator
in Karpathy's autoresearch.

Usage:
    python run.py --task examples/email_extraction.py
    python run.py --task examples/email_extraction.py --experiments 5 --examples-per-experiment 50
"""

import os
import re
import gc
import json
import csv
import time
import argparse
import importlib.util
import traceback
from typing import List, Dict, Tuple
from dataclasses import dataclass, field, asdict

import anthropic

from pipeline import PipelineContext, generate_synthetic_data, finetune_model, evaluate_model


@dataclass
class ExperimentConfig:
    """All tunable settings. Sensible defaults, overridable via CLI or constructor."""
    base_model: str = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"
    researcher_model: str = "claude-sonnet-4-5-20250514"
    generator_model: str = "claude-sonnet-4-5-20250514"
    judge_model: str = "claude-haiku-4-5-20251001"
    num_experiments: int = 15
    examples_per_experiment: int = 100
    max_training_steps: int = 60
    max_seq_length: int = 1024
    lora_rank: int = 16
    learning_rate: float = 2e-4
    eval_mode: str = "llm_judge"


def load_task(path: str) -> dict:
    """Import a task file, return dict with the 4 required variables."""
    spec = importlib.util.spec_from_file_location("task", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    required = ["TASK_DESCRIPTION", "TASK_INSTRUCTION", "VALIDATION_SET", "INITIAL_PROMPT_CONFIG"]
    missing = [v for v in required if not hasattr(mod, v)]
    if missing:
        raise ValueError(f"Task file {path} is missing required variables: {missing}")

    return {
        "task_description": mod.TASK_DESCRIPTION,
        "task_instruction": mod.TASK_INSTRUCTION,
        "validation_set": mod.VALIDATION_SET,
        "initial_prompt_config": mod.INITIAL_PROMPT_CONFIG,
    }


def load_researcher_prompt(path: str = "program.md") -> str:
    """Extract researcher system prompt from program.md."""
    text = open(path).read()
    match = re.search(r'```researcher-system-prompt\n(.*?)\n```', text, re.DOTALL)
    if not match:
        raise ValueError(f"Could not find ```researcher-system-prompt``` block in {path}")
    return match.group(1)


def researcher_propose_experiment(
    experiment_history: List[Dict],
    current_config: str,
    task_description: str,
    researcher_prompt: str,
    client: anthropic.Anthropic,
    model: str,
) -> Tuple[str, str]:
    """
    Ask the researcher agent to propose the next experiment.
    Returns (description, new_prompt_config).
    """
    history_text = "## Experiment History\n"
    if not experiment_history:
        history_text += "No experiments yet. This will be the first modification.\n"
        history_text += "The baseline (unmodified config) has not been tested yet.\n"
    else:
        history_text += "| # | Accuracy | Status | Description |\n"
        history_text += "|---|----------|--------|-------------|\n"
        for exp in experiment_history:
            status = "KEEP" if exp.get("kept", False) else "DISCARD"
            history_text += f"| {exp['id']} | {exp['accuracy']:.1%} | {status} | {exp['description']} |\n"

        best = max(experiment_history, key=lambda x: x["accuracy"])
        history_text += f"\nBest so far: {best['accuracy']:.1%} (Experiment {best['id']}: {best['description']})\n"

        last = experiment_history[-1]
        if "eval_sample" in last:
            history_text += f"\nLast experiment eval details:\n{last['eval_sample']}\n"

    response = client.messages.create(
        model=model,
        max_tokens=4096,
        temperature=0.7,
        system=researcher_prompt,
        messages=[{
            "role": "user",
            "content": f"""## Task Description
{task_description}

{history_text}

## Current Prompt Configuration (the one that produced the {"best" if experiment_history else "baseline"} result)
```
{current_config}
```

Based on the experiment history, propose your next modification to the prompt configuration. Remember: make ONE focused change, and explain your hypothesis.

Output valid JSON with "description" and "prompt_config" fields. The prompt_config must be the COMPLETE configuration, not a diff."""
        }]
    )

    text = response.content[0].text.strip()
    text = re.sub(r'^```(?:json)?\s*', '', text)
    text = re.sub(r'\s*```$', '', text)

    try:
        result = json.loads(text)
        return result["description"], result["prompt_config"]
    except (json.JSONDecodeError, KeyError) as e:
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            result = json.loads(match.group())
            return result["description"], result["prompt_config"]
        raise ValueError(f"Could not parse researcher response: {e}")


def log_result(experiment: dict, path: str = "results.tsv"):
    """Append one row to TSV log (Karpathy-style)."""
    file_exists = os.path.exists(path)
    fields = ["id", "accuracy", "training_loss", "kept", "description", "num_examples", "elapsed_s"]

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: experiment.get(k, "") for k in fields})


def plot_results(history: List[Dict]):
    """Visualize experiment results like autoresearch progress.png."""
    import matplotlib.pyplot as plt
    import numpy as np

    if not history:
        print("No results to plot.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("AutoData Research - Experiment Results", fontsize=16, fontweight="bold")

    # --- Plot 1: Accuracy over experiments ---
    ax1 = axes[0, 0]
    ids = [e["id"] for e in history]
    accs = [e["accuracy"] for e in history]
    colors = ["#2ecc71" if e["kept"] else "#e74c3c" if e["accuracy"] > 0 else "#95a5a6"
              for e in history]

    ax1.bar(ids, accs, color=colors, alpha=0.7, edgecolor="white")
    best_running = []
    current_best = 0
    for e in history:
        if e["kept"]:
            current_best = max(current_best, e["accuracy"])
        best_running.append(current_best)
    ax1.plot(ids, best_running, color="#2c3e50", linewidth=2, marker="o", markersize=4, label="Best so far")
    ax1.set_xlabel("Experiment #")
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Accuracy by Experiment")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    # --- Plot 2: Training loss ---
    ax2 = axes[0, 1]
    losses = [e["training_loss"] for e in history if e["training_loss"] > 0]
    loss_ids = [e["id"] for e in history if e["training_loss"] > 0]
    ax2.plot(loss_ids, losses, marker="s", color="#3498db", linewidth=1.5)
    ax2.set_xlabel("Experiment #")
    ax2.set_ylabel("Training Loss")
    ax2.set_title("Training Loss")
    ax2.grid(alpha=0.3)

    # --- Plot 3: Keep rate ---
    ax3 = axes[1, 0]
    kept = sum(1 for e in history if e["kept"])
    discarded = sum(1 for e in history if not e["kept"] and e["accuracy"] > 0)
    crashed = sum(1 for e in history if e["accuracy"] == 0 and e["id"] > 0)
    ax3.pie([kept, discarded, crashed],
            labels=[f"Kept ({kept})", f"Discarded ({discarded})", f"Crashed ({crashed})"],
            colors=["#2ecc71", "#e74c3c", "#95a5a6"],
            autopct="%1.0f%%", startangle=90)
    ax3.set_title("Experiment Outcomes")

    # --- Plot 4: Results table ---
    ax4 = axes[1, 1]
    ax4.axis("off")
    table_data = []
    for e in history:
        status = "KEEP" if e["kept"] else ("CRASH" if e["accuracy"] == 0 and e["id"] > 0 else "DISCARD")
        desc = e["description"][:45] + "..." if len(e["description"]) > 45 else e["description"]
        table_data.append([e["id"], f"{e['accuracy']:.1%}", status, desc])

    if table_data:
        table = ax4.table(cellText=table_data,
                         colLabels=["#", "Accuracy", "Status", "Description"],
                         cellLoc="left", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.auto_set_column_width([0, 1, 2, 3])
        for i, e in enumerate(history):
            color = "#d5f5e3" if e["kept"] else "#fadbd8" if e["accuracy"] > 0 else "#eaeded"
            for j in range(4):
                table[i + 1, j].set_facecolor(color)
    ax4.set_title("Results Summary", pad=20)

    plt.tight_layout()
    plt.savefig("autodata_results.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Results saved to autodata_results.png")


def run_experiment_loop(
    task_description: str,
    task_instruction: str,
    validation_set: List[Dict],
    initial_prompt_config: str,
    config: ExperimentConfig = None,
    program_md: str = "program.md",
) -> Tuple[List[Dict], str]:
    """
    Main autonomous experiment loop.

    Builds PipelineContext from config + task params.
    Loads researcher prompt from program.md.
    Runs baseline, then N experiments.
    Logs each result to results.tsv.
    Returns (experiment_history, best_config).
    """
    import torch

    if config is None:
        config = ExperimentConfig()

    client = anthropic.Anthropic()
    researcher_prompt = load_researcher_prompt(program_md)

    ctx = PipelineContext(
        client=client,
        base_model=config.base_model,
        generator_model=config.generator_model,
        judge_model=config.judge_model,
        task_instruction=task_instruction,
        max_seq_length=config.max_seq_length,
        lora_rank=config.lora_rank,
        learning_rate=config.learning_rate,
        max_training_steps=config.max_training_steps,
        eval_mode=config.eval_mode,
    )

    experiment_history = []
    current_config = initial_prompt_config
    best_accuracy = 0.0
    best_config = current_config

    print("=" * 70)
    print("AUTODATA RESEARCH - Autonomous Experiment Loop")
    print("=" * 70)
    print(f"Base model: {config.base_model}")
    print(f"Examples per experiment: {config.examples_per_experiment}")
    print(f"Training steps: {config.max_training_steps}")
    print(f"Total experiments: {config.num_experiments}")
    print("=" * 70)

    # ---- Experiment 0: Baseline ----
    print("\n" + "=" * 70)
    print("EXPERIMENT 0: BASELINE (unmodified prompt config)")
    print("=" * 70)

    try:
        t0 = time.time()

        print("\n[Step 1/3] Generating synthetic data...")
        training_data = generate_synthetic_data(current_config, config.examples_per_experiment, ctx)

        print("\n[Step 2/3] Fine-tuning model...")
        model, tokenizer, train_stats = finetune_model(training_data, ctx)

        print("\n[Step 3/3] Evaluating...")
        accuracy, eval_results = evaluate_model(model, tokenizer, validation_set, ctx)

        elapsed = time.time() - t0
        print(f"\nBASELINE RESULT: {accuracy:.1%} accuracy in {elapsed:.0f}s")

        entry = {
            "id": 0,
            "description": "Baseline (unmodified prompt config)",
            "accuracy": accuracy,
            "training_loss": train_stats["training_loss"],
            "kept": True,
            "config": current_config,
            "elapsed_s": elapsed,
            "num_examples": len(training_data),
            "eval_sample": json.dumps(eval_results[:3], indent=2)[:500],
        }
        experiment_history.append(entry)
        log_result(entry)
        best_accuracy = accuracy
        best_config = current_config

    except Exception as e:
        print(f"BASELINE FAILED: {e}")
        traceback.print_exc()
        entry = {
            "id": 0, "description": "Baseline (CRASHED)", "accuracy": 0.0,
            "training_loss": 0, "kept": False, "config": current_config,
            "elapsed_s": 0, "num_examples": 0,
        }
        experiment_history.append(entry)
        log_result(entry)
    finally:
        try:
            del model, tokenizer
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()

    # ---- Experiment Loop ----
    for exp_id in range(1, config.num_experiments + 1):
        print("\n" + "=" * 70)
        print(f"EXPERIMENT {exp_id}/{config.num_experiments}")
        print("=" * 70)

        print("\n[Researcher] Analyzing history and proposing next experiment...")
        try:
            description, new_config = researcher_propose_experiment(
                experiment_history, best_config, task_description,
                researcher_prompt, client, config.researcher_model,
            )
            print(f"[Researcher] Proposal: {description}")
        except Exception as e:
            print(f"[Researcher] Failed to propose: {e}. Using current config with minor variation.")
            description = "Researcher failed - retrying with current config"
            new_config = current_config

        try:
            t0 = time.time()

            print("\n[Step 1/3] Generating synthetic data with modified prompt...")
            training_data = generate_synthetic_data(new_config, config.examples_per_experiment, ctx)

            if len(training_data) < 20:
                raise ValueError(f"Only generated {len(training_data)} examples. Need at least 20.")

            print("\n[Step 2/3] Fine-tuning model...")
            model, tokenizer, train_stats = finetune_model(training_data, ctx)

            print("\n[Step 3/3] Evaluating on validation set...")
            accuracy, eval_results = evaluate_model(model, tokenizer, validation_set, ctx)

            elapsed = time.time() - t0

            kept = accuracy > best_accuracy
            status = "KEEP" if kept else "DISCARD"
            delta = accuracy - best_accuracy

            print(f"\n{'>>>' if kept else '---'} Result: {accuracy:.1%} ({'+' if delta >= 0 else ''}{delta:.1%}) -> {status}")

            if kept:
                best_accuracy = accuracy
                best_config = new_config
                print(f"    NEW BEST! Accuracy improved to {best_accuracy:.1%}")

            entry = {
                "id": exp_id,
                "description": description,
                "accuracy": accuracy,
                "training_loss": train_stats["training_loss"],
                "kept": kept,
                "config": new_config,
                "elapsed_s": elapsed,
                "num_examples": len(training_data),
                "eval_sample": json.dumps(eval_results[:3], indent=2)[:500],
            }
            experiment_history.append(entry)
            log_result(entry)

        except Exception as e:
            print(f"\n--- EXPERIMENT CRASHED: {e}")
            traceback.print_exc()
            entry = {
                "id": exp_id,
                "description": f"{description} (CRASHED: {str(e)[:50]})",
                "accuracy": 0.0,
                "training_loss": 0,
                "kept": False,
                "config": new_config,
                "elapsed_s": 0,
                "num_examples": 0,
            }
            experiment_history.append(entry)
            log_result(entry)
        finally:
            try:
                del model, tokenizer
            except Exception:
                pass
            gc.collect()
            torch.cuda.empty_cache()

        print(f"\n--- Progress: {exp_id}/{config.num_experiments} experiments | "
              f"Best: {best_accuracy:.1%} | "
              f"Kept: {sum(1 for e in experiment_history if e['kept'])}/{len(experiment_history)}")

    # ---- Final Summary ----
    print("\n" + "=" * 70)
    print("EXPERIMENT LOOP COMPLETE")
    print("=" * 70)
    print(f"Total experiments: {len(experiment_history)}")
    print(f"Kept: {sum(1 for e in experiment_history if e['kept'])}")
    print(f"Best accuracy: {best_accuracy:.1%}")
    best_exp = max(experiment_history, key=lambda x: x["accuracy"])
    print(f"Best experiment: #{best_exp['id']} - {best_exp['description']}")

    # Save best config and history
    with open("best_prompt_config.md", "w") as f:
        f.write(best_config)
    print("\nSaved best config to best_prompt_config.md")

    slim_history = [{k: v for k, v in e.items() if k != "config"} for e in experiment_history]
    with open("experiment_history.json", "w") as f:
        json.dump(slim_history, f, indent=2)
    print("Saved experiment history to experiment_history.json")

    return experiment_history, best_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AutoData Research — Autonomous Synthetic Data Optimization",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--task", required=True, help="Path to task file (e.g. examples/email_extraction.py)")
    parser.add_argument("--experiments", type=int, default=15, help="Number of experiments to run")
    parser.add_argument("--examples-per-experiment", type=int, default=100, help="Synthetic examples per experiment")
    parser.add_argument("--base-model", default="unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit", help="Base model to fine-tune")
    parser.add_argument("--researcher-model", default="claude-sonnet-4-5-20250514", help="Claude model for researcher agent")
    parser.add_argument("--generator-model", default="claude-sonnet-4-5-20250514", help="Claude model for data generation")
    parser.add_argument("--judge-model", default="claude-haiku-4-5-20251001", help="Claude model for evaluation judging")
    parser.add_argument("--max-training-steps", type=int, default=60, help="LoRA fine-tuning steps per experiment")
    parser.add_argument("--max-seq-length", type=int, default=1024, help="Maximum token sequence length")
    parser.add_argument("--lora-rank", type=int, default=16, help="LoRA adapter rank")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="Training learning rate")
    parser.add_argument("--eval-mode", choices=["llm_judge", "field_overlap"], default="llm_judge", help="Evaluation method")
    parser.add_argument("--program-md", default="program.md", help="Path to program.md")
    args = parser.parse_args()

    os.environ.setdefault("ANTHROPIC_API_KEY", "")

    task = load_task(args.task)
    config = ExperimentConfig(
        base_model=args.base_model,
        researcher_model=args.researcher_model,
        generator_model=args.generator_model,
        judge_model=args.judge_model,
        num_experiments=args.experiments,
        examples_per_experiment=args.examples_per_experiment,
        max_training_steps=args.max_training_steps,
        max_seq_length=args.max_seq_length,
        lora_rank=args.lora_rank,
        learning_rate=args.learning_rate,
        eval_mode=args.eval_mode,
    )

    history, best = run_experiment_loop(**task, config=config, program_md=args.program_md)
    plot_results(history)
