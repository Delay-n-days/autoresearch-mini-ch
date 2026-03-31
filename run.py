"""
AutoData 研究 — 入口点 + 实验循环

加载任务，从 program.md 读取研究员提示，运行
实验循环并追踪结果。等同于 Karpathy 的 autoresearch 中的编排器。

用法：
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
    """所有可调参数。合理的默认值，可通过 CLI 或构造函数覆盖。"""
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
    """导入任务文件，返回带 4 个必需变量的字典。"""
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
    """从 program.md 提取研究员系统提示。"""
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
    要求研究员代理提议下一个实验。
    返回 (description, new_prompt_config)。
    """
    history_text = "## 实验历史\n"
    if not experiment_history:
        history_text += "还没有实验。这将是第一次修改。\n"
        history_text += "基线（未修改的配置）尚未被测试。\n"
    else:
        history_text += "| # | 精度 | 状态 | 描述 |\n"
        history_text += "|---|----------|--------|-------------|\n"
        for exp in experiment_history:
            status = "保留" if exp.get("kept", False) else "放弃"
            history_text += f"| {exp['id']} | {exp['accuracy']:.1%} | {status} | {exp['description']} |\n"

        best = max(experiment_history, key=lambda x: x["accuracy"])
        history_text += f"\n到目前为止最佳：{best['accuracy']:.1%}（实验 {best['id']}：{best['description']}）\n"

        last = experiment_history[-1]
        if "eval_sample" in last:
            history_text += f"\n上一个实验评估详情：\n{last['eval_sample']}\n"

    response = client.messages.create(
        model=model,
        max_tokens=4096,
        temperature=0.7,
        system=researcher_prompt,
        messages=[{
            "role": "user",
            "content": f"""## 任务描述
{task_description}

{history_text}

## 当前提示词配置（产生了 {"最佳" if experiment_history else "基线"} 结果的配置）
```
{current_config}
```

基于实验历史，提议您对提示词配置的下一个修改。记住：进行一次有重点的更改，并解释您的假设。

输出具有"description"和"prompt_config"字段的有效 JSON。prompt_config 必须是完整的配置，而不是 diff。"""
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
    """将一行追加到 TSV 日志（Karpathy 风格）。"""
    file_exists = os.path.exists(path)
    fields = ["id", "accuracy", "training_loss", "kept", "description", "num_examples", "elapsed_s"]

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: experiment.get(k, "") for k in fields})


def plot_results(history: List[Dict]):
    """可视化实验结果，如 autoresearch progress.png。"""
    import matplotlib.pyplot as plt
    import numpy as np

    if not history:
        print("No results to plot.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("AutoData 研究 - 实验结果", fontsize=16, fontweight="bold")

    # --- 图表 1：实验间的精度 ---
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
    ax1.plot(ids, best_running, color="#2c3e50", linewidth=2, marker="o", markersize=4, label="到目前为止最佳")
    ax1.set_xlabel("实验 #")
    ax1.set_ylabel("精度")
    ax1.set_title("按实验的精度")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    # --- 图表 2：训练损失 ---
    ax2 = axes[0, 1]
    losses = [e["training_loss"] for e in history if e["training_loss"] > 0]
    loss_ids = [e["id"] for e in history if e["training_loss"] > 0]
    ax2.plot(loss_ids, losses, marker="s", color="#3498db", linewidth=1.5)
    ax2.set_xlabel("实验 #")
    ax2.set_ylabel("训练损失")
    ax2.set_title("训练损失")
    ax2.grid(alpha=0.3)

    # --- 图表 3：保留率 ---
    ax3 = axes[1, 0]
    kept = sum(1 for e in history if e["kept"])
    discarded = sum(1 for e in history if not e["kept"] and e["accuracy"] > 0)
    crashed = sum(1 for e in history if e["accuracy"] == 0 and e["id"] > 0)
    ax3.pie([kept, discarded, crashed],
            labels=[f"保留（{kept}）", f"放弃（{discarded}）", f"崩溃（{crashed}）"],
            colors=["#2ecc71", "#e74c3c", "#95a5a6"],
            autopct="%1.0f%%", startangle=90)
    ax3.set_title("实验结果")

    # --- 图表 4：结果表 ---
    ax4 = axes[1, 1]
    ax4.axis("off")
    table_data = []
    for e in history:
        status = "保留" if e["kept"] else ("崩溃" if e["accuracy"] == 0 and e["id"] > 0 else "放弃")
        desc = e["description"][:45] + "..." if len(e["description"]) > 45 else e["description"]
        table_data.append([e["id"], f"{e['accuracy']:.1%}", status, desc])

    if table_data:
        table = ax4.table(cellText=table_data,
                         colLabels=["#", "精度", "状态", "描述"],
                         cellLoc="left", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.auto_set_column_width([0, 1, 2, 3])
        for i, e in enumerate(history):
            color = "#d5f5e3" if e["kept"] else "#fadbd8" if e["accuracy"] > 0 else "#eaeded"
            for j in range(4):
                table[i + 1, j].set_facecolor(color)
    ax4.set_title("结果摘要", pad=20)

    plt.tight_layout()
    plt.savefig("autodata_results.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("结果已保存到 autodata_results.png")


def run_experiment_loop(
    task_description: str,
    task_instruction: str,
    validation_set: List[Dict],
    initial_prompt_config: str,
    config: ExperimentConfig = None,
    program_md: str = "program.md",
) -> Tuple[List[Dict], str]:
    """
    主自主实验循环。

    从 config + 任务参数构建 PipelineContext。
    从 program.md 加载研究员提示。
    运行基线，然后是 N 个实验。
    将每个结果记录到 results.tsv。
    返回 (experiment_history, best_config)。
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
    print("AUTODATA 研究 - 自主实验循环")
    print("=" * 70)
    print(f"基础模型：{config.base_model}")
    print(f"每个实验的示例：{config.examples_per_experiment}")
    print(f"训练步数：{config.max_training_steps}")
    print(f"总实验数：{config.num_experiments}")
    print("=" * 70)

    # ---- 实验 0：基线 ----
    print("\n" + "=" * 70)
    print("实验 0：基线（未修改的提示词配置）")
    print("=" * 70)

    try:
        t0 = time.time()

        print("\n[步骤 1/3] 生成合成数据...")
        training_data = generate_synthetic_data(current_config, config.examples_per_experiment, ctx)

        print("\n[步骤 2/3] 微调模型...")
        model, tokenizer, train_stats = finetune_model(training_data, ctx)

        print("\n[步骤 3/3] 评估...")
        accuracy, eval_results = evaluate_model(model, tokenizer, validation_set, ctx)

        elapsed = time.time() - t0
        print(f"\n基线结果：{accuracy:.1%} 精度，耗时 {elapsed:.0f}s")

        entry = {
            "id": 0,
            "description": "基线（未修改的提示词配置）",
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
        print(f"基线失败：{e}")
        traceback.print_exc()
        entry = {
            "id": 0, "description": "基线（崩溃）", "accuracy": 0.0,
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

    # ---- 实验循环 ----
    for exp_id in range(1, config.num_experiments + 1):
        print("\n" + "=" * 70)
        print(f"实验 {exp_id}/{config.num_experiments}")
        print("=" * 70)

        print("\n[研究员] 分析历史并提议下一个实验...")
        try:
            description, new_config = researcher_propose_experiment(
                experiment_history, best_config, task_description,
                researcher_prompt, client, config.researcher_model,
            )
            print(f"[研究员] 提议：{description}")
        except Exception as e:
            print(f"[研究员] 提议失败：{e}。使用当前配置进行重试。")
            description = "研究员失败 - 用当前配置重试"
            new_config = current_config

        try:
            t0 = time.time()

            print("\n[步骤 1/3] 使用修改后的提示词生成合成数据...")
            training_data = generate_synthetic_data(new_config, config.examples_per_experiment, ctx)

            if len(training_data) < 20:
                raise ValueError(f"只生成了 {len(training_data)} 个示例。需要至少 20 个。")

            print("\n[步骤 2/3] 微调模型...")
            model, tokenizer, train_stats = finetune_model(training_data, ctx)

            print("\n[步骤 3/3] 在验证集上评估...")
            accuracy, eval_results = evaluate_model(model, tokenizer, validation_set, ctx)

            elapsed = time.time() - t0

            kept = accuracy > best_accuracy
            status = "保留" if kept else "放弃"
            delta = accuracy - best_accuracy

            print(f"\n{'>>>' if kept else '---'} 结果：{accuracy:.1%}（{'+'if delta >= 0 else ''}{delta:.1%}）-> {status}")

            if kept:
                best_accuracy = accuracy
                best_config = new_config
                print(f"    新最佳！精度提升到 {best_accuracy:.1%}")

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
            print(f"\n--- 实验崩溃：{e}")
            traceback.print_exc()
            entry = {
                "id": exp_id,
                "description": f"{description}（崩溃：{str(e)[:50]}）",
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

        print(f"\n--- 进度：{exp_id}/{config.num_experiments} 个实验 | "
              f"最佳：{best_accuracy:.1%} | "
              f"保留：{sum(1 for e in experiment_history if e['kept'])}/{len(experiment_history)}")

    # ---- 最终摘要 ----
    print("\n" + "=" * 70)
    print("实验循环完成")
    print("=" * 70)
    print(f"总实验数：{len(experiment_history)}")
    print(f"保留：{sum(1 for e in experiment_history if e['kept'])}")
    print(f"最佳精度：{best_accuracy:.1%}")
    best_exp = max(experiment_history, key=lambda x: x["accuracy"])
    print(f"最佳实验：#{best_exp['id']} - {best_exp['description']}")

    # 保存最佳配置和历史
    with open("best_prompt_config.md", "w") as f:
        f.write(best_config)
    print("\n最佳配置已保存到 best_prompt_config.md")

    slim_history = [{k: v for k, v in e.items() if k != "config"} for e in experiment_history]
    with open("experiment_history.json", "w") as f:
        json.dump(slim_history, f, indent=2)
    print("实验历史已保存到 experiment_history.json")

    return experiment_history, best_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AutoData 研究 — 自主合成数据优化",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--task", required=True, help="任务文件的路径（例如 examples/email_extraction.py）")
    parser.add_argument("--experiments", type=int, default=15, help="要运行的实验次数")
    parser.add_argument("--examples-per-experiment", type=int, default=100, help="每个实验的合成示例数")
    parser.add_argument("--base-model", default="unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit", help="要微调的基础模型")
    parser.add_argument("--researcher-model", default="claude-sonnet-4-5-20250514", help="研究员代理的 Claude 模型")
    parser.add_argument("--generator-model", default="claude-sonnet-4-5-20250514", help="数据生成的 Claude 模型")
    parser.add_argument("--judge-model", default="claude-haiku-4-5-20251001", help="评估判断的 Claude 模型")
    parser.add_argument("--max-training-steps", type=int, default=60, help="每个实验的 LoRA 微调步数")
    parser.add_argument("--max-seq-length", type=int, default=1024, help="最大令牌序列长度")
    parser.add_argument("--lora-rank", type=int, default=16, help="LoRA 适配器等级")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="训练学习率")
    parser.add_argument("--eval-mode", choices=["llm_judge", "field_overlap"], default="llm_judge", help="评估方法")
    parser.add_argument("--program-md", default="program.md", help="program.md 的路径")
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
