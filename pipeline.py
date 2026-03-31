"""
AutoData 研究的固定基础设施。
等同于 Karpathy 的 prepare.py — 不在实验间更改。

包含：数据生成、微调、评估、评分函数。
所有全局变量被替换为传递到每个函数的 PipelineContext。
"""

import os
import json
import time
import re
from typing import List, Dict, Tuple
from dataclasses import dataclass

import anthropic


@dataclass
class PipelineContext:
    """替换所有全局变量。传递到每个管道函数。"""
    client: anthropic.Anthropic
    base_model: str
    generator_model: str
    judge_model: str
    task_instruction: str
    max_seq_length: int
    lora_rank: int
    learning_rate: float
    max_training_steps: int
    eval_mode: str


def generate_synthetic_data(prompt_config: str, num_examples: int, ctx: PipelineContext) -> List[Dict]:
    """
    使用 Claude 生成合成训练数据。
    这等同于 autoresearch 中"运行 train.py"，
    但我们不是训练，而是生成训练数据。
    """
    batch_size = 10
    all_examples = []
    num_batches = (num_examples + batch_size - 1) // batch_size

    for batch_idx in range(num_batches):
        remaining = min(batch_size, num_examples - len(all_examples))
        if remaining <= 0:
            break

        try:
            response = ctx.client.messages.create(
                model=ctx.generator_model,
                max_tokens=8192,
                temperature=0.95,
                system="您是合成数据生成器。仅输出有效的 JSON 数组。无 markdown、无说明、无代码栅栏。",
                messages=[{
                    "role": "user",
                    "content": f"""使用以下数据生成配置，生成恰好 {remaining} 个训练示例。

{prompt_config}

关键：仅输出 {remaining} 个示例对象的 JSON 数组。每个对象必须有"instruction"、"input"和"output"字段。"output"字段必须是有效的 JSON 字符串（不是嵌套对象）。

这是 {num_batches} 中的第 {batch_idx + 1} 批。确保此批涵盖不同的情景。{"关注边界情况和不寻常的格式。" if batch_idx > num_batches // 2 else "关注常见的、代表性的示例。"}"""
                }]
            )

            text = response.content[0].text.strip()
            text = re.sub(r'^```(?:json)?\s*', '', text)
            text = re.sub(r'\s*```$', '', text)

            examples = json.loads(text)
            if isinstance(examples, list):
                all_examples.extend(examples[:remaining])
            elif isinstance(examples, dict):
                all_examples.append(examples)

            print(f"  批次 {batch_idx + 1}/{num_batches}：生成了 {len(examples)} 个示例")

        except json.JSONDecodeError as e:
            print(f"  批次 {batch_idx + 1}：JSON 解析错误 - {e}")
            try:
                match = re.search(r'\[.*\]', text, re.DOTALL)
                if match:
                    examples = json.loads(match.group())
                    all_examples.extend(examples[:remaining])
                    print(f"    从部分响应恢复了 {len(examples)} 个示例")
            except Exception:
                print(f"    无法恢复。跳过批次。")
                continue
        except Exception as e:
            print(f"  批次 {batch_idx + 1}：错误 - {e}")
            continue

    print(f"  总共生成：{len(all_examples)} 个示例")
    return all_examples


def finetune_model(training_data: List[Dict], ctx: PipelineContext) -> tuple:
    """
    使用 Unsloth 和 LoRA 微调小型模型。
    返回 (model, tokenizer, train_stats)。
    """
    import torch
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template
    from trl import SFTConfig, SFTTrainer
    from datasets import Dataset

    print(f"  加载基础模型：{ctx.base_model}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=ctx.base_model,
        max_seq_length=ctx.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=ctx.lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=ctx.lora_rank,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    if "qwen" in ctx.base_model.lower():
        template = "qwen-2.5"
    elif "llama" in ctx.base_model.lower():
        template = "llama-3.1"
    elif "gemma" in ctx.base_model.lower():
        template = "gemma"
    else:
        template = "chatml"

    tokenizer = get_chat_template(tokenizer, chat_template=template)

    formatted = []
    for ex in training_data:
        try:
            instruction = ex.get("instruction", ctx.task_instruction)
            inp = ex.get("input", "")
            out = ex.get("output", "")
            if isinstance(out, dict):
                out = json.dumps(out, ensure_ascii=False)

            user_content = f"{instruction}\n\n{inp}" if inp else instruction
            messages = [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": out}
            ]
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            formatted.append({"text": text})
        except Exception:
            continue

    if len(formatted) < 10:
        raise ValueError(f"Only {len(formatted)} valid examples after formatting. Need at least 10.")

    print(f"  格式化了 {len(formatted)} 个训练示例")
    dataset = Dataset.from_list(formatted)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=ctx.max_seq_length,
        packing=True,
        args=SFTConfig(
            per_device_train_batch_size=4,
            gradient_accumulation_steps=2,
            warmup_steps=5,
            max_steps=ctx.max_training_steps,
            learning_rate=ctx.learning_rate,
            logging_steps=10,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=42,
            output_dir="outputs",
            report_to="none",
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
        ),
    )

    print(f"  为 {ctx.max_training_steps} 步训练...")
    t0 = time.time()
    stats = trainer.train()
    train_time = time.time() - t0
    print(f"  训练在 {train_time:.1f}s 中完成。损失：{stats.training_loss:.4f}")

    return model, tokenizer, {"training_loss": stats.training_loss, "train_time_s": train_time}


def evaluate_model(model, tokenizer, validation_set: List[Dict], ctx: PipelineContext) -> Tuple[float, List[Dict]]:
    """
    在隐藏的验证集上评估微调后的模型。
    返回 (accuracy, detailed_results)。
    """
    import torch
    from unsloth import FastLanguageModel
    FastLanguageModel.for_inference(model)

    if "qwen" in ctx.base_model.lower():
        template = "qwen-2.5"
    elif "llama" in ctx.base_model.lower():
        template = "llama-3.1"
    elif "gemma" in ctx.base_model.lower():
        template = "gemma"
    else:
        template = "chatml"

    results = []
    scores = []

    for i, example in enumerate(validation_set):
        messages = [
            {"role": "user", "content": f"{ctx.task_instruction}\n\n{example['input']}"}
        ]
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer([input_text], return_tensors="pt").to("cuda")

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                use_cache=True,
                temperature=0.1,
                do_sample=True,
            )

        input_len = inputs["input_ids"].shape[1]
        model_output = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()

        if ctx.eval_mode == "llm_judge":
            score, reason = llm_judge_score(model_output, example["expected_output"], ctx)
        else:
            score, reason = field_overlap_score(model_output, example["expected_output"])

        scores.append(score)
        results.append({
            "input_preview": example["input"][:80] + "...",
            "model_output": model_output[:200],
            "score": score,
            "reason": reason,
        })

    accuracy = sum(scores) / len(scores) if scores else 0.0
    print(f"  评估：{accuracy:.1%} 精度（{sum(1 for s in scores if s >= 0.7)}/{len(scores)} 好）")
    return accuracy, results


def llm_judge_score(model_output: str, expected_output: str, ctx: PipelineContext) -> Tuple[float, str]:
    """使用 Claude 判断输出质量。返回 (score, reason)。"""
    try:
        response = ctx.client.messages.create(
            model=ctx.judge_model,
            max_tokens=200,
            temperature=0.0,
            messages=[{
                "role": "user",
                "content": f"""比较结构化信息提取任务的模型提取与预期提取。

预期输出：
{expected_output}

模型输出：
{model_output}

从 0.0 到 1.0 评分：
- 1.0：所有关键字段正确且值准确
- 0.75：大多数字段正确，值差异较小
- 0.5：某些字段正确，某些缺失或错误
- 0.25：几个字段正确，大多数错误
- 0.0：完全错误、无法解析或为空

仅输出有效的 JSON：{{"score": <float>, "reason": "<15 个单词最多>"}}"""
            }]
        )
        text = response.content[0].text.strip()
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
        result = json.loads(text)
        return float(result["score"]), result.get("reason", "")
    except Exception:
        return field_overlap_score(model_output, expected_output)


def field_overlap_score(model_output: str, expected_output: str) -> Tuple[float, str]:
    """计算模型输出和预期输出之间的字段重叠。纯函数。"""
    try:
        model_json = json.loads(model_output)
        expected_json = json.loads(expected_output)
    except json.JSONDecodeError:
        try:
            match = re.search(r'\{.*\}', model_output, re.DOTALL)
            if match:
                model_json = json.loads(match.group())
                expected_json = json.loads(expected_output)
            else:
                return 0.0, "无法将模型输出解析为 JSON"
        except Exception:
            return 0.0, "无法将模型输出解析为 JSON"

    expected_keys = set(expected_json.keys())
    model_keys = set(model_json.keys())
    if not expected_keys:
        return 1.0 if not model_keys else 0.5, "预期输出为空"

    correct_keys = expected_keys & model_keys
    key_score = len(correct_keys) / len(expected_keys)

    value_scores = []
    for key in correct_keys:
        if str(model_json[key]).strip().lower() == str(expected_json[key]).strip().lower():
            value_scores.append(1.0)
        elif str(expected_json[key]).lower() in str(model_json[key]).lower():
            value_scores.append(0.7)
        else:
            value_scores.append(0.3)

    value_score = sum(value_scores) / len(value_scores) if value_scores else 0
    final_score = 0.5 * key_score + 0.5 * value_score
    return round(final_score, 2), f"{len(correct_keys)}/{len(expected_keys)} 个关键字匹配"
