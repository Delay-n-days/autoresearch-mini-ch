"""
Fixed infrastructure for AutoData Research.
Equivalent to Karpathy's prepare.py — does NOT change between experiments.

Contains: data generation, fine-tuning, evaluation, scoring functions.
All globals replaced by PipelineContext passed to every function.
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
    """Replaces all globals. Passed to every pipeline function."""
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
    Generate synthetic training data using Claude.
    This is the equivalent of 'running train.py' in autoresearch,
    but instead of training, we're generating training DATA.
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
                system="You are a synthetic data generator. Output ONLY valid JSON arrays. No markdown, no explanation, no code fences.",
                messages=[{
                    "role": "user",
                    "content": f"""Using the following data generation configuration, generate exactly {remaining} training examples.

{prompt_config}

CRITICAL: Output ONLY a JSON array of {remaining} example objects. Each object must have "instruction", "input", and "output" fields. The "output" field must be a valid JSON STRING (not a nested object).

This is batch {batch_idx + 1} of {num_batches}. Ensure this batch covers DIFFERENT scenarios than typical examples. {"Focus on edge cases and unusual formats." if batch_idx > num_batches // 2 else "Focus on common, representative examples."}"""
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

            print(f"  Batch {batch_idx + 1}/{num_batches}: Generated {len(examples)} examples")

        except json.JSONDecodeError as e:
            print(f"  Batch {batch_idx + 1}: JSON parse error - {e}")
            try:
                match = re.search(r'\[.*\]', text, re.DOTALL)
                if match:
                    examples = json.loads(match.group())
                    all_examples.extend(examples[:remaining])
                    print(f"    Recovered {len(examples)} examples from partial response")
            except Exception:
                print(f"    Could not recover. Skipping batch.")
                continue
        except Exception as e:
            print(f"  Batch {batch_idx + 1}: Error - {e}")
            continue

    print(f"  Total generated: {len(all_examples)} examples")
    return all_examples


def finetune_model(training_data: List[Dict], ctx: PipelineContext) -> tuple:
    """
    Fine-tune a small model using Unsloth with LoRA.
    Returns (model, tokenizer, train_stats).
    """
    import torch
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template
    from trl import SFTConfig, SFTTrainer
    from datasets import Dataset

    print(f"  Loading base model: {ctx.base_model}")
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

    print(f"  Formatted {len(formatted)} training examples")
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

    print(f"  Training for {ctx.max_training_steps} steps...")
    t0 = time.time()
    stats = trainer.train()
    train_time = time.time() - t0
    print(f"  Training complete in {train_time:.1f}s. Loss: {stats.training_loss:.4f}")

    return model, tokenizer, {"training_loss": stats.training_loss, "train_time_s": train_time}


def evaluate_model(model, tokenizer, validation_set: List[Dict], ctx: PipelineContext) -> Tuple[float, List[Dict]]:
    """
    Evaluate the fine-tuned model on the hidden validation set.
    Returns (accuracy, detailed_results).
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
    print(f"  Evaluation: {accuracy:.1%} accuracy ({sum(1 for s in scores if s >= 0.7)}/{len(scores)} good)")
    return accuracy, results


def llm_judge_score(model_output: str, expected_output: str, ctx: PipelineContext) -> Tuple[float, str]:
    """Use Claude to judge output quality. Returns (score, reason)."""
    try:
        response = ctx.client.messages.create(
            model=ctx.judge_model,
            max_tokens=200,
            temperature=0.0,
            messages=[{
                "role": "user",
                "content": f"""Compare the model's extraction with the expected extraction for a structured information extraction task.

Expected output:
{expected_output}

Model output:
{model_output}

Score from 0.0 to 1.0:
- 1.0: All key fields correct with accurate values
- 0.75: Most fields correct, minor value differences
- 0.5: Some fields correct, some missing or wrong
- 0.25: Few correct fields, mostly wrong
- 0.0: Completely wrong, unparseable, or empty

Output ONLY valid JSON: {{"score": <float>, "reason": "<15 words max>"}}"""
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
    """Compute field overlap between model output and expected output. Pure function."""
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
                return 0.0, "Could not parse model output as JSON"
        except Exception:
            return 0.0, "Could not parse model output as JSON"

    expected_keys = set(expected_json.keys())
    model_keys = set(model_json.keys())
    if not expected_keys:
        return 1.0 if not model_keys else 0.5, "Empty expected output"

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
    return round(final_score, 2), f"{len(correct_keys)}/{len(expected_keys)} keys matched"
