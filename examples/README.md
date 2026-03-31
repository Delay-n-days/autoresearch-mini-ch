# 示例用途

此目录中的每个文件都定义了一个完整的用途，您可以插入 `autodata_research.ipynb`。每个文件都导出恰好 **4 个变量**：

| 变量 | 它控制什么 |
|----------|-----------------|
| `TASK_DESCRIPTION` | 告诉研究员代理任务是什么，以便它可以推理改进 |
| `TASK_INSTRUCTION` | 微调模型在推理时接收的提示词（用户界面指令） |
| `VALIDATION_SET` | 10 个黄金输入/输出对，用于评分每个实验（对研究员隐藏） |
| `INITIAL_PROMPT_CONFIG` | 合成数据生成的初始指令（这是研究员迭代的内容） |

## 可用示例

| 文件 | 任务类型 | 描述 |
|------|-----------|-------------|
| `email_extraction.py` | 提取 | 从商业电子邮件提取结构化信息 |
| `customer_support_classification.py` | 分类 | 按类别、优先级和情感路由支持票证 |
| `sql_query_generation.py` | 代码生成 | 将自然语言问题转换为 SQL 查询 |
| `sentiment_analysis_with_reasoning.py` | 分析 + CoT | 用结构化推理分析产品评价 |

## 如何使用

### 使用模块化架构（推荐）

```python
from run import run_experiment_loop, load_task

task = load_task("examples/sentiment_analysis_with_reasoning.py")
history, best = run_experiment_loop(**task)
```

或从命令行：

```bash
python run.py --task examples/sentiment_analysis_with_reasoning.py
```

### 使用原始笔记本

1. **打开** Google Colab 中的 `autodata_research.ipynb`

2. **从此目录选择一个示例**并打开 `.py` 文件

3. **将 4 个变量复制**到笔记本中：
   - `TASK_DESCRIPTION` 和 `TASK_INSTRUCTION` → 粘贴到 **单元格："2. 定义您的任务"**
   - `VALIDATION_SET` → 粘贴到同一个单元格，替换现有验证集
   - `INITIAL_PROMPT_CONFIG` → 粘贴到 **单元格："3. 初始提示词配置"**

4. **运行所有单元格** — 实验循环将使用您的新任务

## 创建您自己的用途

使用这些示例作为模板。要创建您自己的：

1. **从任务描述开始。** 微调模型应该做什么？要具体。

2. **编写指令。** 这是用户将发送给模型的内容。保持简洁 — 模型在推理时为每个输入看到这个。

3. **创建 10-12 个验证示例。** 这是最重要的部分：
   - 包括 3-4 个简单示例（清晰、常见情况）
   - 包括 3-4 个中等示例（典型现实世界输入）
   - 包括 3-4 个困难示例（边界情况、歧义、不寻常格式）
   - 使预期输出确定性 — 避免有多个正确答案的情况
   - 在所有示例中使用一致的 JSON 格式

4. **编写初始提示词配置。** 告诉 Claude 如何生成训练数据：
   - 明确描述输出模式
   - 列出多样性指南（生成的数据应该涵盖什么多样性？）
   - 添加质量规则（什么是好与坏的示例？）
   - 指定确切格式：`{"instruction": "...", "input": "...", "output": "..."}`

## 提示

- 研究员代理从不看到 `VALIDATION_SET` — 它只获得精度分数。这防止了对验证示例的过度拟合。
- 从简单的 `INITIAL_PROMPT_CONFIG` 开始。研究员代理的工作是改进它。
- 如果您的基线精度很低（< 20%），您的任务对小型模型来说可能太难了，或者您的提示词配置可能有格式问题。
- 保持 `TASK_INSTRUCTION` 在您的提示词配置的指令字段和笔记本变量之间相同 — 不匹配会伤害精度。
