"""
带推理的产品评价情感分析
==================================================
分析产品评价以提取情感、信心、优缺点，
和解释评估的简短推理链。

任务类型：分析 + 思维链推理
难度：困难（反讽、混合情感、技术细微差别）

输出字段：sentiment、confidence、pros、cons、reasoning

用法：将以下 4 个变量复制到 autodata_research.ipynb 的相应单元格中。
       详见 examples/README.md。
"""

TASK_DESCRIPTION = """
带结构化推理的产品评价情感分析。
给定一个产品评价，进行分析以确定总体情感，
信心分数、关键优缺点，并提供简短的推理链
解释评估。输出为具有以下字段的 JSON：sentiment、confidence、
pros、cons、reasoning。
"""

TASK_INSTRUCTION = "分析此产品评价。提取情感、信心、优缺点和推理为 JSON。"

VALIDATION_SET = [
    {
        "input": "Absolutely love this blender! It crushes ice like a dream, the motor is super powerful, and cleanup is a breeze. Best $89 I've ever spent. Already recommended it to three friends.",
        "expected_output": '{"sentiment": "positive", "confidence": 0.95, "pros": ["powerful motor", "crushes ice well", "easy cleanup", "good value"], "cons": [], "reasoning": "Uniformly enthusiastic review with specific praise for multiple features. Strong purchase satisfaction and active recommendations indicate genuine positive sentiment."}'
    },
    {
        "input": "Bought this laptop for my kid's college. Screen died after 3 weeks. Customer support put me on hold for 2 hours then told me it's not covered. Absolute waste of $800. Stay away.",
        "expected_output": '{"sentiment": "negative", "confidence": 0.95, "pros": [], "cons": ["screen failed after 3 weeks", "poor customer support", "warranty not honored", "bad value for price"], "reasoning": "Product failure within weeks combined with terrible support experience. Strong negative language and explicit warning to others indicates deep dissatisfaction."}'
    },
    {
        "input": "The camera takes stunning photos in daylight — the colors are incredibly vibrant. However, low-light performance is disappointing for a $600 camera, and the battery barely lasts half a day with regular use. Great hardware let down by some key weaknesses.",
        "expected_output": '{"sentiment": "mixed", "confidence": 0.85, "pros": ["stunning daylight photos", "vibrant colors"], "cons": ["poor low-light performance", "short battery life", "overpriced for capabilities"], "reasoning": "Review explicitly praises daylight photography but identifies significant weaknesses in low-light and battery. The concluding sentence acknowledges both sides, making this a clearly mixed review."}'
    },
    {
        "input": "Oh wow, a toaster that takes 8 minutes to toast a single slice of bread. Revolutionary technology. Truly worth every penny of the $45 price tag. I'm just thrilled.",
        "expected_output": '{"sentiment": "negative", "confidence": 0.9, "pros": [], "cons": ["extremely slow toasting", "overpriced", "poor performance"], "reasoning": "Heavy sarcasm throughout — phrases like \\"revolutionary technology\\" and \\"truly worth every penny\\" are ironic given the complaint about 8-minute toast times. The surface-level positive language masks clearly negative sentiment."}'
    },
    {
        "input": "It's a desk. It holds my monitor and keyboard. Assembly took about 20 minutes. Nothing fancy but it does what it's supposed to do. Fine for the price I guess.",
        "expected_output": '{"sentiment": "positive", "confidence": 0.55, "pros": ["functional", "easy assembly", "fair price"], "cons": ["nothing exceptional", "basic design"], "reasoning": "Lukewarm but ultimately positive — the product meets expectations and the reviewer finds the price acceptable. Language like \\"fine\\" and \\"I guess\\" suggests mild satisfaction rather than enthusiasm, hence lower confidence."}'
    },
    {
        "input": "UPDATE: Changing my review from 5 stars to 2. The wireless earbuds worked perfectly for the first month — great sound, comfortable fit. Then the left earbud stopped holding a charge. Replacement pair had the same issue after 6 weeks. Quality control is clearly a problem.",
        "expected_output": '{"sentiment": "negative", "confidence": 0.9, "pros": ["good sound quality", "comfortable fit", "initially good performance"], "cons": ["left earbud battery failure", "recurring defect in replacement", "poor quality control"], "reasoning": "Review was updated from positive to negative after repeated hardware failures. Initial praise is outweighed by the pattern of defects, and the reviewer explicitly downgraded their rating from 5 to 2 stars."}'
    },
    {
        "input": "I'm a professional photographer and I've been testing this editing software for 3 months. The RAW processing engine is noticeably faster than Lightroom — about 2x on my M2 Mac. Color grading tools are intuitive. But the lack of plugin support and the nonexistent mobile companion app are dealbreakers for my workflow. If they add those, I'd switch in a heartbeat.",
        "expected_output": '{"sentiment": "mixed", "confidence": 0.8, "pros": ["fast RAW processing", "faster than Lightroom", "intuitive color grading"], "cons": ["no plugin support", "no mobile companion app", "incomplete for professional workflow"], "reasoning": "Expert review with specific technical praise (2x speed improvement) but clear identification of missing features that prevent adoption. The conditional endorsement (\\"if they add those\\") confirms mixed sentiment — product is good but not yet sufficient."}'
    },
    {
        "input": "Shipping was fast. Box arrived damaged but the product inside was fine. Haven't actually used it yet so can't really comment on quality. Giving 4 stars for now.",
        "expected_output": '{"sentiment": "positive", "confidence": 0.35, "pros": ["fast shipping", "product undamaged despite box damage"], "cons": ["damaged packaging"], "reasoning": "Reviewer has not used the product yet, so this is a shipping/packaging review rather than a product review. The 4-star rating and lack of product experience make confidence very low. Sentiment is tentatively positive based on shipping experience only."}'
    },
    {
        "input": "This standing desk converter changed my work life. My back pain is almost gone after 2 months of use. The pneumatic lift is smooth and quiet. Only complaint: the surface area is a bit small for dual monitors — I had to get a separate mount. Build quality feels premium for the $280 price point.",
        "expected_output": '{"sentiment": "positive", "confidence": 0.9, "pros": ["reduced back pain", "smooth pneumatic lift", "quiet operation", "premium build quality", "good value"], "cons": ["surface area too small for dual monitors"], "reasoning": "Strong positive review with a meaningful real-world benefit (reduced back pain). Single minor complaint about surface area doesn\'t significantly diminish the overall enthusiasm. The reviewer found a workaround, suggesting it\'s not a dealbreaker."}'
    },
    {
        "input": "I don't understand the hype. It's a $200 water bottle that tracks your hydration. My $10 Nalgene does the same job minus the Bluetooth. The app crashed twice on day one. Maybe I'm not the target audience but this feels like a solution looking for a problem.",
        "expected_output": '{"sentiment": "negative", "confidence": 0.85, "pros": [], "cons": ["overpriced", "unnecessary smart features", "app stability issues", "poor value proposition"], "reasoning": "Reviewer fundamentally questions the product category\'s value proposition. Specific complaints about price ($200 vs $10 alternative) and app crashes support the negative assessment. The dismissive tone (\\"solution looking for a problem\\") indicates genuine dissatisfaction, not just personal preference."}'
    }
]

INITIAL_PROMPT_CONFIG = """# 合成数据生成配置

## 任务
生成教导小型语言模型以带结构化推理的产品
评价进行分析的训练示例。模型应确定情感、评估
信心、提取优缺点、并提供简短的推理链。

## 生成器的系统提示
您正在创建用于微调语言模型的现实训练数据。
生成多样化的产品评价，配合详细的情感分析。
关注创建需要仔细分析的微妙、现实的评价。

## 输出模式
输出必须是具有恰好这些字段的 JSON 对象：
- "sentiment"：以下之一："positive"、"negative"或"mixed"
- "confidence"：从 0.0 到 1.0 的浮点数（分类的确定程度）
- "pros"：列出提及的积极方面的字符串数组（如果没有则为空数组）
- "cons"：列出提及的负面方面的字符串数组（如果没有则为空数组）
- "reasoning"：1-2 句解释为什么分配此情感的说明，
  参考评价中的具体证据

## 信心指南
- 0.9-1.0：清晰的情感带强语言
- 0.7-0.9：清晰的情感，有小的注意事项
- 0.5-0.7：倾向一种方式，但可能有争议
- 0.3-0.5：非常歧义或信息不足
- 0.0-0.3：本质上无法确定

## 每个示例的格式
每个示例必须是恰好有三个字段的 JSON 对象：
- "instruction"："分析此产品评价。提取情感、信心、优缺点和推理为 JSON。"
- "input"：现实的产品评价
- "output"：预期的 JSON 分析（有效的 JSON 字符串）

## 多样性指南
- 产品类别：电子产品、家居、厨房、软件、服装、健身、食品、汽车
- 评价风格：详细的技术、随意简洁、情感暴发、衡量比较、更新/编辑
- 情感分布：~35% 积极、~30% 消极、~35% 混合
- 包括具有挑战性的情况：
  - 讽刺和反讽（积极词汇、消极意思）
  - 虚伪的赞美（"对价格来说不错"）
  - 评价更新（随时间改变评级）
  - 关于运输/服务而非产品本身的评价
  - 含糊情感的非常短评价
  - 含有特定领域语言的技术评价
- 改变评价长度：1 句到整段

## 质量规则
- 输出字段中的所有 JSON 必须有效且可解析
- 推理必须参考评价文本中的具体证据
- 优缺点应该具体，而不是泛泛（"好的声音质量"而不仅仅是"好的"）
- 信心分数必须由情感信号的清晰性证明
- 不要编造评价中没有提及的功能
"""
