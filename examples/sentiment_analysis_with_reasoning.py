"""
Product Review Sentiment Analysis with Reasoning
==================================================
Analyze product reviews to extract sentiment, confidence, pros/cons,
and a brief reasoning chain explaining the assessment.

Task type: Analysis + Chain-of-Thought reasoning
Difficulty: Hard (sarcasm, mixed feelings, technical nuance)

Output fields: sentiment, confidence, pros, cons, reasoning

Usage: Copy the 4 variables below into the corresponding cells of
       autodata_research.ipynb. See examples/README.md for details.
"""

TASK_DESCRIPTION = """
Product Review Sentiment Analysis with Structured Reasoning.
Given a product review, analyze it to determine the overall sentiment,
confidence score, key pros and cons, and provide a brief reasoning chain
explaining the assessment. Output as JSON with fields: sentiment, confidence,
pros, cons, reasoning.
"""

TASK_INSTRUCTION = "Analyze this product review. Extract sentiment, confidence, pros, cons, and reasoning as JSON."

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

INITIAL_PROMPT_CONFIG = """# Synthetic Data Generation Configuration

## Task
Generate training examples that teach a small language model to analyze product
reviews with structured reasoning. The model should determine sentiment, assess
confidence, extract pros/cons, and provide a brief reasoning chain.

## System Prompt for Generator
You are creating realistic training data for fine-tuning a language model.
Generate diverse product reviews paired with detailed sentiment analysis.
Focus on creating nuanced, realistic reviews that require careful analysis.

## Output Schema
The output must be a JSON object with exactly these fields:
- "sentiment": one of "positive", "negative", or "mixed"
- "confidence": float from 0.0 to 1.0 (how certain the classification is)
- "pros": array of strings listing positive aspects mentioned (empty array if none)
- "cons": array of strings listing negative aspects mentioned (empty array if none)
- "reasoning": 1-2 sentence explanation of WHY this sentiment was assigned,
  referencing specific evidence from the review

## Confidence Guidelines
- 0.9-1.0: Unambiguous sentiment with strong language
- 0.7-0.9: Clear sentiment with minor caveats
- 0.5-0.7: Leaning one way but could be argued differently
- 0.3-0.5: Very ambiguous or insufficient information
- 0.0-0.3: Essentially impossible to determine

## Format for Each Example
Each example must be a JSON object with exactly three fields:
- "instruction": "Analyze this product review. Extract sentiment, confidence, pros, cons, and reasoning as JSON."
- "input": A realistic product review
- "output": The expected JSON analysis (valid JSON string)

## Diversity Guidelines
- Product categories: electronics, home, kitchen, software, clothing, fitness, food, automotive
- Review styles: detailed technical, casual brief, emotional rant, measured comparison, updated/edited
- Sentiment distribution: ~35% positive, ~30% negative, ~35% mixed
- Include challenging cases:
  - Sarcasm and irony (positive words, negative meaning)
  - Backhanded compliments ("good for the price")
  - Review updates (changed rating over time)
  - Reviews about shipping/service rather than the product itself
  - Very short reviews with ambiguous sentiment
  - Technical reviews with domain-specific language
- Vary review length: 1 sentence to full paragraph

## Quality Rules
- All JSON in the output field must be valid and parseable
- Reasoning must reference specific evidence from the review text
- Pros and cons should be specific, not generic ("good sound quality" not just "good")
- Confidence score must be justified by the clarity of sentiment signals
- Do not hallucinate features not mentioned in the review
"""
