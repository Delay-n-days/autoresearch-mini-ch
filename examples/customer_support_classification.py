"""
Customer Support Ticket Routing
================================
Classify support tickets into categories and extract structured metadata.

Task type: Classification + extraction
Difficulty: Medium (ambiguous tickets, multi-issue scenarios)

Categories: billing, technical, account, feature_request, bug_report
Extracted fields: category, priority (low/medium/high/urgent), product, key_issue

Usage: Copy the 4 variables below into the corresponding cells of
       autodata_research.ipynb. See examples/README.md for details.
"""

TASK_DESCRIPTION = """
Customer Support Ticket Classification and Routing.
Given a customer support ticket (email, chat message, or form submission),
classify it into the correct category and extract structured routing metadata
as JSON with fields: category, priority, product, key_issue, sentiment.
"""

TASK_INSTRUCTION = "Classify this support ticket and extract routing metadata as JSON."

VALIDATION_SET = [
    {
        "input": "I've been charged twice for my Pro subscription this month. Order #88421. Please refund the duplicate charge of $29.99 immediately.",
        "expected_output": '{"category": "billing", "priority": "high", "product": "Pro subscription", "key_issue": "duplicate charge requiring refund", "sentiment": "frustrated"}'
    },
    {
        "input": "Hey, how do I change my password? I can't find it in settings anywhere. Thanks!",
        "expected_output": '{"category": "account", "priority": "low", "product": "account settings", "key_issue": "cannot find password change option", "sentiment": "neutral"}'
    },
    {
        "input": "The export to PDF feature has been broken since the last update. Every time I click Export, the app freezes and I have to force-quit. I'm on version 4.2.1, macOS Sonoma. This is blocking my entire team's workflow.",
        "expected_output": '{"category": "bug_report", "priority": "urgent", "product": "PDF export", "key_issue": "app freezes on export after update v4.2.1", "sentiment": "frustrated"}'
    },
    {
        "input": "Would it be possible to add dark mode to the mobile app? I use it a lot at night and the bright white screen is really harsh. Love the product otherwise!",
        "expected_output": '{"category": "feature_request", "priority": "low", "product": "mobile app", "key_issue": "requesting dark mode for mobile app", "sentiment": "positive"}'
    },
    {
        "input": "URGENT: Our entire organization (150 users) cannot log in since 8am EST. We're on the Enterprise plan. This is a critical production issue. Please escalate immediately. Contact: admin@bigcorp.com",
        "expected_output": '{"category": "technical", "priority": "urgent", "product": "Enterprise platform", "key_issue": "organization-wide login outage affecting 150 users", "sentiment": "frustrated"}'
    },
    {
        "input": "I want to downgrade from Enterprise to Team plan but I also need to know if I'll lose my API access. Also there's a weird bug where the dashboard shows yesterday's data. Two separate issues sorry.",
        "expected_output": '{"category": "account", "priority": "medium", "product": "Enterprise plan", "key_issue": "plan downgrade inquiry and dashboard data delay bug", "sentiment": "neutral"}'
    },
    {
        "input": "The API returns 500 errors intermittently on the /v2/users endpoint. Here's the curl command that reproduces it: curl -H 'Authorization: Bearer xxx' https://api.example.com/v2/users. Works about 60% of the time.",
        "expected_output": '{"category": "bug_report", "priority": "high", "product": "API v2", "key_issue": "intermittent 500 errors on /v2/users endpoint", "sentiment": "neutral"}'
    },
    {
        "input": "Just wanted to say your support team is amazing! Sarah helped me resolve my integration issue in under 10 minutes. Keep up the great work.",
        "expected_output": '{"category": "account", "priority": "low", "product": "support service", "key_issue": "positive feedback for support agent Sarah", "sentiment": "positive"}'
    },
    {
        "input": "Hi, I need to update the billing email on our account from finance@old.com to billing@new.com. Also can you send me a copy of last 3 invoices? Account ID: ACC-9912.",
        "expected_output": '{"category": "billing", "priority": "medium", "product": "account billing", "key_issue": "billing email update and invoice copies request", "sentiment": "neutral"}'
    },
    {
        "input": "It would be great if we could set up recurring reports that auto-email to stakeholders every Monday. Right now I have to manually export and send them which takes about an hour each week. We'd even pay extra for this.",
        "expected_output": '{"category": "feature_request", "priority": "medium", "product": "reporting", "key_issue": "requesting automated recurring report emails", "sentiment": "positive"}'
    }
]

INITIAL_PROMPT_CONFIG = """# Synthetic Data Generation Configuration

## Task
Generate training examples that teach a small language model to classify
customer support tickets and extract routing metadata as structured JSON.

## System Prompt for Generator
You are creating realistic training data for fine-tuning a language model.
Generate diverse, high-quality examples of customer support tickets paired
with their classification and routing metadata.

## Output Fields to Extract
- category: one of "billing", "technical", "account", "feature_request", "bug_report"
- priority: one of "low", "medium", "high", "urgent"
- product: the product or feature area mentioned
- key_issue: a brief summary of the core issue (1 sentence)
- sentiment: one of "positive", "neutral", "frustrated"

## Format for Each Example
Each example must be a JSON object with exactly three fields:
- "instruction": "Classify this support ticket and extract routing metadata as JSON."
- "input": A realistic customer support ticket
- "output": The expected JSON classification (valid JSON string)

## Diversity Guidelines
- Mix ticket types across all 5 categories roughly equally
- Vary tone: polite, neutral, angry, technical, casual
- Vary length: 1 sentence to full paragraph
- Include ambiguous cases that could fit multiple categories
- Mix B2C and B2B scenarios
- Include tickets with multiple issues
- Vary technical sophistication of the customer

## Quality Rules
- All JSON in the output field must be valid and parseable
- Category must be exactly one of the 5 defined categories
- Priority should match severity: login outages are urgent, feature requests are low/medium
- key_issue should be specific, not generic (not just "billing problem")
- Omit no fields — all 5 fields are always required
"""
