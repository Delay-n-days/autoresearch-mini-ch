"""
客户支持票证路由
================================
将支持票证分类为类别并提取结构化元数据。

任务类型：分类 + 提取
难度：中等（歧义票证、多问题场景）

类别：billing, technical, account, feature_request, bug_report
提取的字段：category, priority (low/medium/high/urgent), product, key_issue

用法：将以下 4 个变量复制到 autodata_research.ipynb 的相应单元格中。
       详见 examples/README.md。
"""

TASK_DESCRIPTION = """
客户支持票证分类和路由。
给定一个客户支持票证（电子邮件、聊天消息或表单提交），
将其分类为正确的类别并提取结构化路由元数据
为具有字段的 JSON：category、priority、product、key_issue、sentiment。
"""

TASK_INSTRUCTION = "对此支持票证进行分类并提取路由元数据为 JSON。"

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

INITIAL_PROMPT_CONFIG = """# 合成数据生成配置

## 任务
生成教导小型语言模型对客户支持票证进行分类
和提取路由元数据为结构化 JSON 的训练示例。

## 生成器的系统提示
您正在创建用于微调语言模型的现实训练数据。
生成多样化、高质量的客户支持票证示例及其分类和路由元数据。

## 要提取的输出字段
- category：以下 5 种之一：billing、technical、account、feature_request、bug_report
- priority：以下之一：low、medium、high、urgent
- product：提及的产品或功能区域
- key_issue：核心问题的简短总结（1 句）
- sentiment：以下之一：positive、neutral、frustrated

## 每个示例的格式
每个示例必须是恰好有三个字段的 JSON 对象：
- "instruction"："对此支持票证进行分类并提取路由元数据为 JSON。"
- "input"：现实的客户支持票证
- "output"：预期的 JSON 分类（有效的 JSON 字符串）

## 多样性指南
- 在所有 5 个类别中大致平均混合票证类型
- 变化语气：礼貌、中立、愤怒、技术性、随意
- 变化长度：1 句到整段
- 包括可能适合多个类别的歧义情况
- 混合 B2C 和 B2B 场景
- 包括有多个问题的票证
- 改变客户的技术水平

## 质量规则
- 输出字段中的所有 JSON 必须有效且可解析
- 类别必须恰好是 5 个定义的类别之一
- 优先级应与严重性相匹配：登录中断是紧急的、功能请求是低/中等的
- key_issue 应该具体，而不是泛泛（不仅仅是"计费问题"）
- 省略无字段 — 所有 5 个字段总是必需的
"""
