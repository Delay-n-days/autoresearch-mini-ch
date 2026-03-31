"""
商业电子邮件结构化信息提取
==================================================
从商业通信（电子邮件、消息、备忘录）提取结构化信息到标准化 JSON 格式。

任务类型：提取
难度：中等（格式多样、多个字段类型、可选字段）

输出字段：sender, recipient, date, subject, action_items, amounts, entities

用法：将以下 4 个变量复制到 autodata_research.ipynb 的相应单元格中。
       有关详情，请参见 examples/README.md。
"""

TASK_DESCRIPTION = """
从商业通信中提取结构化信息。
给定一封商业电子邮件、消息或备忘录，将所有结构化信息
提取到具有字段的标准化 JSON 格式：sender、recipient、date、subject、
action_items、amounts、entities。
"""

TASK_INSTRUCTION = "将此商业通信中的所有结构化信息提取为 JSON 格式。"

VALIDATION_SET = [
    {
        "input": """From: john.smith@acme.com
To: sarah.jones@acme.com
Date: 2024-03-15
Subject: Q1 Budget Review

Hi Sarah,

Please review the Q1 budget report by Friday. The total expenditure was $142,500.
We need to cut costs in the marketing department by 15%.

Thanks,
John""",
        "expected_output": """{"sender": "john.smith@acme.com", "recipient": "sarah.jones@acme.com", "date": "2024-03-15", "subject": "Q1 Budget Review", "action_items": [{"task": "Review Q1 budget report", "assignee": "Sarah Jones", "deadline": "Friday"}], "amounts": [{"value": 142500, "currency": "USD", "context": "Q1 total expenditure"}], "entities": {"people": ["John Smith", "Sarah Jones"], "organizations": ["Acme"], "departments": ["marketing"]}}"""
    },
    {
        "input": """From: maria.garcia@techflow.io
To: dev-team@techflow.io
Date: 2024-04-02
Subject: Sprint 12 Kickoff

Team,

Sprint 12 starts Monday. Key deliverables:
1. Alex: Complete API v2 migration by April 10
2. Priya: Fix the authentication bug (JIRA-4521) by Wednesday
3. Team: Code review backlog - clear 15 pending PRs by Friday

Budget for cloud infra this sprint: EUR 8,200.

- Maria""",
        "expected_output": """{"sender": "maria.garcia@techflow.io", "recipient": "dev-team@techflow.io", "date": "2024-04-02", "subject": "Sprint 12 Kickoff", "action_items": [{"task": "Complete API v2 migration", "assignee": "Alex", "deadline": "April 10"}, {"task": "Fix authentication bug JIRA-4521", "assignee": "Priya", "deadline": "Wednesday"}, {"task": "Clear 15 pending code review PRs", "assignee": "Team", "deadline": "Friday"}], "amounts": [{"value": 8200, "currency": "EUR", "context": "cloud infrastructure budget for sprint"}], "entities": {"people": ["Maria Garcia", "Alex", "Priya"], "organizations": ["TechFlow"]}}"""
    },
    {
        "input": """Hey Tom, quick update - the client meeting with Globex Corp got moved to Thursday 3pm.
They want to discuss the $50K consulting proposal. Can you prepare the slides?
- Rachel""",
        "expected_output": """{"sender": "Rachel", "recipient": "Tom", "action_items": [{"task": "Prepare slides for client meeting", "assignee": "Tom", "deadline": "Thursday 3pm"}], "amounts": [{"value": 50000, "currency": "USD", "context": "consulting proposal"}], "entities": {"people": ["Tom", "Rachel"], "organizations": ["Globex Corp"]}}"""
    },
    {
        "input": """From: hr@meridian.com
To: all-staff@meridian.com
Date: 2024-06-01
Subject: New PTO Policy Effective July 1

Dear Team,

Starting July 1, 2024, the following PTO changes take effect:
- Annual leave increases from 20 to 25 days
- Sick leave remains at 10 days
- New: 3 days volunteer leave per year

Please review the full policy document on the HR portal by June 15.
Contact Lisa Chen in HR with questions.

Best,
Human Resources""",
        "expected_output": """{"sender": "hr@meridian.com", "recipient": "all-staff@meridian.com", "date": "2024-06-01", "subject": "New PTO Policy Effective July 1", "action_items": [{"task": "Review full PTO policy document on HR portal", "assignee": "all staff", "deadline": "June 15"}], "entities": {"people": ["Lisa Chen"], "organizations": ["Meridian"], "departments": ["HR"]}}"""
    },
    {
        "input": """From: supplier@partsdirect.com
To: procurement@buildwell.com
Date: 2024-05-20
Subject: Invoice #INV-2024-0892

Please find attached Invoice #INV-2024-0892 for the following:

- 500x Steel bolts (M10): $2,350.00
- 200x Copper fittings: $4,120.00
- Shipping: $180.00

Total: $6,650.00
Payment terms: Net 30
Due date: June 19, 2024

Thank you for your business.""",
        "expected_output": """{"sender": "supplier@partsdirect.com", "recipient": "procurement@buildwell.com", "date": "2024-05-20", "subject": "Invoice #INV-2024-0892", "amounts": [{"value": 2350.00, "currency": "USD", "context": "500x Steel bolts M10"}, {"value": 4120.00, "currency": "USD", "context": "200x Copper fittings"}, {"value": 180.00, "currency": "USD", "context": "Shipping"}, {"value": 6650.00, "currency": "USD", "context": "Invoice total"}], "action_items": [{"task": "Pay invoice INV-2024-0892", "deadline": "June 19, 2024"}], "entities": {"organizations": ["PartsDirect", "BuildWell"], "departments": ["procurement"]}}"""
    },
    {
        "input": """Marcus - the prototype failed stress testing. We need to redesign the
mounting bracket before the demo on March 28. I've allocated an additional
$12,000 from the R&D budget. Loop in Jennifer from mechanical engineering.
- David Chen, VP Engineering""",
        "expected_output": """{"sender": "David Chen", "action_items": [{"task": "Redesign mounting bracket", "assignee": "Marcus", "deadline": "before March 28"}, {"task": "Loop in Jennifer from mechanical engineering", "assignee": "Marcus"}], "amounts": [{"value": 12000, "currency": "USD", "context": "additional R&D budget allocation"}], "entities": {"people": ["Marcus", "David Chen", "Jennifer"], "departments": ["mechanical engineering", "R&D"]}}"""
    },
    {
        "input": """From: events@sunrise-foundation.org
To: volunteers@sunrise-foundation.org
Date: 2024-09-01
Subject: Annual Gala - Volunteer Sign-up

Dear Volunteers,

Our Annual Charity Gala is on October 15 at the Grand Ballroom, Riverside Hotel.
We need 30 volunteers for setup (2pm), service (6pm), and cleanup (11pm).

This year's fundraising goal: $250,000 for children's education programs.
Last year we raised $198,000.

Sign up on the portal by September 20.

Warm regards,
Amy Liu
Events Coordinator""",
        "expected_output": """{"sender": "events@sunrise-foundation.org", "recipient": "volunteers@sunrise-foundation.org", "date": "2024-09-01", "subject": "Annual Gala - Volunteer Sign-up", "action_items": [{"task": "Sign up for volunteer shifts on portal", "assignee": "volunteers", "deadline": "September 20"}], "amounts": [{"value": 250000, "currency": "USD", "context": "fundraising goal for children's education"}, {"value": 198000, "currency": "USD", "context": "last year's fundraising amount"}], "entities": {"people": ["Amy Liu"], "organizations": ["Sunrise Foundation", "Riverside Hotel"], "locations": ["Grand Ballroom, Riverside Hotel"]}}"""
    },
    {
        "input": """FYI - server maintenance window this Saturday 2am-6am EST.
All production services will be offline. No action needed from your side.
- IT Ops""",
        "expected_output": """{"sender": "IT Ops", "entities": {"departments": ["IT Operations"]}}"""
    },
    {
        "input": """From: legal@innovatech.com
To: cfo@innovatech.com, ceo@innovatech.com
Date: 2024-07-10
Subject: Acquisition Update - Nextera Labs

Confidential.

The due diligence for Nextera Labs acquisition is 80% complete. Key findings:
- Valuation adjusted to EUR 4.2M (down from EUR 5M)
- Two pending IP disputes need resolution
- Employee retention packages estimated at $320,000

Next steps:
1. CFO: Finalize financing structure by July 18
2. CEO: Schedule board meeting for approval by July 22
3. Legal: Complete IP review by July 15

Regards,
James Porter
General Counsel""",
        "expected_output": """{"sender": "legal@innovatech.com", "recipient": ["cfo@innovatech.com", "ceo@innovatech.com"], "date": "2024-07-10", "subject": "Acquisition Update - Nextera Labs", "action_items": [{"task": "Finalize financing structure", "assignee": "CFO", "deadline": "July 18"}, {"task": "Schedule board meeting for approval", "assignee": "CEO", "deadline": "July 22"}, {"task": "Complete IP review", "assignee": "Legal", "deadline": "July 15"}], "amounts": [{"value": 4200000, "currency": "EUR", "context": "adjusted acquisition valuation of Nextera Labs"}, {"value": 5000000, "currency": "EUR", "context": "original valuation"}, {"value": 320000, "currency": "USD", "context": "employee retention packages"}], "entities": {"people": ["James Porter"], "organizations": ["InnovaTech", "Nextera Labs"], "departments": ["Legal"]}}"""
    },
    {
        "input": """Hi team, lunch order for today's working session:
- 5 sandwiches from Cafe Roma: $47.50
Please submit receipts to finance.
- Admin""",
        "expected_output": """{"sender": "Admin", "action_items": [{"task": "Submit receipts to finance", "assignee": "team"}], "amounts": [{"value": 47.50, "currency": "USD", "context": "lunch order sandwiches from Cafe Roma"}], "entities": {"organizations": ["Cafe Roma"], "departments": ["finance"]}}"""
    }
]

INITIAL_PROMPT_CONFIG = """# 合成数据生成配置

## 任务
生成教导小型语言模型从商业通信中提取
结构化信息到 JSON 格式的训练示例。

## 生成器的系统提示
您正在创建用于微调语言模型的现实训练数据。
生成多样化、高质量的商业通信示例及其结构化 JSON 提取。

## 要提取的输出字段
- sender：发件人的电子邮件或名字
- recipient：收件人的电子邮件或名字
- date：如果存在，日期（首选 ISO 格式）
- subject：主题行，如果存在
- action_items：任务列表，有可用的受派人和截止日期
- amounts：货币值列表，含货币和背景
- entities：提及的人、组织、地点、部门

## 每个示例的格式
每个示例必须是恰好有三个字段的 JSON 对象：
- "instruction"：任务指令（保持一致）
- "input"：现实的商业通信（原始文本）
- "output"：预期的 JSON 提取（有效的 JSON 字符串）

## 多样性指南
- 混合通信类型：正式电子邮件、快速消息、备忘录、报告
- 变化长度：2 到 15 句
- 变化复杂性：简单（1-2 个字段）到复杂（5+ 个字段）
- 包括不同的行业和部门
- 混合语言风格：正式、随意、技术性

## 质量规则
- 输出字段中的所有 JSON 必须有效且可解析
- 仅提取输入文本中明确存在的信息
- 省略输入中没有数据的字段（不包括空数组）
- 使用一致的字段命名
"""
