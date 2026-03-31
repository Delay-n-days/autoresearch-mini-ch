"""
自然语言转 SQL 查询生成
==========================================
将自然语言问题转换为电子商务数据库的 SQL 查询。

任务类型：代码生成（文本转 SQL）
难度：中等-困难（JOINs、聚合、子查询、边界情况）

数据库模式：customers、orders、products、order_items、reviews

用法：将以下 4 个变量复制到 autodata_research.ipynb 的相应单元格中。
       详见 examples/README.md。
"""

TASK_DESCRIPTION = """
自然语言转 SQL 查询生成。
给定关于电子商务数据库的自然语言问题，生成
正确的 SQL 查询。数据库有表：customers、orders、products、
order_items 和 reviews。输出必须是有 sql 和 explanation 字段的 JSON 对象。
"""

TASK_INSTRUCTION = """将此问题转换为电子商务数据库的 SQL 查询。

模式：
- customers(customer_id, name, email, city, state, joined_date)
- orders(order_id, customer_id, order_date, total_amount, status)
- products(product_id, name, category, price, stock_quantity)
- order_items(item_id, order_id, product_id, quantity, unit_price)
- reviews(review_id, product_id, customer_id, rating, review_text, review_date)

输出 JSON，带有"sql"和"explanation"字段。"""

VALIDATION_SET = [
    {
        "input": "How many customers do we have?",
        "expected_output": '{"sql": "SELECT COUNT(*) AS customer_count FROM customers;", "explanation": "Simple count of all rows in the customers table."}'
    },
    {
        "input": "Show me the top 5 most expensive products.",
        "expected_output": '{"sql": "SELECT name, price FROM products ORDER BY price DESC LIMIT 5;", "explanation": "Select product names and prices, ordered by price descending, limited to 5 results."}'
    },
    {
        "input": "What is the total revenue from orders placed in 2024?",
        "expected_output": '{"sql": "SELECT SUM(total_amount) AS total_revenue FROM orders WHERE order_date >= \'2024-01-01\' AND order_date < \'2025-01-01\';", "explanation": "Sum of total_amount for all orders with order_date in the year 2024."}'
    },
    {
        "input": "Which customers have placed more than 10 orders?",
        "expected_output": '{"sql": "SELECT c.name, COUNT(o.order_id) AS order_count FROM customers c JOIN orders o ON c.customer_id = o.customer_id GROUP BY c.customer_id, c.name HAVING COUNT(o.order_id) > 10;", "explanation": "Join customers with orders, group by customer, and filter for those with more than 10 orders."}'
    },
    {
        "input": "What is the average rating for each product category?",
        "expected_output": '{"sql": "SELECT p.category, AVG(r.rating) AS avg_rating FROM products p JOIN reviews r ON p.product_id = r.product_id GROUP BY p.category ORDER BY avg_rating DESC;", "explanation": "Join products with reviews, group by category, and calculate average rating per category."}'
    },
    {
        "input": "Find all products that have never been ordered.",
        "expected_output": '{"sql": "SELECT p.name, p.category FROM products p LEFT JOIN order_items oi ON p.product_id = oi.product_id WHERE oi.item_id IS NULL;", "explanation": "Left join products with order_items and filter for products with no matching order items."}'
    },
    {
        "input": "Who are the top 3 customers by total spending, and how much did each spend?",
        "expected_output": '{"sql": "SELECT c.name, SUM(o.total_amount) AS total_spent FROM customers c JOIN orders o ON c.customer_id = o.customer_id GROUP BY c.customer_id, c.name ORDER BY total_spent DESC LIMIT 3;", "explanation": "Join customers with orders, sum total_amount per customer, order by total descending, limit to 3."}'
    },
    {
        "input": "Show me all orders from California that are still pending.",
        "expected_output": '{"sql": "SELECT o.order_id, c.name, o.order_date, o.total_amount FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE c.state = \'CA\' AND o.status = \'pending\';", "explanation": "Join orders with customers, filter by state California and status pending."}'
    },
    {
        "input": "What products have an average rating below 3 stars with at least 5 reviews?",
        "expected_output": '{"sql": "SELECT p.name, AVG(r.rating) AS avg_rating, COUNT(r.review_id) AS review_count FROM products p JOIN reviews r ON p.product_id = r.product_id GROUP BY p.product_id, p.name HAVING AVG(r.rating) < 3 AND COUNT(r.review_id) >= 5;", "explanation": "Join products with reviews, group by product, filter for average rating below 3 with at least 5 reviews."}'
    },
    {
        "input": "For each month in 2024, show the total number of orders and revenue.",
        "expected_output": '{"sql": "SELECT EXTRACT(MONTH FROM order_date) AS month, COUNT(order_id) AS order_count, SUM(total_amount) AS revenue FROM orders WHERE order_date >= \'2024-01-01\' AND order_date < \'2025-01-01\' GROUP BY EXTRACT(MONTH FROM order_date) ORDER BY month;", "explanation": "Filter orders to 2024, group by month, and calculate count and sum of total_amount per month."}'
    }
]

INITIAL_PROMPT_CONFIG = """# 合成数据生成配置

## 任务
生成教导小型语言模型将
自然语言问题转换为电子商务数据库的 SQL 查询的训练示例。

## 数据库模式
```sql
CREATE TABLE customers (
    customer_id INT PRIMARY KEY,
    name VARCHAR(100),
    email VARCHAR(100),
    city VARCHAR(50),
    state VARCHAR(2),
    joined_date DATE
);

CREATE TABLE orders (
    order_id INT PRIMARY KEY,
    customer_id INT REFERENCES customers(customer_id),
    order_date DATE,
    total_amount DECIMAL(10,2),
    status VARCHAR(20) -- 'pending', 'shipped', 'delivered', 'cancelled'
);

CREATE TABLE products (
    product_id INT PRIMARY KEY,
    name VARCHAR(100),
    category VARCHAR(50),
    price DECIMAL(10,2),
    stock_quantity INT
);

CREATE TABLE order_items (
    item_id INT PRIMARY KEY,
    order_id INT REFERENCES orders(order_id),
    product_id INT REFERENCES products(product_id),
    quantity INT,
    unit_price DECIMAL(10,2)
);

CREATE TABLE reviews (
    review_id INT PRIMARY KEY,
    product_id INT REFERENCES products(product_id),
    customer_id INT REFERENCES customers(customer_id),
    rating INT CHECK (rating BETWEEN 1 AND 5),
    review_text TEXT,
    review_date DATE
);
```

## 生成器的系统提示
您正在创建用于微调语言模型以
生成 SQL 查询的现实训练数据。生成多样化的自然语言问题，配合
正确的 SQL 和简短的说明。

## SQL 约定
- 使用标准 SQL（PostgreSQL 兼容）
- 始终为计算列加别名（例如，COUNT(*) AS order_count）
- 使用显式 JOINs，不是 WHERE 中的隐式 joins
- 对字符串文字使用单引号
- 为可读性使用表别名（customers 用 c，orders 用 o 等）

## 每个示例的格式
每个示例必须是恰好有三个字段的 JSON 对象：
- "instruction"：包括模式参考的完整任务指令
- "input"：关于数据库的自然语言问题
- "output"：包含"sql"和"explanation"字段的 JSON 字符串

## 多样性指南
- 混合查询复杂性：简单 SELECTs、JOINs、GROUP BY、HAVING、子查询
- 改变问题措辞：正式、随意、业务分析师风格
- 均匀覆盖所有 5 个表
- 包括：计数、求和、平均、最小/最大、日期范围、字符串匹配
- 包括边界情况：NULL 处理、空结果、多表 joins
- ~30% 简单（单表）、~40% 中等（1-2 个 joins）、~30% 困难（子查询、复杂聚合）

## 质量规则
- 所有 SQL 必须对给定模式语法有效且正确
- 输出字段中的所有 JSON 必须有效且可解析
- 列和表名必须与模式完全匹配
- 说明应简洁（1 句）
- 不要使用 SELECT * — 总是指定列
"""
