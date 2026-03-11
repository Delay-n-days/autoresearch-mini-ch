"""
Natural Language to SQL Query Generation
==========================================
Convert natural language questions into SQL queries for an e-commerce database.

Task type: Code generation (text-to-SQL)
Difficulty: Medium-Hard (JOINs, aggregations, subqueries, edge cases)

Database schema: customers, orders, products, order_items, reviews

Usage: Copy the 4 variables below into the corresponding cells of
       autodata_research.ipynb. See examples/README.md for details.
"""

TASK_DESCRIPTION = """
Natural Language to SQL Query Generation.
Given a natural language question about an e-commerce database, generate
the correct SQL query. The database has tables: customers, orders, products,
order_items, and reviews. Output must be a JSON object with fields: sql, explanation.
"""

TASK_INSTRUCTION = """Convert this question to a SQL query for the e-commerce database.

Schema:
- customers(customer_id, name, email, city, state, joined_date)
- orders(order_id, customer_id, order_date, total_amount, status)
- products(product_id, name, category, price, stock_quantity)
- order_items(item_id, order_id, product_id, quantity, unit_price)
- reviews(review_id, product_id, customer_id, rating, review_text, review_date)

Output JSON with "sql" and "explanation" fields."""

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

INITIAL_PROMPT_CONFIG = """# Synthetic Data Generation Configuration

## Task
Generate training examples that teach a small language model to convert
natural language questions into SQL queries for an e-commerce database.

## Database Schema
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

## System Prompt for Generator
You are creating realistic training data for fine-tuning a language model to
generate SQL queries. Generate diverse natural language questions paired with
correct SQL and a brief explanation.

## SQL Conventions
- Use standard SQL (PostgreSQL-compatible)
- Always alias calculated columns (e.g., COUNT(*) AS order_count)
- Use explicit JOINs, not implicit joins in WHERE
- Prefer single quotes for string literals
- Use table aliases for readability (c for customers, o for orders, etc.)

## Format for Each Example
Each example must be a JSON object with exactly three fields:
- "instruction": The full task instruction including the schema reference
- "input": A natural language question about the database
- "output": A JSON string with "sql" and "explanation" fields

## Diversity Guidelines
- Mix query complexity: simple SELECTs, JOINs, GROUP BY, HAVING, subqueries
- Vary question phrasing: formal, casual, business analyst style
- Cover all 5 tables roughly equally
- Include: counts, sums, averages, min/max, date ranges, string matching
- Include edge cases: NULL handling, empty results, multi-table joins
- ~30% simple (single table), ~40% medium (1-2 joins), ~30% hard (subqueries, complex aggregations)

## Quality Rules
- All SQL must be syntactically valid and correct for the given schema
- All JSON in the output field must be valid and parseable
- Column and table names must match the schema exactly
- Explanations should be concise (1 sentence)
- Do not use SELECT * — always specify columns
"""
