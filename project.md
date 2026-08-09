## 1. Project Overview

**PostgreSQL NL2SQL SLM — Parameter-Efficient Fine-Tuning for Natural Language to SQL**

### Objective

Build and evaluate a small language model (SLM) specialized in converting natural-language questions into valid PostgreSQL SQL queries.

The project should demonstrate the complete AI engineering lifecycle:

```text
Dataset Collection
      ↓
Data Preparation
      ↓
Base Model Evaluation
      ↓
QLoRA / PEFT Fine-Tuning
      ↓
Fine-Tuned Model Evaluation
      ↓
SQL Validation
      ↓
PostgreSQL Execution
      ↓
Execution-Based Accuracy
      ↓
API / Application Deployment
```

The primary objective is **not merely to demonstrate LoRA**.

The project should answer:

> **Does parameter-efficient fine-tuning make a small language model substantially better at generating executable PostgreSQL SQL compared with the base model?**




# 5. Model

## Primary Candidate

**Qwen2.5-1.5B
Reason:

* small enough for T4/consumer GPU experimentation
* instruction-tuned
* suitable for structured generation
* supports Hugging Face tooling
* suitable for LoRA/QLoRA
* relatively inexpensive to run



# 6. Fine-Tuning Method

Primary method:

**QLoRA + PEFT**

Pipeline:

```text
Base SLM
   ↓
4-bit Quantization
   ↓
LoRA Adapters
   ↓
Supervised Fine-Tuning
   ↓
Fine-Tuned Adapter
```

### Initial LoRA configuration

```yaml
r: 16
lora_alpha: 32
lora_dropout: 0.05
bias: none
```

These values are starting points, not fixed requirements.

### Quantization

Initial experiment:

```text
4-bit
NF4
double quantization
compute dtype: bfloat16/float16 depending on GPU support
```

---

# 7. Dataset Strategy

The project should not rely on a single dataset.

Use three categories:

```text
Public Training Data 
        +
PostgreSQL-Specific Training Data
        +
Unseen Evaluation Data
```

---

# 8. Public Dataset — Spider

Primary public dataset:

**Spider Text-to-SQL**

Use it for:

* SQL generation
* schema understanding
* joins
* aggregations
* nested queries
* filtering
* grouping
* ordering
* multi-table reasoning

Spider should form the foundation of the training dataset after cleaning and normalization.

---

# 9. Hard Evaluation — BIRD

Use **BIRD-SQL** as a more challenging external benchmark.

BIRD should primarily be used for evaluation/generalization rather than simply increasing the training-set size.

Purpose:

```text
Train on Spider
      ↓
Fine-tune
      ↓
Evaluate on BIRD
```

This tests whether the model learned general NL2SQL behavior rather than memorizing training examples.



# 11. Custom PostgreSQL Dataset

A major component of this project should be a custom PostgreSQL database and dataset.

Create an e-commerce database:

```text
ecommerce
│
├── customers
├── orders
├── order_items
├── products
├── categories
├── payments
├── reviews
└── addresses
```

# 12. PostgreSQL Dataset Example

Each example should contain:

```json
{
  "id": "pg_00001",
  "question": "Which 5 customers spent the most in 2025?",
  "schema": "...",
  "sql": "...",
  "dialect": "postgresql",
  "difficulty": "medium",
  "tables": [
    "customers",
    "orders"
  ],
  "operations": [
    "JOIN",
    "SUM",
    "GROUP BY",
    "ORDER BY",
    "LIMIT"
  ]
}
```

---

# 13. Difficulty Levels

The dataset should deliberately contain multiple complexity levels.

## Easy

Examples:

```text
How many customers are there?

What is the average order value?

How many orders were completed?
```

Operations:

```text
COUNT
AVG
SUM
WHERE
```

---

## Medium

Examples:

```text
What are the top 5 customers by total spending?

Which products have never been ordered?

What is the average order value for each city?
```

Operations:

```text
JOIN
GROUP BY
ORDER BY
HAVING
```

---

## Hard

Examples:

```text
Which city generated the highest revenue from customers
who placed more than three orders in 2025?
```

Operations:

```text
multiple JOINs
subqueries
aggregation
HAVING
date filtering
```

---

## Very Hard

Examples:

```text
For each product category, calculate the percentage of
total revenue contributed by the top three customers,
excluding cancelled orders.
```

Operations:

```text
CTEs
window functions
nested aggregation
multiple joins
conditional filtering
```

---

# 14. Dataset Size Target

Initial target:

```text
Spider:
~8,000 usable examples

Custom PostgreSQL:
~2,000–5,000 examples

Total:
~10,000–13,000 training examples
```

Quality is more important than dataset size.

Do not generate massive amounts of low-quality synthetic SQL simply to increase the number of examples.

---

# 15. Data Quality Checks

Every training example should pass:

```text
Question exists
        ↓
Schema exists
        ↓
SQL exists
        ↓
SQL parses
        ↓
SQL references valid tables
        ↓
SQL references valid columns
        ↓
SQL executes successfully
        ↓
Result is non-empty/valid where expected
```

Invalid examples should be removed.

# 17. Important Dataset Split

Avoid random-only splitting.

The evaluation should test generalization.

Recommended:

```text
Training
│
├── Spider training
└── Custom PostgreSQL training

Validation
│
└── Unseen custom schemas

Test
│
├── Spider test
├── BIRD
└── Completely unseen PostgreSQL database
```

The hardest test should contain schemas that were never present during training.

---

# 18. Phase 1 — Base Model Benchmark

Before fine-tuning:

```text
Base Qwen
    ↓
Prompt with schema
    ↓
Generate SQL
    ↓
Validate SQL
    ↓
Execute PostgreSQL (tool calling)
    ↓
Measure results
```

This establishes the baseline.

Do not fine-tune before recording the baseline.

---

# 19. Base Model Metrics

Record:

### SQL Validity

Percentage of generated queries that parse successfully.

```text
valid SQL / total queries
```

### Execution Accuracy

Percentage of generated queries that produce the correct result.

This is the primary metric.

### Exact SQL Match

Whether generated SQL exactly matches reference SQL.

Useful but secondary.

### Schema Accuracy

Whether generated SQL uses valid tables and columns.

### Execution Error Rate

Categorize errors:

```text
syntax_error
unknown_table
unknown_column
type_error
timeout
empty_result
incorrect_result
```

---

# 20. Why Execution Accuracy Is Primary

Equivalent SQL queries can have different textual representations.

Example:

Reference:

```sql
SELECT SUM(amount)
FROM orders;
```

Generated:

```sql
SELECT SUM(o.amount)
FROM orders o;
```

String comparison may classify them as different.

PostgreSQL execution can demonstrate whether they produce the correct result.

Therefore:

```text
Execution Accuracy > Exact Match
```

---

# 21. PostgreSQL Integration

Use PostgreSQL as the execution backend.

Recommended Python database layer:

**SQLAlchemy**

Architecture:

```text
Generated SQL
      ↓
SQL Validator
      ↓
SQLAlchemy
      ↓
PostgreSQL
      ↓
Result
```

The database user must be **read-only**.

---

# 22. SQL Safety Layer

Never directly execute arbitrary generated SQL.

Validate generated SQL first.

Allowed:

```text
SELECT
WITH
```

Reject:

```text
INSERT
UPDATE
DELETE
DROP
ALTER
TRUNCATE
CREATE
```

Additional checks:

```text
Table existence
Column existence
Query timeout
Row limit
Statement count
```

---

# 23. Query Execution Pipeline

```text
Natural Language
       ↓
Fine-Tuned SLM
       ↓
Generated SQL
       ↓
SQL Parser
       ↓
Safety Validation
       ↓
Schema Validation
       ↓
EXPLAIN / Cost Check
       ↓
PostgreSQL
       ↓
Query Result
```

---

# 24. Evaluation Pipeline

```text
                  Question
                     │
          ┌──────────┴──────────┐
          ↓                     ↓
       Base SLM             LoRA SLM
          ↓                     ↓
     Generated SQL        Generated SQL
          ↓                     ↓
       Validator             Validator
          ↓                     ↓
      PostgreSQL           PostgreSQL
          ↓                     ↓
       Result A              Result B
          │                     │
          └──────────┬──────────┘
                     ↓
                  Compare
```

---

# 25. Fine-Tuned Model Evaluation

Compare:

```text
Base SLM
vs
LoRA SLM
vs
QLoRA SLM
```

Metrics:

```text
SQL Validity
Execution Accuracy
Exact Match
Schema Accuracy
Execution Error Rate
Latency
VRAM
Token Usage
```

---

# 26. Complexity-Based Evaluation

Create a benchmark table:

| Difficulty | Base | LoRA | QLoRA |
| ---------- | ---: | ---: | ----: |
| Easy       |    — |    — |     — |
| Medium     |    — |    — |     — |
| Hard       |    — |    — |     — |
| Very Hard  |    — |    — |     — |

The numbers must come from actual experiments.

---

# 27. Error Analysis

Every failed query should be categorized.

Example:

```text
100 failed queries

34% incorrect JOIN
22% incorrect column
17% aggregation error
11% date handling
8% hallucinated table
5% syntax error
3% other
```

This is important for demonstrating ML engineering maturity.

---

# 28. Experiment Tracking

Track:

```text
model
dataset_version
LoRA rank
LoRA alpha
learning_rate
batch_size
gradient_accumulation
epochs
max_seq_length
quantization
GPU
training_time
VRAM
evaluation_metrics
```

Recommended tools:

```text
Weights & Biases
or
MLflow
```

---

# 29. Deployment

Expose the fine-tuned SLM through an API.

```text
POST /generate-sql
```

Request:

```json
{
  "question": "What were the top 5 products by revenue?"
}
```

Response:

```json
{
  "sql": "SELECT ...",
  "valid": true,
  "execution_time_ms": 42,
  "rows": [...]
}
```

---

# 30. Application Architecture

```text
                React UI
                   │
                   ↓
                FastAPI
                   │
          ┌────────┴────────┐
          ↓                 ↓
       SLM Server       PostgreSQL
          │                 ↑
          ↓                 │
      SQL Generator         │
          │                 │
          ↓                 │
      SQL Validator ────────┘
```

---

# 31. Inference Options

Initial development:

```text
Transformers
```

Potential production deployment:

```text
vLLM
```

For local lightweight demonstration:

```text
Ollama
```

The project should benchmark inference latency where possible.

---

# 32. Repository Structure

```text
nl2sql-slm/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── train.jsonl
│   ├── validation.jsonl
│   └── test.jsonl
│
├── database/
│   ├── schema.sql
│   ├── seed.py
│   └── migrations/
│
├── models/
│   ├── base_model.py
│   ├── lora_model.py
│   └── inference.py
│
├── training/
│   ├── prepare_dataset.py
│   ├── train.py
│   └── config.yaml
│
├── evaluation/
│   ├── evaluate.py
│   ├── execution_accuracy.py
│   ├── sql_validator.py
│   ├── error_analysis.py
│   └── benchmark.py
│
├── api/
│   └── main.py
│
├── notebooks/
│   ├── 01_base_model.ipynb
│   ├── 02_data_analysis.ipynb
│   ├── 03_training.ipynb
│   └── 04_evaluation.ipynb
│
├── tests/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

# 33. Development Roadmap

## Phase 1 — Database

* [ ] Create PostgreSQL database
* [ ] Create schema
* [ ] Generate realistic data
* [ ] Add SQLAlchemy connection
* [ ] Create read-only database user

## Phase 2 — Dataset

* [ ] Download Spider
* [ ] Clean Spider
* [ ] Normalize SQL
* [ ] Create custom PostgreSQL questions
* [ ] Validate every SQL query
* [ ] Create train/validation/test split

## Phase 3 — Baseline

* [ ] Load base SLM
* [ ] Build prompting pipeline
* [ ] Generate SQL
* [ ] Validate SQL
* [ ] Execute SQL
* [ ] Calculate execution accuracy
* [ ] Perform error analysis

## Phase 4 — Fine-Tuning

* [ ] Configure QLoRA
* [ ] Prepare instruction dataset
* [ ] Train LoRA adapter
* [ ] Save adapter
* [ ] Evaluate validation set

## Phase 5 — Benchmark

* [ ] Compare base vs LoRA
* [ ] Compare LoRA vs QLoRA
* [ ] Evaluate by difficulty
* [ ] Evaluate unseen schemas
* [ ] Evaluate BIRD
* [ ] Analyze failures

## Phase 6 — Productionization

* [ ] SQL safety layer
* [ ] FastAPI API
* [ ] PostgreSQL execution
* [ ] Inference server
* [ ] Docker
* [ ] Simple UI

## Phase 7 — Portfolio

* [ ] Architecture diagram
* [ ] Training curves
* [ ] Evaluation table
* [ ] Error analysis
* [ ] Demo video
* [ ] Model card
* [ ] Technical README

---

# 34. Final Success Criteria

The project is considered successful if it demonstrates measurable improvement over the base model.

The target is not a predetermined accuracy number.

Instead:

```text
Base Model
     ↓
Measure
     ↓
Fine-Tune
     ↓
Measure Again
     ↓
Demonstrate Improvement
```

The final report should clearly answer:

> **What did fine-tuning improve?**

and:

> **What did it not improve?**

---

# 35. Final Resume-Level Description

Potential resume description:

**PostgreSQL NL2SQL SLM — QLoRA/PEFT**

> Fine-tuned a 1.5B-parameter instruction model using QLoRA/PEFT for natural-language-to-PostgreSQL generation; built a PostgreSQL execution-based evaluation pipeline using SQLAlchemy, achieving measurable improvements over the base model across SQL validity, execution accuracy, and schema adherence, with safety validation and FastAPI deployment.

Replace all performance claims with the actual benchmark results after experimentation.

---

# 36. Engineering Principles

1. **Benchmark before fine-tuning.**
2. **Never rely only on exact SQL matching.**
3. **Use execution accuracy as the primary metric.**
4. **Test unseen schemas.**
5. **Keep a clean held-out evaluation set.**
6. **Never execute arbitrary generated SQL on a production database.**
7. **Track every training experiment.**
8. **Analyze failures, not just aggregate accuracy.**
9. **Prefer high-quality data over massive synthetic datasets.**
10. **Demonstrate the complete system, not only the trained adapter.**

---

# 37. Project Goal

The final project should demonstrate that the developer understands:

```text
LLMs
+
SLMs
+
Instruction Tuning
+
LoRA
+
QLoRA
+
PEFT
+
Dataset Engineering
+
PostgreSQL
+
SQLAlchemy
+
Evaluation
+
Inference Optimization
+
API Development
+
AI Safety
+
Productionization
```

The strongest part of the project is the **base-model → fine-tuning → execution-based evaluation → deployment** story.
