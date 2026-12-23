# Fraud Investigation & Transaction Triage Copilot

> **From raw fraud alert to auditable compliance report in seconds—powered by Hybrid ML (`LightGBM + SHAP`) and a cost-optimized team of Qwen AI agents.**

**Live Demo:** [https://fraudops-ai-production.up.railway.app](https://fraudops-ai-production.up.railway.app/)

---

## The Problem

Traditional fraud detection models are great at **raising alarms**, but terrible at **explaining them**. When a model flags a credit card transaction, a human fraud analyst still has to spend 15–20 minutes manually:
1. Pulling the customer's spending history and recent locations,
2. Checking merchant risk patterns,
3. Cross-referencing internal fraud & AML compliance policies, and
4. Writing up a Suspicious Activity Report (SAR) to justify blocking or approving the card.

**This project automates that entire Level-1 investigation.** Instead of relying on an LLM to do everything (expensive & hallucination-prone) or relying on ML alone (black-box alerts), it pairs a **classical ML detector** with a **multi-agent AI investigation team**.

---

## Example: What Happens in 5 Seconds

Imagine a customer's card is suddenly used for **\$2,480 at an online electronics store at 3:12 AM**:

1. **ML Risk Scorer (`LightGBM + SHAP`)** — *Zero LLM cost*
   > Flags transaction with **91.4% fraud probability**. Top drivers: `amount (+0.42)`, `hour_of_day (+0.29)`, `distance_from_home (+0.18)`.
2. **Investigator Agent (`Qwen-Fast` + `DuckDB`)**
   > Queries customer history via safe SQL tools: average spend is **\$68**, last purchase was **420 miles away 35 minutes ago**, and this merchant category has a **3.8× higher fraud rate**.
3. **Policy & Compliance Agent (`Qwen-Fast` + `ChromaDB RAG`)**
   > Retrieves matching bank rules: **`POL-02` (Impossible Travel / Geo-Velocity)** and **`POL-04` (High-Value Off-Hours Escalation)**.
4. **Decision & Report Agent (`Qwen-Strong` + `Pydantic`)**
   > Synthesizes all evidence into an auditable JSON case file, verified by a citation guardrail:

```json
{
  "transaction_id": "TXN-894120",
  "recommended_action": "BLOCK_AND_ESCALATE",
  "confidence": "HIGH",
  "cited_policies": ["POL-02", "POL-04"],
  "sar_summary": "Cardholder spent $2,480 at 03:12 AM (36x personal average) 35 minutes after a purchase 420 miles away. Violates POL-02 (geo-velocity) and POL-04 (high-value off-hours). Recommend immediate card freeze and customer verification.",
  "estimated_api_cost_usd": 0.0042
}
```

---

## System Architecture

```mermaid
flowchart TD
    A["Flagged Transaction"] --> B["1. ML Risk Scorer (LightGBM + SHAP)"]
    B --> C["2. Investigator Agent (Fast Qwen + DuckDB SQL)"]
    B --> D["3. Policy Agent (Fast Qwen + ChromaDB RAG)"]
    C --> E["4. Decision & Report Agent (Strong Qwen + Pydantic)"]
    D --> E
    E --> F{"Guardrail Check: Valid JSON & Real Policy IDs?"}
    F -- "No (Retry Once)" --> E
    F -- "Yes" --> G["FastAPI + Tailwind Analyst Dashboard (Live SSE + SAR + Cost)"]
```

---

## Engineering Highlights

- **Hybrid ML + Agentic AI:** Classical ML handles high-volume scoring cheaply and accurately; LLM agents only wake up for flagged alerts that need investigation and reasoning.
- **Tiered Qwen Model Routing:** Uses a fast, low-cost Qwen model for SQL tool-calling and RAG retrieval, and reserves a high-reasoning Qwen model solely for the final compliance decision—cutting token costs without sacrificing accuracy.
- **Safe, Parameterized SQL Tools (No Risky Free-Form SQL):** In fintech compliance, letting an LLM execute arbitrary SQL is a security risk. The Investigator Agent calls audited, read-only DuckDB functions.
- **Anti-Hallucination Guardrails:** Every final report is validated with `Pydantic`, and a deterministic guardrail verifies that every cited policy ID actually exists in the compliance handbook (auto-retrying if anything is missing).
- **Measurable Evaluation Suite:** Includes a labeled test harness measuring triage accuracy, citation accuracy, latency, and API cost per case.

---

## Evaluation Benchmarks

Tested on **25 unseen future transactions** (`10` clear fraud, `10` clear normal, and `5` borderline ML false positives from the last 20% time-split of the Sparkov dataset):

| Model Configuration | Triage Accuracy | Policy Citation Accuracy | Avg Latency | Avg Cost / Case |
| :--- | :---: | :---: | :---: | :---: |
| **All-Strong Qwen** *(`qwen4-max` baseline)* | 84.0% | 92.0% | 35.22 s | \$0.01945 |
| **Routed Qwen** *(`qwen4-35b-a3b` + `qwen4-max`)* | **92.0%** | **96.0%** | **21.00 s** | **\$0.00918** |

- **52.8% API cost reduction** per investigation with tiered Qwen model routing.
- **40.4% faster** average investigation latency (`21.00 s` vs. `35.22 s`).
- **5/5 (100%)** on borderline ML false positives (preventing unnecessary card blocks).

---

## Tech Stack

| Layer | Tools |
| :--- | :--- |
| **LLM & Agents** | Qwen API (DashScope / OpenRouter), `LangGraph`, `Pydantic` |
| **Machine Learning** | `LightGBM`, `scikit-learn`, `SHAP` |
| **Data & Retrieval** | `DuckDB` (SQL), `ChromaDB` (Vector DB), `BAAI/bge-small-en-v1.5` |
| **Frontend & API** | `FastAPI`, `Uvicorn`, `Tailwind CSS`, `Chart.js` (SSE live streaming) |

---

## Quick Start

### 1. Clone & Install
```bash
git clone <your-repo-url>
cd fraud-triage-copilot
pip install -r requirements.txt
```

### 2. Configure Qwen API
Copy `.env.example` to `.env` and add your Alibaba Cloud DashScope API key:
```env
DASHSCOPE_API_KEY=your_dashscope_api_key_here
DASHSCOPE_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1
QWEN_FAST_MODEL=qwen4-35b-a3b
QWEN_STRONG_MODEL=qwen4-max
```

### 3. Build Database & Train the Fraud Model
Place Sparkov `fraudTrain.csv` in `data/raw/fraudTrain.csv`, then run:
```bash
python -m ml.train_model
```

### 4. Launch the Analyst Dashboard
```bash
uvicorn api:app --reload
```
Then open `http://127.0.0.1:8000` in your browser.

### 5. Run the Evaluation Benchmark
```bash
python -m eval.build_test_cases
python -m eval.run_eval
```

---

## Project Structure

```text
├── data/
│   ├── transactions.duckdb        # Sparkov credit card transactions slice
│   └── policies/                  # 10 Fraud & AML compliance rules (POL-01 to POL-10)
├── ml/
│   ├── features.py                # Shared ML feature engineering (FeatureBuilder)
│   ├── train_model.py             # Time-split LightGBM training + evaluation
│   └── scorer.py                  # Fraud probability + top 3 SHAP drivers
├── agents/
│   ├── tools.py                   # Read-only DuckDB SQL tools & ChromaDB RAG
│   ├── schemas.py                 # Pydantic CaseReport & RunMetrics schemas
│   └── graph.py                   # LangGraph workflow, model routing & guardrails
├── eval/
│   ├── build_test_cases.py        # Curates 25 unseen test cases from DuckDB
│   ├── test_cases.json            # 25 labeled evaluation transactions
│   ├── run_eval.py                # Accuracy, latency & cost benchmark script
│   └── benchmark_results.json     # Saved 25-case benchmark comparison results
├── api.py                         # FastAPI backend + SSE live agent streaming
├── static/
│   └── index.html                 # Tailwind CSS + Chart.js fintech dashboard
├── .env.example
├── requirements.txt
└── plan.md                        # 7-day build roadmap
```

---

## Roadmap

See [plan.md](./plan.md) for the full 7-day implementation plan and daily milestones.
