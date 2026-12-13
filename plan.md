# 7-Day Project Plan: Fraud Investigation & Transaction Triage Copilot

**Goal:** Build an end-to-end, resume-ready Agentic AI + Machine Learning fintech project using **Qwen APIs** in 7 days.

---

## 1. System Architecture

```text
  [ Flagged Transaction ]
             │
             ▼
  1. ML Risk Scorer (LightGBM + SHAP)        <-- Classical ML (No LLM cost)
     "Risk: 91% | Top reasons: High amount, Unusual hour"
             │
       ┌─────┴──────────────────┐
       ▼                        ▼
  2. Investigator Agent    3. Policy Agent   <-- Fast / Cheap Qwen Model
     (SQL tools on DuckDB)    (RAG on ChromaDB)
     "Checks user history,    "Finds matching
      velocity & location"     bank fraud rules"
       └─────┬──────────────────┘
             ▼
  4. Decision & Report Agent                 <-- Stronger Qwen Model
     Combines ML + SQL + Rules -> Strict JSON Report
     (Action: APPROVE / ESCALATE / BLOCK + SAR Draft)
             │
             ▼
     [ Guardrail Check ] --(Missing citation / invalid JSON?)--> Retry once
             │
             ▼
     [ Streamlit Dashboard ]
```

---

## 2. Tech Stack (100% Free Except Qwen API)

| Component | Tool | Purpose |
| :--- | :--- | :--- |
| **Dataset** | Sparkov Credit Card Fraud (Kaggle) | Realistic transaction data (merchant, category, amount, city, lat/long, timestamp). Use a 50k–100k row slice for speed. |
| **Database** | DuckDB | Fast, local, single-file SQL database with zero server setup. |
| **ML Model** | LightGBM + SHAP | Scores transactions and explains the top 3 risk factors. |
| **Policy RAG** | ChromaDB + `BAAI/bge-small-en-v1.5` | Local vector store over 8–10 Markdown fraud & AML policy files. |
| **Multi-Agent Graph** | LangGraph + OpenAI-compatible Qwen API | Orchestrates agents, tool calls, model routing, and retry loops. |
| **Output Validation** | Pydantic | Enforces structured, valid JSON for every final case report. |
| **Frontend / Demo** | Streamlit | Interactive fraud-analyst dashboard to inspect cases and live agent traces. |

---

## 3. Day-by-Day Build Schedule

| Day | Focus | Checklist | End-of-Day Deliverable |
| :--- | :--- | :--- | :--- |
| **Day 1** | **Data & ML Baseline** | - [ ] Download Sparkov dataset and slice 50k–100k rows.<br>- [ ] Load data into `data/transactions.duckdb`.<br>- [ ] Train `LightGBM` fraud classifier (handle class imbalance).<br>- [ ] Add `SHAP` to extract top 3 risk factors per transaction. | Saved ML model + `ml/scorer.py` that returns fraud probability and top 3 SHAP reasons for any transaction ID. |
| **Day 2** | **SQL Tools & Policy RAG** | - [ ] Build 4 read-only, parameterized DuckDB SQL tools (`get_user_spending_stats`, `get_recent_transactions`, `get_geo_velocity`, `get_merchant_risk`).<br>- [ ] Write 8–10 clear Markdown fraud/AML policy rules (`POL-01` to `POL-10`) in `data/policies/`.<br>- [ ] Embed and index policies into local `ChromaDB`. | Tested Python tool functions in `agents/tools.py` (working independently before LLM integration). |
| **Day 3** | **Core Multi-Agent Graph** | - [ ] Configure Qwen API credentials in `.env` (DashScope or OpenRouter).<br>- [ ] Define `CaseReport` Pydantic schema in `agents/schemas.py`.<br>- [ ] Build `LangGraph` workflow connecting **Investigator Agent**, **Policy Agent**, and **Decision Agent**. | Working CLI run: input a transaction ID -> output a structured JSON case report with evidence and policy citations. |
| **Day 4** | **Guardrails & Model Routing** | - [ ] Add a Guardrail node to verify valid JSON and confirm cited policy IDs exist (retry once on failure).<br>- [ ] Implement **Model Routing**: cheap/fast Qwen for Investigator & Policy agents; stronger Qwen for Decision agent.<br>- [ ] Track token count, latency, and estimated API cost per case. | Self-correcting graph that logs exact cost and latency for every investigation. |
| **Day 5** | **Evaluation & Benchmarking** | - [ ] Curate 25–30 test cases in `eval/test_cases.json` (clear fraud, false positives, borderline cases) with expected action and policy IDs.<br>- [ ] Run `eval/run_eval.py` comparing **All-Large Qwen** vs. **Routed Qwen**. | Benchmark table showing triage accuracy, policy citation accuracy, latency, and % cost savings. |
| **Day 6** | **Streamlit Dashboard** | - [ ] Build `app.py` with a sidebar to pick flagged transactions.<br>- [ ] Display ML risk score + SHAP explanation.<br>- [ ] Stream/display step-by-step agent findings, final `APPROVE / ESCALATE / BLOCK` decision, SAR draft, and run cost. | Interactive local web app ready for demo. |
| **Day 7** | **Polish & Portfolio Release** | - [ ] Clean up code, verify `.env.example` and `requirements.txt`.<br>- [ ] Fill in benchmark results and screenshots in `README.md`.<br>- [ ] Record a 60–90 second demo video/GIF.<br>- [ ] Push to GitHub and draft resume bullet points. | Complete, portfolio-ready GitHub repository. |

---

## 4. Target Folder Structure

```text
fraud-triage-copilot/
├── data/
│   ├── transactions.duckdb        # Loaded Sparkov dataset slice
│   └── policies/                  # 8-10 Markdown fraud & AML policy documents
├── ml/
│   ├── train_model.py             # Trains LightGBM fraud detector
│   └── scorer.py                  # Scores a transaction + SHAP top risk factors
├── agents/
│   ├── tools.py                   # Read-only DuckDB SQL tools + ChromaDB RAG tool
│   ├── schemas.py                 # Pydantic schema for structured CaseReport
│   └── graph.py                   # LangGraph multi-agent workflow, routing & guardrails
├── eval/
│   ├── test_cases.json            # 25-30 labeled evaluation transactions
│   └── run_eval.py                # Automated evaluation & cost-routing benchmark
├── app.py                         # Streamlit fraud analyst dashboard
├── .env.example                   # API key & model config template
├── requirements.txt
├── plan.md
└── README.md
```

---

## 5. Scope-Control Rules (How to Finish in 7 Days)

1. **Use parameterized SQL tools, not free-form Text-to-SQL:** Pre-defined read-only SQL functions are safer, faster, cheaper on tokens, and more realistic for fintech compliance.
2. **Keep the data slice lightweight:** 50k–100k rows train in seconds and keep DuckDB queries instant.
3. **Prioritize Day 5 (Evaluation):** Objective benchmark numbers (accuracy + Qwen cost reduction) are the strongest resume differentiator.
