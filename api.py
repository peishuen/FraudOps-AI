'''
api.py
FastAPI backend for the FraudOps AI Copilot web dashboard.
Serves the Tailwind UI, instant ML previews, live SSE agent streaming, and persistent audit logging.
'''

from datetime import datetime
import json
from pathlib import Path
import time
import duckdb
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from agents.graph import FraudTriageGraph
from agents.schemas import RunMetrics
from agents.tools import FraudSQLTools
from ml.scorer import FraudScorer


class AuditEntryRequest(BaseModel):
    '''Request payload when an analyst confirms or overrides an AI decision.'''

    transaction_id: str
    ai_verdict: str
    analyst_final: str
    policies: str
    cost_usd: float


class FraudAPIService:
    '''Encapsulates ML scoring, SQL previews, LangGraph streaming, and audit storage.'''

    def __init__(self):
        '''Initialize lazy service caches and file paths.'''
        self.db_path = "data/transactions.duckdb"
        self.cases_path = Path("eval/test_cases.json")
        self.benchmark_path = Path("eval/benchmark_results.json")
        self.audit_path = Path("data/audit_log.json")

        # Lazy-loaded heavy components so server startup is fast
        self._scorer = None
        self._sql_tools = None
        self._graphs = {}

    def get_scorer(self):
        '''Load and cache the LightGBM + SHAP scorer once.'''
        if self._scorer is None:
            self._scorer = FraudScorer()
        return self._scorer

    def get_sql_tools(self):
        '''Load and cache the read-only DuckDB SQL tools once.'''
        if self._sql_tools is None:
            self._sql_tools = FraudSQLTools(db_path=self.db_path)
        return self._sql_tools

    def get_graph(self, routing_mode: str):
        '''Load and cache the LangGraph workflow per routing mode.'''
        mode = "all_strong" if routing_mode == "all_strong" else "routed"
        if mode not in self._graphs:
            self._graphs[mode] = FraudTriageGraph(routing_mode=mode)
        return self._graphs[mode]

    def load_cases(self):
        '''Load the 25 curated unseen test cases or fall back to DuckDB.'''
        if self.cases_path.exists():
            return json.loads(self.cases_path.read_text(encoding="utf-8"))

        con = duckdb.connect(self.db_path, read_only=True)
        rows = con.execute(
            "SELECT trans_num, amt, is_fraud FROM transactions ORDER BY unix_time DESC LIMIT 20"
        ).fetchall()
        con.close()

        return [
            {
                "transaction_id": str(r[0]),
                "case_type": "clear_fraud" if r[2] == 1 else "clear_normal",
                "ml_fraud_probability": 0.9 if r[2] == 1 else 0.1,
                "amount": float(r[1]),
            }
            for r in rows
        ]

    def load_benchmark(self):
        '''Load Day 5 benchmark results JSON if available.'''
        if self.benchmark_path.exists():
            return json.loads(self.benchmark_path.read_text(encoding="utf-8"))
        return None

    def load_audit_log(self):
        '''Load persistent analyst audit log from data/audit_log.json.'''
        if self.audit_path.exists():
            return json.loads(self.audit_path.read_text(encoding="utf-8"))
        return []

    def add_audit_entry(self, req: AuditEntryRequest):
        '''Append a new analyst sign-off entry to disk and return updated log.'''
        log = self.load_audit_log()
        entry = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "transaction_id": req.transaction_id,
            "transaction_short": req.transaction_id[:12] + "...",
            "ai_verdict": req.ai_verdict,
            "analyst_final": req.analyst_final,
            "policies": req.policies,
            "cost_usd": round(float(req.cost_usd), 5),
        }
        log.insert(0, entry)

        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
        return log

    def preview_transaction(self, trans_id: str):
        '''Return instant LightGBM + SHAP risk score and DuckDB spending stats.'''
        scorer = self.get_scorer()
        sql_tools = self.get_sql_tools()

        ml_result = scorer.score_transaction(trans_id, top_k=3)
        spending = sql_tools.get_user_spending_stats(trans_id)

        return {
            "ml_result": ml_result,
            "spending": spending,
        }

    def stream_investigation(self, trans_id: str, routing_mode: str):
        '''Yield live Server-Sent Events as each LangGraph node completes.'''
        mode = "all_strong" if routing_mode == "all_strong" else "routed"
        graph = self.get_graph(mode)
        start_time = time.perf_counter()

        state = {
            "transaction_id": str(trans_id),
            "retry_count": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": 0.0,
        }

        # Stream each LangGraph step as an SSE event
        for update in graph.app.stream(state, stream_mode="updates"):
            for node_name, node_output in update.items():
                state.update(node_output)
                step_payload = {"event": "step", "node": node_name}

                if node_name == "ml_scorer":
                    prob = round(node_output["ml_result"]["fraud_probability"] * 100, 1)
                    step_payload["detail"] = f"ML risk scored at {prob}%"
                elif node_name == "investigator":
                    ratio = node_output["sql_evidence"]["spending_stats"].get("amount_to_avg_ratio")
                    step_payload["detail"] = f"Checked 4 DuckDB SQL tools ({ratio}x normal spend)"
                elif node_name == "policy_checker":
                    pids = [p["policy_id"] for p in node_output["retrieved_policies"]]
                    step_payload["detail"] = f"Matched bank policies: {', '.join(pids)}"
                elif node_name == "decision_maker":
                    step_payload["detail"] = "Drafted structured JSON report and SAR summary"
                elif node_name == "guardrail":
                    passed = bool(node_output.get("guardrail_passed"))
                    step_payload["detail"] = (
                        "Passed JSON and citation checks"
                        if passed
                        else "Validation issue found, retrying once"
                    )

                yield f"data: {json.dumps(step_payload)}\n\n"

        # Compute final run metrics
        latency = round(time.perf_counter() - start_time, 2)
        in_tok = state.get("input_tokens", 0)
        out_tok = state.get("output_tokens", 0)
        metrics = RunMetrics(
            routing_mode=mode,
            latency_seconds=latency,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            estimated_api_cost_usd=round(state.get("estimated_cost_usd", 0.0), 6),
            guardrail_passed=bool(state.get("guardrail_passed", False)),
            guardrail_retries=int(state.get("retry_count", 0)),
        )

        final_payload = {
            "event": "complete",
            "report": state.get("final_report"),
            "metrics": metrics.model_dump(),
            "trace": {
                "investigator_summary": state.get("investigator_summary", ""),
                "policy_summary": state.get("policy_summary", ""),
                "sql_evidence": state.get("sql_evidence", {}),
            },
        }
        yield f"data: {json.dumps(final_payload)}\n\n"


# Create FastAPI app and shared service instance
app = FastAPI(title="FraudOps AI Copilot")
service = FraudAPIService()


@app.get("/")
def serve_home():
    '''Serve the Tailwind CSS frontend HTML page.'''
    return FileResponse("static/index.html")


@app.get("/api/bootstrap")
def get_bootstrap():
    '''Return curated cases, Day 5 benchmark summary, and saved audit log.'''
    return {
        "cases": service.load_cases(),
        "benchmark": service.load_benchmark(),
        "audit_log": service.load_audit_log(),
    }


@app.get("/api/preview/{trans_id}")
def get_preview(trans_id: str):
    '''Return instant ML + SHAP score and user spending stats for one transaction.'''
    try:
        return service.preview_transaction(trans_id)
    except ValueError as err:
        raise HTTPException(status_code=404, detail=str(err))


@app.get("/api/investigate/{trans_id}")
def investigate_stream(trans_id: str, routing_mode: str = "routed"):
    '''Stream the live 5-node LangGraph investigation over Server-Sent Events.'''
    return StreamingResponse(
        service.stream_investigation(trans_id, routing_mode),
        media_type="text/event-stream",
    )


@app.post("/api/audit")
def post_audit(req: AuditEntryRequest):
    '''Persist an analyst Confirm or Override decision and return updated log.'''
    updated_log = service.add_audit_entry(req)
    return {"audit_log": updated_log}
