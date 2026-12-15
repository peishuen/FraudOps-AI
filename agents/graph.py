'''
agents/graph.py
This file builds the LangGraph multi-agent workflow for fraud investigation.
It includes model routing, a self-correcting guardrail retry loop, and cost tracking.
'''

import json
import os
import sys
import time
from typing import Any, Dict, List, TypedDict

import duckdb
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from agents.schemas import CaseReport, RunMetrics
from agents.tools import FraudSQLTools, PolicyRAGTool
from ml.scorer import FraudScorer


class TriageState(TypedDict, total=False):
    '''Shared state dictionary passed between all nodes in the LangGraph workflow.'''

    transaction_id: str
    ml_result: Dict[str, Any]
    sql_evidence: Dict[str, Any]
    investigator_summary: str
    retrieved_policies: List[Dict[str, Any]]
    policy_summary: str
    raw_decision_json: str
    final_report: Dict[str, Any]
    guardrail_passed: bool
    guardrail_error: str
    retry_count: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


class FraudTriageGraph:
    '''Orchestrates ML scoring, Qwen agents, model routing, and guardrails.'''

    # Reference USD pricing per 1 million tokens for cost estimation
    MODEL_PRICING_PER_1M = {
        "qwen4-35b-a3b": {"input": 0.15, "output": 0.60},
        "qwen4-max": {"input": 1.60, "output": 6.40},
        "qwen-turbo": {"input": 0.05, "output": 0.20},
        "qwen-plus": {"input": 0.40, "output": 1.20},
    }

    def __init__(
        self,
        db_path="data/transactions.duckdb",
        model_path="ml/artifacts/fraud_model.joblib",
        routing_mode="routed",
    ):
        '''Load settings, tools, Qwen models for the chosen routing mode, and compile graph.'''
        load_dotenv()

        # Store routing mode ("routed" or "all_strong")
        self.routing_mode = routing_mode

        api_key = os.getenv("DASHSCOPE_API_KEY")
        base_url = os.getenv(
            "DASHSCOPE_BASE_URL",
            "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        )
        fast_model = os.getenv("QWEN_FAST_MODEL", "qwen4-35b-a3b")
        strong_model = os.getenv("QWEN_STRONG_MODEL", "qwen4-max")

        # Choose which model Investigator and Policy agents will use
        self.worker_model_name = strong_model if routing_mode == "all_strong" else fast_model
        self.decision_model_name = strong_model

        # Initialize ML scorer and SQL + RAG tools
        self.scorer = FraudScorer(db_path=db_path, model_path=model_path)
        self.sql_tools = FraudSQLTools(db_path=db_path)
        self.rag_tool = PolicyRAGTool()

        # Load valid policy IDs from disk for deterministic guardrail checks
        self.valid_policy_ids = set(self.rag_tool.get_all_policy_ids())

        # Create worker Qwen client (fast in routed mode, strong in all_strong mode)
        self.worker_llm = ChatOpenAI(
            model=self.worker_model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=0.0,
            extra_body={"enable_thinking": False},
        )

        # Create stronger Qwen client for the final Decision agent (thinking enabled for deeper compliance reasoning)
        self.decision_llm = ChatOpenAI(
            model=self.decision_model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=0.0,
        )

        # Build and compile the LangGraph workflow
        self.app = self._build_graph()

    def _build_graph(self):
        '''Connect ML, Investigator, Policy, Decision, and Guardrail retry loop.'''
        workflow = StateGraph(TriageState)

        # Register all 5 graph nodes
        workflow.add_node("ml_scorer", self._ml_score_node)
        workflow.add_node("investigator", self._investigator_node)
        workflow.add_node("policy_checker", self._policy_node)
        workflow.add_node("decision_maker", self._decision_node)
        workflow.add_node("guardrail", self._guardrail_node)

        # Connect the main linear path
        workflow.set_entry_point("ml_scorer")
        workflow.add_edge("ml_scorer", "investigator")
        workflow.add_edge("investigator", "policy_checker")
        workflow.add_edge("policy_checker", "decision_maker")
        workflow.add_edge("decision_maker", "guardrail")

        # Connect conditional retry edge from guardrail back to decision_maker
        workflow.add_conditional_edges(
            "guardrail",
            self._guardrail_router,
            {
                "retry": "decision_maker",
                "done": END,
            },
        )

        return workflow.compile()

    def _extract_tokens(self, response):
        '''Read input and output token counts from a LangChain response.'''
        usage = getattr(response, "usage_metadata", None) or {}
        in_tokens = int(usage.get("input_tokens", 0))
        out_tokens = int(usage.get("output_tokens", 0))
        return in_tokens, out_tokens

    def _calc_cost(self, model_name: str, input_tokens: int, output_tokens: int):
        '''Estimate API cost in USD from token counts and model pricing.'''
        rates = self.MODEL_PRICING_PER_1M.get(model_name, {"input": 0.50, "output": 1.50})
        cost = (input_tokens / 1_000_000) * rates["input"] + (output_tokens / 1_000_000) * rates["output"]
        return cost

    def _ml_score_node(self, state: TriageState):
        '''Score the transaction with LightGBM and extract top 3 SHAP risk factors.'''
        trans_id = state["transaction_id"]
        ml_result = self.scorer.score_transaction(trans_id, top_k=3)
        return {"ml_result": ml_result}

    def _investigator_node(self, state: TriageState):
        '''Run all 4 DuckDB SQL tools and summarize the customer behavior findings.'''
        trans_id = state["transaction_id"]
        ml_result = state["ml_result"]

        # Gather all factual SQL evidence from DuckDB
        sql_evidence = {
            "spending_stats": self.sql_tools.get_user_spending_stats(trans_id),
            "recent_transactions": self.sql_tools.get_recent_transactions(trans_id, limit=5),
            "geo_velocity": self.sql_tools.get_geo_velocity(trans_id),
            "merchant_risk": self.sql_tools.get_merchant_risk(trans_id),
        }

        system_prompt = (
            "You are a bank fraud investigator. Summarize the factual anomalies and "
            "normal signals from the ML score and DuckDB SQL evidence in 4 to 6 short "
            "bullet points. Use only numbers present in the data."
        )
        user_prompt = (
            f"ML Result:\n{json.dumps(ml_result, indent=2)}\n\n"
            f"SQL Evidence:\n{json.dumps(sql_evidence, indent=2)}"
        )

        response = self.worker_llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )

        # Accumulate token counts and cost
        in_tok, out_tok = self._extract_tokens(response)
        call_cost = self._calc_cost(self.worker_model_name, in_tok, out_tok)

        return {
            "sql_evidence": sql_evidence,
            "investigator_summary": response.content,
            "input_tokens": state.get("input_tokens", 0) + in_tok,
            "output_tokens": state.get("output_tokens", 0) + out_tok,
            "estimated_cost_usd": state.get("estimated_cost_usd", 0.0) + call_cost,
        }

    def _policy_node(self, state: TriageState):
        '''Retrieve matching bank policies via ChromaDB and identify triggered rules.'''
        ml_result = state["ml_result"]
        inv_summary = state["investigator_summary"]

        search_query = (
            f"amount {ml_result['amount']} category {ml_result['category']} "
            f"time {ml_result['trans_time']} fraud probability {ml_result['fraud_probability']}. "
            f"{inv_summary}"
        )

        # Search ChromaDB for the top 5 most relevant bank policies
        retrieved_policies = self.rag_tool.search_policies(search_query, top_k=5)

        system_prompt = (
            "You are a bank fraud compliance analyst. Compare the investigator findings "
            "against the retrieved bank policies. List only the Policy IDs whose trigger "
            "conditions are actually met, and briefly explain why each applies."
        )
        user_prompt = (
            f"ML Result:\n{json.dumps(ml_result, indent=2)}\n\n"
            f"Investigator Findings:\n{inv_summary}\n\n"
            f"Retrieved Policies:\n{json.dumps(retrieved_policies, indent=2)}"
        )

        response = self.worker_llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )

        # Accumulate token counts and cost
        in_tok, out_tok = self._extract_tokens(response)
        call_cost = self._calc_cost(self.worker_model_name, in_tok, out_tok)

        return {
            "retrieved_policies": retrieved_policies,
            "policy_summary": response.content,
            "input_tokens": state.get("input_tokens", 0) + in_tok,
            "output_tokens": state.get("output_tokens", 0) + out_tok,
            "estimated_cost_usd": state.get("estimated_cost_usd", 0.0) + call_cost,
        }

    def _clean_json(self, raw_text: str):
        '''Strip markdown code fences if the LLM wraps its JSON output.'''
        text = raw_text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            lines = [line for line in lines if not line.strip().startswith("```")]
            text = "\n".join(lines).strip()
        return text

    def _decision_node(self, state: TriageState):
        '''Ask stronger Qwen to produce a strict JSON CaseReport (supports retry feedback).'''
        ml_result = state["ml_result"]
        inv_summary = state["investigator_summary"]
        policy_summary = state["policy_summary"]
        retrieved_ids = [p["policy_id"] for p in state["retrieved_policies"]]
        previous_error = state.get("guardrail_error", "")

        system_prompt = (
            "You are a senior bank fraud decision officer. Synthesize the ML score, "
            "investigator findings, and compliance policy check into a final decision. "
            "Respond with ONLY valid JSON (no markdown, no extra text) with these exact keys: "
            "transaction_id, recommended_action (APPROVE, ESCALATE, or BLOCK_AND_ESCALATE), "
            "confidence (LOW, MEDIUM, or HIGH), ml_fraud_probability (float), "
            "key_evidence (list of strings), cited_policies (list of policy IDs), "
            "sar_summary (string). Only cite Policy IDs from the allowed list."
        )
        user_prompt = (
            f"Transaction ID: {state['transaction_id']}\n"
            f"ML Fraud Probability: {ml_result['fraud_probability']}\n"
            f"Allowed Policy IDs: {retrieved_ids}\n\n"
            f"Investigator Findings:\n{inv_summary}\n\n"
            f"Policy Compliance Check:\n{policy_summary}"
        )

        # Include guardrail feedback if this is a retry attempt
        if previous_error:
            user_prompt += (
                f"\n\nIMPORTANT FIX REQUIRED: Your previous output failed validation "
                f"with this error: {previous_error}. Fix it and return ONLY valid JSON."
            )

        response = self.decision_llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )

        # Accumulate token counts and cost
        in_tok, out_tok = self._extract_tokens(response)
        call_cost = self._calc_cost(self.decision_model_name, in_tok, out_tok)

        return {
            "raw_decision_json": response.content,
            "input_tokens": state.get("input_tokens", 0) + in_tok,
            "output_tokens": state.get("output_tokens", 0) + out_tok,
            "estimated_cost_usd": state.get("estimated_cost_usd", 0.0) + call_cost,
        }

    def _guardrail_node(self, state: TriageState):
        '''Verify valid CaseReport JSON and confirm every cited policy ID exists.'''
        cleaned = self._clean_json(state.get("raw_decision_json", ""))
        retries = state.get("retry_count", 0)

        # Check 1: Validate strict JSON against the Pydantic CaseReport schema
        try:
            report = CaseReport.model_validate_json(cleaned)
        except Exception as err:
            return {
                "guardrail_passed": False,
                "guardrail_error": f"Invalid JSON or schema: {err}",
                "retry_count": retries + 1,
            }

        # Check 2: Confirm at least one policy is cited
        if not report.cited_policies:
            return {
                "guardrail_passed": False,
                "guardrail_error": "cited_policies cannot be empty. Cite at least one valid policy ID.",
                "retry_count": retries + 1,
            }

        # Check 3: Confirm every cited policy ID exists in data/policies/
        invalid_ids = [pid for pid in report.cited_policies if pid not in self.valid_policy_ids]
        if invalid_ids:
            return {
                "guardrail_passed": False,
                "guardrail_error": (
                    f"Hallucinated policy IDs found: {invalid_ids}. "
                    f"Only use valid IDs: {sorted(self.valid_policy_ids)}"
                ),
                "retry_count": retries + 1,
            }

        # All checks passed
        return {
            "final_report": report.model_dump(),
            "guardrail_passed": True,
            "guardrail_error": "",
        }

    def _guardrail_router(self, state: TriageState):
        '''Retry decision_maker at most once when the guardrail check fails.'''
        if state.get("guardrail_passed"):
            return "done"
        if state.get("retry_count", 0) <= 1:
            return "retry"
        return "done"

    def investigate(self, transaction_id: str):
        '''Run the full investigation and return the report, metrics, and trace.'''
        start_time = time.perf_counter()

        # Run the LangGraph state machine
        result_state = self.app.invoke(
            {
                "transaction_id": str(transaction_id),
                "retry_count": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "estimated_cost_usd": 0.0,
            }
        )

        latency = round(time.perf_counter() - start_time, 2)
        in_tok = result_state.get("input_tokens", 0)
        out_tok = result_state.get("output_tokens", 0)

        # Build validated RunMetrics summary
        metrics = RunMetrics(
            routing_mode=self.routing_mode,
            latency_seconds=latency,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            estimated_api_cost_usd=round(result_state.get("estimated_cost_usd", 0.0), 6),
            guardrail_passed=bool(result_state.get("guardrail_passed", False)),
            guardrail_retries=int(result_state.get("retry_count", 0)),
        )

        return {
            "report": result_state.get("final_report"),
            "metrics": metrics.model_dump(),
            "trace": {
                "ml_result": result_state.get("ml_result"),
                "sql_evidence": result_state.get("sql_evidence"),
                "investigator_summary": result_state.get("investigator_summary"),
                "policy_summary": result_state.get("policy_summary"),
            },
        }


if __name__ == "__main__":
    # Use a transaction ID from CLI arguments, or pick the latest unseen fraud row
    if len(sys.argv) > 1:
        trans_id = sys.argv[1]
    else:
        con = duckdb.connect("data/transactions.duckdb", read_only=True)
        sample = con.execute(
            "SELECT trans_num FROM transactions WHERE is_fraud = 1 ORDER BY unix_time DESC LIMIT 1"
        ).fetchone()
        con.close()
        trans_id = sample[0]

    print(f"Running Day 4 Routed Investigation for: {trans_id}\n")
    triage_graph = FraudTriageGraph(routing_mode="routed")
    output = triage_graph.investigate(trans_id)

    print("=== FINAL CASE REPORT ===")
    print(json.dumps(output["report"], indent=2))
    print("\n=== RUN METRICS ===")
    print(json.dumps(output["metrics"], indent=2))