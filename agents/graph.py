"""
This file builds the LangGraph multi-agent workflow for fraud investigation.
It connects the ML scorer, Investigator Agent, Policy Agent and Decision Agent.
"""

import json
import os
import sys
from typing import Any, Dict, List, TypedDict

import duckdb
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from agents.schemas import CaseReport
from agents.tools import FraudSQLTools, PolicyRAGTool
from ml.scorer import FraudScorer

class TriageState(TypedDict, total=False):
    '''
    Shared state dictionary passed between all nodes in the LangGraph workflow.
    '''
    transaction_id: str
    ml_result: Dict[str, Any]
    sql_evidence: Dict[str, Any]
    investigator_summary: str
    retrieved_policies: List[Dict[str, Any]]
    policy_summary: str
    final_report: Dict[str, Any]

class FraudTriageGraph:
    '''
    Orchestrates ML scoring and Qwen multi-agent fraud investigation.
    '''

    def __init__(
        self,
        db_path="data/transactions.duckdb",
        model_path="ml/artifacts/fraud_model.joblib",      
    ):
        '''
        Load environment variables, tools, Qwen models and compile the graph.
        '''
        # load Qwen API key and model names from .env
        load_dotenv()

        api_key = os.getenv("DASHSCOPE_API_KEY")
        base_url = os.getenv(
            "DASHSCOPE_BASE_URL",
            "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
        )
        fast_model = os.getenv("QWEN_FAST_MODEL", "qwen4-35b-a3b")
        strong_model = os.getenv("QWEN_STRONG_MODEL", "qwen4-max")

        # initialize ML scorer and SQL + RAG tools
        self.scorer = FraudScorer(db_path=db_path, model_path=model_path)
        self.sql_tools = FraudSQLTools(db_path=db_path)
        self.rag_tool = PolicyRAGTool()

        # create fast QWEN client for Investigator and Policy agents
        self.fast_llm = ChatOpenAI(
            model=fast_model,
            api_key=api_key,
            base_url=base_url,
            temperature=0.0
        )

        # create stronger QWEN client for the final Decision agent
        self.strong_llm = ChatOpenAI(
            model=strong_model,
            api_key=api_key,
            base_url=base_url,
            temperature=0.0
        )

        # build and compile the LangGraph workflow
        self.app = self._build_graph()

    def _build_graph(self):
        '''
        Connect the 4 investigation nodes in order and compile the graph.
        '''
        workflow = StateGraph(TriageState)

        # register each step as a graph node
        workflow.add_node("ml_scorer", self._ml_score_node)
        workflow.add_node("investigator", self._investigator_node)
        workflow.add_node("policy_checker", self._policy_node)
        workflow.add_node("decision_maker", self._decision_node)

        # define the step-by-step execution flow
        workflow.set_entry_point("ml_scorer")
        workflow.add_edge("ml_scorer", "investigator")
        workflow.add_edge("investigator", "policy_checker")
        workflow.add_edge("policy_checker", "decision_maker")
        workflow.add_edge("decision_maker", END)

        return workflow.compile()

    def _ml_score_node(self, state: TriageState):
        '''
        Score the transaction with LightGBM and extract top 3 SHAP risk factors.
        '''
        trans_id = state['transaction_id']
        ml_result = self.scorer.score_transaction(trans_id, top_k=3)
        return {"ml_result": ml_result}

    def _investigator_node(self, state: TriageState):
        '''
        Run all 4 DuckDB SQL tools and summarize the customer behaviour findings.
        '''
        trans_id = state["transaction_id"]
        ml_result = state["ml_result"]

        # gather all factual SQL evidence from DuckDB
        sql_evidence = {
            "spending_stats": self.sql_tools.get_user_spending_stats(trans_id),
            "recent_transactions": self.sql_tools.get_recent_transactions(trans_id, limit=5),
            "geo_velocity": self.sql_tools.get_geo_velocity(trans_id),
            "merchant_risk": self.sql_tools.get_merchant_risk(trans_id)
        }

        # ask fast Qwen to write a concise factual summary of the SQL evidence
        system_prompt = (
            "You are a bank fraud investigator. Summarize the factual anomalies and "
            "normal signals from the ML score and DuckDB SQL evidence in 4 to 6 short "
            "bullet points. Use only numbers present in the data."
        )
        user_prompt = (
            f"ML Result:\n{json.dumps(ml_result, indent=2)}\n\n"
            f"SQL Evidence:\n{json.dumps(sql_evidence, indent=2)}"
        )

        response = self.fast_llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )

        return {
            "sql_evidence": sql_evidence,
            "investigator_summary": response.content,
        }

    def _policy_node(self, state: TriageState):
        '''
        Retrieve matching bank policies via ChromaDB and identifying triggered rules.
        '''
        ml_result = state['ml_result']
        inv_summary = state['investigator_summary']

        # build a search query from transaction details and investigator findings
        search_query = (
            f"amount {ml_result['amount']} category {ml_result['category']} "
            f"time {ml_result['trans_time']} fraud probability {ml_result['fraud_probability']}. "
            f"{inv_summary}"
        )

        # search ChromaDB for the top 5 most relevant bank policies
        retrieved_policies = self.rag_tool.search_policies(search_query, top_k=5)

        # ask fast Qwen to check which retrieved policies are actually triggered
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

        response = self.fast_llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )

        return {
            "retrieved_policies": retrieved_policies,
            "policy_summary": response.content,
        }

    def _clean_json(self, raw_text: str):
        '''
        Strip markdown code fences if the LLM wraps its JSON output.
        '''
        text = raw_text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            lines = [line for line in lines if not line.strip().startswith("```")]
            text = "\n".join(lines).strip()
        return text

    def _decision_node(self, state: TriageState):
        '''
        Synthesize all evidence into a strict Pydantic-validated CaseReport.
        '''
        ml_result = state["ml_result"]
        inv_summary = state["investigator_summary"]
        policy_summary = state["policy_summary"]
        retrieved_ids = [p["policy_id"] for p in state["retrieved_policies"]]

        # ask stronger Qwen to output strict JSON matching CaseReport
        system_prompt = (
            "You are a senior bank fraud decision officer. Synthesize the ML score, "
            "investigator findings, and compliance policy check into a final decision. "
            "Respond with ONLY valid JSON (no markdown, no extra text) with these exact keys: "
            "transaction_id, recommended_action (APPROVE, ESCALATE, or BLOCK_AND_ESCALATE), "
            "confidence (LOW, MEDIUM, or HIGH), ml_fraud_probability (float), "
            "key_evidence (list of strings), cited_policies (list of policy IDs), "
            "sar_summary (string). Only cite Policy IDs from the retrieved policies."
        )
        user_prompt = (
            f"Transaction ID: {state['transaction_id']}\n"
            f"ML Fraud Probability: {ml_result['fraud_probability']}\n"
            f"Allowed Policy IDs: {retrieved_ids}\n\n"
            f"Investigator Findings:\n{inv_summary}\n\n"
            f"Policy Compliance Check:\n{policy_summary}"
        )

        response = self.strong_llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )

        # clean any markdown fences and validate strictly with Pydantic
        cleaned = self._clean_json(response.content)
        report = CaseReport.model_validate_json(cleaned)

        return {"final_report": report.model_dump()}

    def investigate(self, transaction_id: str):
        '''
        Run the full multi-agent investigation for one transaction ID.
        '''
        result_state = self.app.invoke({"transaction_id": str(transaction_id)})
        return result_state["final_report"]


if __name__ == "__main__":
    # use a transaction ID from CLI arguments, or pick the latest unseen fraud row
    if len(sys.argv) > 1:
        trans_id = sys.argv[1]
    else:
        con = duckdb.connect("data/transactions.duckdb", read_only=True)
        sample = con.execute(
            "SELECT trans_num FROM transactions WHERE is_fraud = 1 ORDER BY unix_time DESC LIMIT 1"
        ).fetchone()
        con.close()
        trans_id = sample[0]

    print(f"Running Day 3 Multi-Agent Investigation for: {trans_id}\n")
    triage_graph = FraudTriageGraph()
    case_report = triage_graph.investigate(trans_id)
    print(json.dumps(case_report, indent=2))
