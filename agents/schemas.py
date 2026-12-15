"""
This file defines the strict Pydantic output schema for final fraud case reports.
Every report from the Decision Agent must match this structure.
"""

from typing import List, Literal
from pydantic import BaseModel, Field

class CaseReport(BaseModel):
    '''
    Structured fraud investigation report returned by the Decision Agent.
    '''
    # unique transaction ID being investigated
    transaction_id: str = Field(description="The transaction ID from DuckDB")

    # final triage action for the fraud analyst
    recommended_action: Literal["APPROVE", "ESCALATE", "BLOCK_AND_ESCALATE"] = Field(description="Final action to take on the transaction")

    # confidence level of the final recommendation
    confidence: Literal["LOW", "MEDIUM", "HIGH"] = Field(
        description="Confidence level based on ML, SQL and policy evidence"
    )

    # raw fraud probability from LightGBM
    ml_fraud_probability: float = Field(
        ge = 0.0,
        le = 1.0,
        description = "Fraud probability score from LightGBM between 0 and 1"
    )

    # short bullet points summarizing the factual evidence found
    key_evidence: List[str] = Field(
        description="Key facts from ML SHAP factors and DuckDB SQL checks"
    )

    # list of bank policy IDs triggered by this case
    cited_policies: List[str] = Field(
        description="Exact policy IDs from the bank handbook that apply to this case"
    )

    # short suspicious activity report (SAR) or analyst closing summary
    sar_summary: str = Field(
        description="Clear compliance summary justifying the recommended action"
    )

class RunMetrics(BaseModel):
    '''Tracks model routing, latency, token usage, cost, and guardrail status.'''

    routing_mode: Literal["routed", "all_strong"]
    latency_seconds: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_api_cost_usd: float
    guardrail_passed: bool
    guardrail_retries: int