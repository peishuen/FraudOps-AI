'''
eval/build_test_cases.py
This file curates 25 real unseen test cases from the last 20 percent of DuckDB.
It labels each case with expected actions and policy IDs and saves eval/test_cases.json.
'''

import json
import random
from pathlib import Path
import duckdb
import pandas as pd

from agents.tools import FraudSQLTools
from ml.scorer import FraudScorer


class TestCaseBuilder:
    '''Selects clear fraud, clear normal, and borderline cases from unseen DuckDB rows.'''

    def __init__(
        self,
        db_path="data/transactions.duckdb",
        model_path="ml/artifacts/fraud_model.joblib",
        output_path="eval/test_cases.json",
    ):
        '''Initialize DuckDB path, ML scorer, SQL tools, and output file path.'''
        self.db_path = str(db_path)
        self.output_path = Path(output_path)
        self.scorer = FraudScorer(db_path=db_path, model_path=model_path)
        self.sql_tools = FraudSQLTools(db_path=db_path)

    def _detect_expected_policies(self, ml_result, spending, velocity, geo, merchant):
        '''Determine which bank policies are triggered based on exact factual thresholds.'''
        policies = []
        amount = ml_result["amount"]
        prob = ml_result["fraud_probability"]
        hour = pd.to_datetime(ml_result["trans_time"]).hour
        ratio = spending.get("amount_to_avg_ratio") or 0.0

        # POL-01: High-Value Spending Anomaly
        if ratio >= 5.0 or (amount > 1000.0 and prob > 0.70):
            policies.append("POL-01")

        # POL-02: Impossible Travel and Geo-Velocity
        if geo.get("is_impossible_travel"):
            policies.append("POL-02")

        # POL-03: High-Frequency Card Velocity
        if velocity["txns_last_1h"] >= 4 or velocity["txns_last_24h"] >= 10:
            policies.append("POL-03")

        # POL-04: High-Value Off-Hours Activity
        if (hour < 6 or hour >= 22) and amount > 300.0:
            policies.append("POL-04")

        # POL-05: High-Risk Merchant or Category
        if (
            merchant["merchant_fraud_rate_pct"] >= 2.0
            or merchant["category_fraud_rate_pct"] >= 2.0
        ) and (prob > 0.60 or ratio >= 3.0):
            policies.append("POL-05")

        # POL-07: Low-Risk False Positive Approval
        if not policies and prob < 0.35 and ratio < 2.0:
            policies.append("POL-07")

        return policies

    def _build_case(self, trans_num, label_type, is_fraud):
        '''Score one transaction, inspect SQL facts, and build a labeled test case dict.'''
        ml_result = self.scorer.score_transaction(trans_num, top_k=3)
        spending = self.sql_tools.get_user_spending_stats(trans_num)
        velocity = self.sql_tools.get_recent_transactions(trans_num, limit=5)
        geo = self.sql_tools.get_geo_velocity(trans_num)
        merchant = self.sql_tools.get_merchant_risk(trans_num)

        expected_policies = self._detect_expected_policies(
            ml_result, spending, velocity, geo, merchant
        )

        # Assign expected actions based on case type
        if label_type == "clear_fraud":
            expected_actions = ["BLOCK_AND_ESCALATE"]
        elif label_type == "clear_normal":
            expected_actions = ["APPROVE"]
        else:
            # Borderline alerts should be escalated or approved after review
            expected_actions = ["ESCALATE", "APPROVE"]

        return {
            "transaction_id": str(trans_num),
            "case_type": label_type,
            "actual_is_fraud": int(is_fraud),
            "ml_fraud_probability": ml_result["fraud_probability"],
            "amount": ml_result["amount"],
            "expected_actions": expected_actions,
            "expected_policies": expected_policies,
        }

    def build_and_save(self, n_fraud=10, n_normal=10, n_borderline=5):
        '''Select 25 unseen test transactions and save them to eval/test_cases.json.'''
        con = duckdb.connect(self.db_path, read_only=True)

        # Load the unseen last 20 percent of rows once for fast batch scoring
        unseen_df = con.execute(
            """
            SELECT * FROM transactions
            ORDER BY unix_time ASC
            OFFSET 64000
            """
        ).fetchdf()
        con.close()

        # Score all unseen rows in one fast vectorized batch (no SHAP needed yet)
        X_unseen = self.scorer.feature_builder.transform(unseen_df)
        unseen_df["ml_prob"] = self.scorer.model.predict_proba(X_unseen)[:, 1]

        # Sort newest first so we pick the latest unseen alerts
        unseen_df = unseen_df.sort_values("unix_time", ascending=False)

        fraud_candidates = unseen_df[
            (unseen_df["is_fraud"] == 1) & (unseen_df["ml_prob"] >= 0.80)
        ]["trans_num"].tolist()
        normal_candidates = unseen_df[
            (unseen_df["is_fraud"] == 0) & (unseen_df["ml_prob"] < 0.35)
        ]["trans_num"].tolist()
        borderline_candidates = unseen_df[
            (unseen_df["is_fraud"] == 0) & (unseen_df["ml_prob"] >= 0.40)
        ]["trans_num"].tolist()

        cases = []

        # 1. Pick clear fraud cases with at least 1 triggered policy
        fraud_count = 0
        for tid in fraud_candidates:
            if fraud_count >= n_fraud:
                break
            case = self._build_case(tid, "clear_fraud", 1)
            if case["expected_policies"]:
                cases.append(case)
                fraud_count += 1

        # 2. Pick clear normal cases eligible for POL-07
        normal_count = 0
        for tid in normal_candidates:
            if normal_count >= n_normal:
                break
            case = self._build_case(tid, "clear_normal", 0)
            if "POL-07" in case["expected_policies"]:
                cases.append(case)
                normal_count += 1

        # 3. Pick borderline false-positive alerts (normal rows with high ML score)
        borderline_count = 0
        for tid in borderline_candidates:
            if borderline_count >= n_borderline:
                break
            case = self._build_case(tid, "borderline_fp", 0)
            cases.append(case)
            borderline_count += 1

        # Shuffle with a fixed seed so even --limit 6 mixes all 3 case types
        rng = random.Random(42)
        rng.shuffle(cases)

        # Save curated test suite to JSON
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(json.dumps(cases, indent=2), encoding="utf-8")

        print(
            f"Saved {len(cases)} test cases to {self.output_path} "
            f"(fraud={fraud_count}, normal={normal_count}, borderline={borderline_count})"
        )
        return cases


if __name__ == "__main__":
    builder = TestCaseBuilder()
    builder.build_and_save()
