'''
Scores a single transaction using saved LightGBM model.
Uses SHAP to explain the top 3 risk factors for that transaciton.
'''

import duckdb
import joblib
import numpy as np
import shap

from ml.features import FeatureBuilder

class FraudScorer:
    def __init__(
        self,
        db_path="data/transactions.duckdb",
        model_path="ml/artifacts/fraud_model.joblib",
    ):
        '''
        Load the saved model bundle and create the SHAP explainer.
        '''
        # store database path
        self.db_path = str(db_path)

        # load the saved model and category map
        artifact = joblib.load(model_path)
        self.model = artifact["model"]
        self.feature_columns = artifact["feature_columns"]
        self.feature_builder = FeatureBuilder(category_map=artifact["category_map"])

        # create the SHAP explainer once so scoring stays fast
        self.explainer = shap.TreeExplainer(self.model)

    def _fetch_transaction(self, trans_num):
        '''
        Query one transaction row from DuckDB by its transaction ID.
        '''
        # open a read-only connection to DuckDB
        con = duckdb.connect(self.db_path, read_only=True)

        # query the single transaction safely with a parameter
        query = "SELECT * FROM transactions WHERE trans_num = ?"
        df = con.execute(query, [str(trans_num)]).fetchdf()
        con.close()

        # raise a clear error if the transaction ID is not found
        if df.empty:
            raise ValueError(f"Transaction ID {trans_num} not found in database.")

        return df

    def score_transaction(self, trans_num, top_k=3):
        '''
        Return fraud probability and top k SHAP risk factors for one transaction.
        '''
        # fetch the raw transaction row from DuckDB
        row_df = self._fetch_transaction(trans_num)

        # build the exact same ML features used during training
        X = self.feature_builder.transform(row_df)

        # predict the probability that this transaction is fraud
        fraud_prob = float(self.model.predict_proba(X)[0, 1])

        # compute SHAP values for this single row
        shap_values = self.explainer.shap_values(X)

        # handle both older and newer SHAP ouotput formats
        if isinstance(shap_values, list):
            row_shap = np.array(shap_values[1])[0]
        else:
            row_shap = np.array(shap_values)[0]

        # pair each feature with its raw value and SHAP impact
        factors = []
        for idx, col in enumerate(self.feature_columns):
            impact = float(row_shap[idx])
            value = float(X.iloc[0][col])
            direction = "increases" if impact > 0 else "decreases"

            factors.append({
                "feature": col,
                "value": round(value, 2),
                "shap_impact": round(impact, 4),
                "direction": direction
            })

        # sort by largest absolute impact and keep the top k factors
        factors.sort(key=lambda item: abs(item["shap_impact"]), reverse=True)
        top_factors = factors[:top_k]

        # pull a few helpful transaction details for the output
        row = row_df.iloc[0]

        return {
            'transaction_id': row["trans_num"],
            "amount": float(row["amt"]),
            "merchant": str(row["merchant"]),
            "category": str(row["category"]),
            "trans_time": str(row["trans_date_trans_time"]),
            "fraud_probability": round(fraud_prob, 4),
            "top_risk_factors": top_factors
        }

if __name__ == "__main__":
    # quick test using one unseen fraud transaction from the latest 20 percent
    con = duckdb.connect("data/transactions.duckdb", read_only=True)
    sample = con.execute("SELECT trans_num FROM transactions WHERE is_fraud = 1 ORDER BY unix_time DESC LIMIT 1").fetchone()
    con.close()

    if sample is None:
        print("No fraud rows found in database.")
    else:
        scorer = FraudScorer()
        result = scorer.score_transaction(sample[0])
        print(result)
