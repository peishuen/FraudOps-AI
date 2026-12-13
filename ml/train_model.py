"""
Loads a slice of the Sparkov CSV into DuckDB.
Then it trains a LightGBM fraud model and saves it to disk.
"""

from pathlib import Path
import duckdb
import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report, average_precision_score, roc_auc_score

from ml.features import FeatureBuilder

class FraudModelTrainer:
    '''
    Loads data into DuckDB and trains the LightGBM fraud model.
    '''

    def __init__(
        self, 
        csv_path="data/raw/fraudTrain.csv",
        db_path="data/transactions.duckdb",
        model_path="ml/artifacts/fraud_model.joblib",
        n_rows=80000
    ):
        '''
        Set file paths and row limit for the training run.
        '''
        self.csv_path = Path(csv_path)
        self.db_path = Path(db_path)
        self.model_path = Path(model_path)
        self.n_rows = n_rows

    def load_and_save_to_duckdb(self):
        '''
        Read a CSV slice and save it into a DuckDB table. 
        '''
        # read the first n_rows so each user history stays in time order
        print(f"Loading first {self.n_rows} rows from {self.csv_path}...")
        df = pd.read_csv(self.csv_path, nrows=self.n_rows)

        # drop the extra unnamed index column if it exists
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])

        # make sure transaction ID and card number are stored as strings
        df["trans_num"] = df["trans_num"].astype(str)
        df["cc_num"] = df["cc_num"].astype(str)

        # create the data folder if it does not exist yet
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # connect to DuckDB and save the dataframe as a SQL table
        con = duckdb.connect(str(self.db_path))
        con.register("raw_df", df)
        con.execute("CREATE OR REPLACE TABLE transactions AS SELECT * FROM raw_df")
        con.close()

        print(f"Saved {len(df)} rows to DuckDB table 'transactions' in {self.db_path}.")
        return df

    def train(self, df):
        '''
        Train LightGBM on transaction fetaures and save the model bundle.        
        '''
        # sort by time so we do a clean time-based split (no future leakage)
        df = df.sort_values("unix_time").reset_index(drop=True)
        split_idx = int(len(df) * 0.8)
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]

        # fit features only on past training rows, then transform future test rows
        feature_builder = FeatureBuilder()
        X_train = feature_builder.fit_transform(train_df)
        y_train = train_df["is_fraud"].astype(int)
        X_test = feature_builder.transform(test_df)
        y_test = test_df["is_fraud"].astype(int)

        # calculate weight to handle class imbalance (eg. many normal, few fraud)
        num_normal = int((y_train == 0).sum())
        num_fraud = int((y_train == 1).sum())
        scale_pos_weight = num_normal / max(num_fraud, 1)

        print(f"Training rows: {len(X_train)} | Fraud cases: {num_fraud}")
        print(f"Using scale_pos_weight={scale_pos_weight:.2f} to handle class imbalance.")

        # create and train the LightGBM model with mild regularization
        model = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=6,
            min_child_samples=50,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            verbose=-1
        )
        model.fit(X_train, y_train)

        # evaluate model performance on test set
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob > 0.5).astype(int)

        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        
        print(f"Test ROC-AUC: {roc_auc:.4f} | Test PR-AUC: {pr_auc:.4f}")
        print(classification_report(y_test, y_pred, digits=4))

        # pack the model and feature metadata together
        model_bundle = {
            "model": model,
            "feature_columns": feature_builder.FEATURE_COLUMNS,
            "category_map": feature_builder.category_map
        }

        # save the bundle to disk
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model_bundle, self.model_path)
        print(f"Model saved to {self.model_path}.")

    def run(self):
        '''
        Run the full data load and model training pipeline.
        '''
        df = self.load_and_save_to_duckdb()
        self.train(df)

if __name__ == "__main__":
    trainer = FraudModelTrainer()
    trainer.run()