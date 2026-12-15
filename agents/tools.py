"""
This file provides two tool classes for our fraud agents:
1. FraudSQLTools for safe read-only SQL queries on DuckDB.
2. PolicyRAGTool for searching bank fraud policies in ChromaDB.
"""

import math
from pathlib import Path
import chromadb
import duckdb
from sentence_transformers import SentenceTransformer

class FraudSQLTools:
    '''
    Runs safe, read-only, parametized SQL queries on DuckDB.
    '''

    def __init__(self, db_path="data/transactions.duckdb"):
        '''
        Store the DuckDB database file path.
        '''
        self.db_path = str(db_path)

    def _connect(self):
        '''
        Open a read-only connection to DuckDB.
        '''
        return duckdb.connect(self.db_path, read_only=True)

    def _get_target_txn(self, con, trans_num):
        '''
        Fetch key fields for the target transaction ID.
        '''
        query = """
            SELECT
                trans_num,
                cc_num,
                amt,
                merchant,
                category,
                trans_date_trans_time,
                unix_time,
                merch_lat,
                merch_long
            FROM
                transactions
            WHERE
                trans_num = ?
        """
        row = con.execute(query, [str(trans_num)]).fetchone()

        # raise a clear error if the transaction ID is not in DuckDB
        if row is None:
            raise ValueError(f"Transaction not found: {trans_num}")

        return {
            "trans_num": row[0],
            "cc_num": row[1],
            "amt": float(row[2]),
            "merchant": row[3],
            "category": row[4],
            "trans_time": str(row[5]),
            "unix_time": int(row[6]),
            "merch_lat": float(row[7]),
            "merch_long": float(row[8])
        }

    def _haversine_km(self, lat1, lon1, lat2, lon2):
        '''
        Calculate distance in kilometers between two GPS points.
        '''
        # convert degrees to radians
        lat1 = math.radians(lat1)
        lon1 = math.radians(lon1)
        lat2 = math.radians(lat2)
        lon2 = math.radians(lon2)

        # compute differences
        dlat = lat2 - lat1
        dlon = lon2 - lon1

        # apply the haversine formula 
        a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
        c = 2 * math.asin(math.sqrt(a))

        # earth radius is 6371km
        return 6371.0 * c

    def get_user_spending_stats(self, trans_num):
        '''
        Return historical spending stats for the cardholder before this transaction.
        '''
        con = self._connect()
        try:
            target = self._get_target_txn(con, trans_num)

            # query only past transactions for this cardholder to avoid further leakage
            query = """
                SELECT
                    COUNT(*) AS past_txn_count,
                    AVG(amt) AS avg_amt,
                    MAX(amt) AS max_amt,
                    MIN(amt) AS min_amt
                FROM transactions
                WHERE cc_num = ? AND unix_time < ?
            """
            stats = con.execute(query, [target['cc_num'], target['unix_time']]).fetchone()
        finally:
            con.close()

        past_count = int(stats[0])
        avg_amt = float(stats[1]) if stats[1] is not None else 0.0
        max_amt = float(stats[2]) if stats[2] is not None else 0.0
        min_amt = float(stats[3]) if stats[3] is not None else 0.0

        # calculate how many times bigger this amount is than the user average
        ratio = round(target["amt"] / avg_amt, 2) if avg_amt > 0 else None

        return {
            "transaction_id": target["trans_num"],
            "current_amount": round(target["amt"], 2),
            "past_txn_count": past_count,
            "user_avg_amount": round(avg_amt, 2),
            "user_max_amount": round(max_amt, 2),
            "user_min_amount": round(min_amt, 2),
            "amount_to_avg_ratio": ratio,
        }

    def get_recent_transactions(self, trans_num, limit=5):
        '''
        return recent past transactions and 1h and 24h velocity counts.
        '''
        con = self._connect()
        try:
            target = self._get_target_txn(con, trans_num)

            # get the most recent past transactions for this cardholder
            recent_query = """
                SELECT trans_date_trans_time, merchant, category, amt
                FROM transactions
                WHERE cc_num = ? AND unix_time < ?
                ORDER BY unix_time DESC
                LIMIT ?
            """

            rows = con.execute(
                recent_query,
                [target["cc_num"], target["unix_time"], int(limit)],
            ).fetchall()

            # count transactions in the last 1 hour and lat 24 hours
            velocity_query = """
                SELECT
                    SUM(CASE WHEN unix_time >= ? - 3600 THEN 1 ELSE 0 END) AS count_1h,
                    SUM(CASE WHEN unix_time >= ? - 86400 THEN 1 ELSE 0 END) AS count_24h
                FROM transactions
                WHERE cc_num = ? AND unix_time < ?
            """
            vel = con.execute(
                velocity_query,
                [
                    target["unix_time"],
                    target["unix_time"],
                    target["cc_num"],
                    target["unix_time"],
                ],
            ).fetchone()
        finally:
            con.close()

        # format the recent transactions as a clean list of dicts
        recent_list = []
        for r in rows:
            recent_list.append(
                {
                    "trans_time": str(r[0]),
                    "merchant": str(r[1]),
                    "category": str(r[2]),
                    "amount": round(float(r[3]), 2),
                }
            )

        return {
            'transaction_id': target['trans_num'],
            'txns_last_1h': int(vel[0] or 0),
            'txns_last_24h': int(vel[1] or 0),
            'recent_transactions': recent_list,
        }

    def get_geo_velocity(self, trans_num):
        '''
        Check distance and travel speed from the cardholder previous purchase.
        '''
        con = self._connect()
        try:
            target = self._get_target_txn(con, trans_num)

            # find the single most recent purchase before this transaction
            prev_query = """
                SELECT trans_date_trans_time, unix_time, merch_lat, merch_long, merchant
                FROM transactions
                WHERE cc_num = ? AND unix_time < ?
                ORDER BY unix_time DESC
                LIMIT 1
            """
            prev = con.execute(prev_query, [target["cc_num"], target["unix_time"]]).fetchone()
        finally:
            con.close()

        # handle the case where this is the cardholder first transaction
        if prev is None:
            return {
                "transaction_id": target["trans_num"],
                "has_previous_transaction": False,
                "distance_km": 0.0,
                "time_diff_minutes": None,
                "implied_speed_kmh": 0.0,
                "is_impossible_travel": False,
            }

        # calculate distance in km and elapsed time in minutes
        distance_km = self._haversine_km(
            float(prev[2]),
            float(prev[3]),
            target["merch_lat"],
            target["merch_long"],
        )
        time_diff_seconds = max(target["unix_time"] - int(prev[1]), 1)
        time_diff_minutes = time_diff_seconds / 60.0
        time_diff_hours = time_diff_seconds / 3600.0

        # calculate implied travel speed and check against 800 km/h rule
        speed_kmh = distance_km / time_diff_hours
        is_impossible = (distance_km > 50.0) and (speed_kmh > 800.0)

        return {
            "transaction_id": target["trans_num"],
            "has_previous_transaction": True,
            "previous_merchant": str(prev[4]),
            "previous_time": str(prev[0]),
            "distance_km": round(distance_km, 2),
            "time_diff_minutes": round(time_diff_minutes, 1),
            "implied_speed_kmh": round(speed_kmh, 1),
            "is_impossible_travel": is_impossible,
        }

    def get_merchant_risk(self, trans_num):
        '''
        Return historical fraud rates for this merchant and its category.
        '''
        con = self._connect()
        try:
            target = self._get_target_txn(con, trans_num)

            # check past fraud rate for this specific merchant
            merch_query = """
                SELECT COUNT(*), AVG(is_fraud)
                FROM transactions
                WHERE merchant = ? AND unix_time < ?
            """
            m_stats = con.execute(merch_query, [target["merchant"], target["unix_time"]]).fetchone()

            # check past fraud rate for this merchant category
            cat_query = """
                SELECT COUNT(*), AVG(is_fraud)
                FROM transactions
                WHERE category = ? AND unix_time < ?
            """
            c_stats = con.execute(cat_query, [target["category"], target["unix_time"]]).fetchone()
        finally:
            con.close()

        merch_count = int(m_stats[0])
        merch_rate = round(float(m_stats[1] or 0.0) * 100, 2)
        cat_count = int(c_stats[0])
        cat_rate = round(float(c_stats[1] or 0.0) * 100, 2)

        return {
            "transaction_id": target["trans_num"],
            "merchant": target["merchant"],
            "merchant_past_txns": merch_count,
            "merchant_fraud_rate_pct": merch_rate,
            "category": target["category"],
            "category_past_txns": cat_count,
            "category_fraud_rate_pct": cat_rate,
        }


class PolicyRAGTool:
    '''
    Indexes Markdown fraud policies into ChromaDB and retrieves matching rules.
    '''

    def __init__(
        self,
        policies_dir="data/policies",
        persist_dir="data/chroma_db",
        model_name="BAAI/bge-small-en-v1.5",
    ):
        '''
        Load the embedding model and connect to local ChromaDB.
        '''
        self.policies_dir = Path(policies_dir)
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        # load the local BGE embedding model from cache first to avoid HuggingFace rate limits
        try:
            self.embedder = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            self.embedder = SentenceTransformer(model_name)

        # open persistent ChromaDB client and collection
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(name="fraud_policies")

    def index_policies(self):
        '''
        Read all Markdown policy files and upsert them into ChromaDB.
        '''
        policy_files = sorted(self.policies_dir.glob("*.md"))

        if not policy_files:
            raise FileNotFoundError(f"No policy markdown files found in {self.policies_dir}")

        ids = []
        documents = []
        metadatas = []

        # read each policy file and collect its ID and text
        for file_path in policy_files:
            policy_id = file_path.stem
            content = file_path.read_text(encoding="utf-8").strip()
            ids.append(policy_id)
            documents.append(content)
            metadatas.append({"policy_id": policy_id, "source": file_path.name})

        # create vector embeddings for all policies
        embeddings = self.embedder.encode(documents, normalize_embeddings=True).tolist()

        # save into ChromaDB (upsert updates existing records safely)
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        print(f"Indexed {len(ids)} policies into {self.persist_dir}")
        return ids

    def search_policies(self, query, top_k=3):
        '''
        Search ChromaDB and return the top k most relevant policies.
        '''
        # auto-index if the collection is empty
        if self.collection.count() == 0:
            self.index_policies()

        # embed the search query
        query_embedding = self.embedder.encode([query], normalize_embeddings=True).tolist()

        # query ChromaDB for the closest matching policy chunks
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, self.collection.count()),
        )

        # format the output cleanly for our Policy Agent
        matches = []
        for idx, doc_id in enumerate(results["ids"][0]):
            matches.append(
                {
                    "policy_id": doc_id,
                    "distance": round(float(results["distances"][0][idx]), 4),
                    "content": results["documents"][0][idx],
                }
            )

        return matches

    def get_all_policy_ids(self):
        '''
        Return all valid policy IDs stored in the policies folder.
        '''
        return sorted([p.stem for p in self.policies_dir.glob("*.md")])


if __name__ == "__main__":
    # grab one unseen fraud transaction from DuckDB to test all tools
    con = duckdb.connect("data/transactions.duckdb", read_only=True)
    sample = con.execute(
        "SELECT trans_num FROM transactions WHERE is_fraud = 1 ORDER BY unix_time DESC LIMIT 1"
    ).fetchone()
    con.close()

    trans_id = sample[0]
    print(f"Testing Day 2 tools on transaction: {trans_id}\n")

    # test all 4 SQL tools
    sql_tools = FraudSQLTools()
    print("1. Spending Stats:", sql_tools.get_user_spending_stats(trans_id))
    print("2. Recent Txns:   ", sql_tools.get_recent_transactions(trans_id))
    print("3. Geo Velocity:  ", sql_tools.get_geo_velocity(trans_id))
    print("4. Merchant Risk: ", sql_tools.get_merchant_risk(trans_id))

    # index policies and test Policy RAG
    print("\n5. Testing Policy RAG...")
    rag_tool = PolicyRAGTool()
    rag_tool.index_policies()
    matches = rag_tool.search_policies("high amount purchase at 3 AM in online shopping", top_k=3)
    for m in matches:
        print(f"   Matched {m['policy_id']} (distance={m['distance']})")
        