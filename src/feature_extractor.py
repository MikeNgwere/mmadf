"""MMADF feature extraction: chronological, causal, shared with live scoring.

Filters (normal-only, unscored-only, LIMIT) are applied AFTER building
historical frequency and lag features, preventing SQL-window truncation.
"""
import numpy as np
import pandas as pd
from src.config import DB_CONFIG, FEATURES
from src.live_scoring import load_declarations, causal_features


def extract_features(limit=None, unscored_only=False):
    df = load_declarations()
    f, _ = causal_features(df)
    for j, name in enumerate(FEATURES):
        df[name] = f[:,j]
    if unscored_only:
        import psycopg2
        with psycopg2.connect(**DB_CONFIG) as conn:
            versions = pd.read_sql_query("SELECT dec_id,model_version FROM anomaly_scores",conn)
        # V1 legacy scores need recalculating under the genuine v2 model.
        from src.live_scoring import MODEL_VERSION
        completed = set(versions.loc[versions.model_version==MODEL_VERSION,"dec_id"])
        df = df[~df.dec_id.isin(completed)]
    if limit is not None:
        df = df.head(int(limit))
    return df.reset_index(drop=True)


def get_training_features(max_records=10000):
    df = extract_features()
    df = df[df.is_fraud_confirmed.eq(False)].head(max_records)
    return df[FEATURES+["declarant_id","submission_time","is_fraud_confirmed"]].reset_index(drop=True)


def get_declarant_sequences(min_history=5):
    df = get_training_features()
    return {int(did):g.sort_values("submission_time")[FEATURES].to_numpy(dtype=np.float32)
            for did,g in df.groupby("declarant_id") if len(g)>=min_history}


if __name__=="__main__":
    print(extract_features(limit=5)[["dec_id"]+FEATURES].to_string(index=False))
