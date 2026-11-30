"""Isolation Forest compatibility interface using verified V2 mathematics.

No MinMax clipping or fixed 0.65 threshold. Persisted IF model, scaler and
normal-training calibration quantiles are owned by src.live_scoring.
"""
import numpy as np
import pandas as pd
from src.config import FEATURES
from src.live_scoring import load_or_fit, run_detection_cycle, _norm_apply


def train(force=False):
    if force:
        raise ValueError("V2 model is frozen and versioned; use a new model version for retraining")
    return load()


def load():
    a=load_or_fit()
    return a["if_model"],a["scaler"]


def score_batch(df,model=None,scaler=None):
    a=load_or_fit()
    model=model if model is not None else a["if_model"]
    scaler=scaler if scaler is not None else a["scaler"]
    x=scaler.transform(df[FEATURES].to_numpy(dtype=float))
    z=_norm_apply(-model.score_samples(x),a["if_quantiles"])
    result=df.copy()
    result["if_score"]=z
    return result


def score_and_save(batch_size=500):
    r=run_detection_cycle(batch_size=batch_size)
    return pd.DataFrame(r["details"])


def evaluate():
    from src.ensemble import evaluate_full
    return evaluate_full()


if __name__=="__main__":
    print(run_detection_cycle(batch_size=500))
