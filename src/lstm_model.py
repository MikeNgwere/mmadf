"""Genuine PyTorch LSTM temporal reconstruction model compatibility API.

Implementation and frozen model artifacts are owned by src.live_scoring.
Legacy statistical mean-profile is deliberately removed: it was not an LSTM.
"""
import numpy as np
from src.live_scoring import (
    _lstm_class,load_or_fit,load_declarations,score_dataframe,run_detection_cycle
)


def train(force=False):
    if force:
        raise ValueError("V2 fitted model is immutable; retrain under a new version")
    return load()


def load():
    artifact=load_or_fit()
    model=_lstm_class()()
    model.load_state_dict(artifact["lstm_state"])
    model.eval()
    return model,artifact


def score_declarant(declarant_id,model=None,threshold=None):
    """Score latest declaration, not a shared score for every declaration.

    Temporal score is None if fewer than five records exist for the declarant.
    """
    df=load_declarations()
    subset=df[df["declarant_id"]==int(declarant_id)]
    if subset.empty:
        return None,None
    artifact=load_or_fit()
    scores,_=score_dataframe(df,artifact)
    score=float(scores.loc[subset.index[-1],"lstm_score"])
    return (score if np.isfinite(score) else None), None


def score_all_and_update():
    return run_detection_cycle(batch_size=10000)


def evaluate():
    from src.ensemble import evaluate_full
    return evaluate_full()


if __name__=="__main__":
    print(run_detection_cycle(batch_size=500))
