"""Offline smoke tests: no Supabase credentials or production writes required."""
import unittest
from unittest.mock import MagicMock, patch
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from src.config import FEATURES
from src.live_scoring import (
    MODEL_VERSION,SEQ_LEN,_lstm_class,causal_features,score_dataframe,fit_artifacts
)


def synthetic():
    rows=[]
    start=datetime(2026,1,1,10,0)
    for k in range(24):
        rows.append(dict(dec_id=k+1,declarant_id=1 if k%2==0 else 2,
            hs_code="1001",origin_country="ZWE",declared_value_usd=100+k,
            submission_time=start+timedelta(hours=k),
            hs_risk_category=3,declarant_risk_tier=2,is_fraud_confirmed=False))
    return pd.DataFrame(rows)


class TestLiveScoring(unittest.TestCase):
    def test_causal_feature_history(self):
        df=synthetic()
        f,w=causal_features(df)
        self.assertEqual(f.shape,(24,len(FEATURES)))
        self.assertEqual(w.shape,(24,SEQ_LEN))
        self.assertEqual(f[0,4],1)
        self.assertEqual(f[2,4],2)
        self.assertEqual(f[2,5],2)
        self.assertAlmostEqual(f[2,6],2/24,places=6)
        self.assertTrue((w[0] == -1).all())
        self.assertTrue((w[8] == [0,2,4,6,8]).all())
        self.assertTrue(np.isfinite(f).all())

    def test_training_calibration_and_heldout_without_database_writes(self):
        n=600
        start=datetime(2025,1,1)
        frame=pd.DataFrame([
            dict(dec_id=i+1,declarant_id=(i%12)+1,
                 hs_code="1001" if i%2 else "1002",origin_country="ZWE",
                 declared_value_usd=100.+i%50,
                 submission_time=start+timedelta(hours=i),
                 hs_risk_category=3,declarant_risk_tier=2,
                 is_fraud_confirmed=(i%11==0))
            for i in range(n)
        ])
        features,windows=causal_features(frame)
        fake_connection=MagicMock()
        with patch("src.live_scoring._connection",return_value=fake_connection):
            artifact=fit_artifacts(frame,features,windows)
        self.assertTrue(artifact["tau2"]>=artifact["tau1"])
        self.assertIn("lstm_state",artifact)
        self.assertIn("if_tau2",artifact)

    def test_lstm_is_genuine_and_alerts_are_nested(self):
        torch=__import__("torch")
        df=synthetic()
        f,_=causal_features(df)
        scaler=StandardScaler().fit(f)
        detector=IsolationForest(n_estimators=16,random_state=42).fit(scaler.transform(f))
        net=_lstm_class()()
        self.assertIsInstance(net.enc,torch.nn.LSTM)
        self.assertEqual(net(torch.zeros(2,SEQ_LEN,len(FEATURES))).shape,
                         (2,SEQ_LEN,len(FEATURES)))
        artifact=dict(version=MODEL_VERSION,scaler=scaler,if_model=detector,
            lstm_state=net.state_dict(),if_quantiles=(.4,.5),
            temporal_quantiles=(.1,.3),if_weight=.5,tau1=0.,tau2=1.,
            sequence_length=SEQ_LEN)
        scores,features=score_dataframe(df,artifact)
        self.assertEqual(len(scores),len(df))
        self.assertTrue(np.isfinite(scores.ensemble_score).all())
        self.assertTrue(set(scores.alert_level.unique()).issubset({0,1,2}))
        self.assertTrue((scores.loc[scores.alert_level==2,
                                    "ensemble_score"]>artifact["tau2"]).all())
        self.assertTrue(scores.iloc[0].lstm_score != scores.iloc[0].lstm_score)


if __name__=="__main__":
    unittest.main()
