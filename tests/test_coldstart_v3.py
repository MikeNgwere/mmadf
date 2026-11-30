"""Deterministic V3 cold-start and LSTM validation; no production DB access."""
import unittest
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.conditional_calibration import calibrate_regimes, classify_regimes, confusion
from src.v3_shadow_compare import group_disjoint_cold_validation
from src.live_scoring_v3 import (
    MODEL_VERSION, SEQ_LEN, causal_features, fit_artifacts, score_dataframe,
)


class TestColdStartThresholds(unittest.TestCase):
    def test_separate_thresholds_and_regime_routing(self):
        cold=np.linspace(-.5,1.5,100)
        warm=np.linspace(-2.,2.,100)
        ifs=np.r_[cold,warm]
        temporal=np.r_[np.full(100,np.nan),warm*.6]
        reference=np.ones(200,dtype=bool)
        policy=calibrate_regimes(ifs,temporal,reference,.5)
        self.assertEqual(policy["n_cold_calibration"],100)
        self.assertEqual(policy["n_warm_calibration"],100)
        self.assertLess(policy["if_tau1"],policy["if_tau2"])
        self.assertLess(policy["hybrid_tau1"],policy["hybrid_tau2"])
        vals=classify_regimes(ifs,temporal,policy)
        self.assertTrue(np.all(vals["regime"][:100]=="IF-only"))
        self.assertTrue(np.all(vals["regime"][100:]=="IF+LSTM"))
        self.assertTrue(np.all(vals["tau2"]>=vals["tau1"]))
        self.assertTrue(np.all(vals["alert_level"]>=0))
        self.assertTrue(np.all(vals["alert_level"]<=2))
        cold_fpr=np.mean(vals["alert_level"][:100]>=2)
        warm_fpr=np.mean(vals["alert_level"][100:]>=2)
        self.assertLessEqual(cold_fpr,.05)
        self.assertLessEqual(warm_fpr,.05)

    def test_reject_inadequate_cold_calibration(self):
        iff=np.linspace(0,1,50)
        temp=np.r_[np.full(10,np.nan),np.linspace(0,1,40)]
        with self.assertRaisesRegex(ValueError,"Insufficient"):
            calibrate_regimes(iff,temp,np.ones(50,dtype=bool),.5)

    def test_confusion_and_nan_rejection(self):
        c=confusion([True,True,False,False],[True,False,True,False])
        self.assertEqual((c["tp"],c["fp"],c["tn"],c["fn"]),(1,1,1,1))
        self.assertAlmostEqual(c["f1"],.5)
        with self.assertRaisesRegex(ValueError,"non-finite"):
            calibrate_regimes(np.array([np.nan]*60),np.ones(60),
                              np.ones(60,dtype=bool),.5)


class TestV3Training(unittest.TestCase):
    def test_group_disjoint_cold_start_test(self):
        rows=[]
        start=datetime(2026,1,1)
        for entity in range(100):
            for j in range(12):
                rows.append(dict(
                    dec_id=entity*12+j+1,declarant_id=entity+1,
                    hs_code="1001" if j%2 else "1002",origin_country="ZWE",
                    declared_value_usd=100.+j+entity%5,
                    submission_time=start+timedelta(hours=entity*12+j),
                    hs_risk_category=3,declarant_risk_tier=2,
                    is_fraud_confirmed=(j==0 and entity%5==0)
                ))
        frame=pd.DataFrame(rows)
        report=group_disjoint_cold_validation(frame)
        self.assertEqual(report["train_declarants"],70)
        self.assertEqual(report["cal_declarants"],15)
        self.assertEqual(report["test_declarants"],15)
        self.assertLessEqual(report["test_transactions"],60)
        self.assertEqual(report["level1"]["n"],report["level2"]["n"])
        self.assertGreaterEqual(report["level1"]["fpr"],0.)
        self.assertLessEqual(report["level1"]["fpr"],1.)

    def test_frozen_artifact_and_full_lstm_inference(self):
        n=600
        start=datetime(2025,1,1)
        df=pd.DataFrame([
            dict(dec_id=i+1,declarant_id=i%12+1,
                 hs_code="1001" if i%2 else "1002",
                 origin_country="ZWE",
                 declared_value_usd=100.+i%51,
                 submission_time=start+timedelta(hours=i),
                 hs_risk_category=3,declarant_risk_tier=2,
                 is_fraud_confirmed=(i%11==0))
            for i in range(n)
        ])
        features,windows=causal_features(df)
        fake_conn=MagicMock()
        with patch("src.live_scoring_v3._connection",return_value=fake_conn):
            artifact=fit_artifacts(df,features,windows)
        self.assertEqual(artifact["version"],MODEL_VERSION)
        self.assertGreaterEqual(artifact["cold_reference_count"],30)
        self.assertIn("calibration_policy",artifact)
        self.assertIn("lstm_state",artifact)
        scored,_=score_dataframe(df,artifact)
        self.assertEqual(len(scored),n)
        self.assertTrue(np.isfinite(scored["ensemble_score"]).all())
        self.assertEqual(scored["scoring_regime"].iloc[0],"IF-only")
        self.assertTrue((scored["scoring_regime"]=="IF+LSTM").any())
        self.assertTrue((scored["applied_tau2"]>=scored["applied_tau1"]).all())
        self.assertTrue(fake_conn.__enter__.return_value.cursor.return_value.__enter__.return_value.execute.called)


if __name__=="__main__":
    unittest.main()
