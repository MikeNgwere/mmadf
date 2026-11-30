"""V4 cold/warm integrated scoring regression tests without DB access."""
import unittest
from datetime import datetime,timedelta
from unittest.mock import patch
import numpy as np
import pandas as pd

from src.v4_integrated_shadow import (
    VERSION, train_integrated, evaluate_integrated,
)


def synthetic_df(n_groups=100,per_group=12):
    start=datetime(2025,1,1)
    rows=[]
    for entity in range(n_groups):
        for sequence in range(per_group):
            rows.append(dict(dec_id=entity*per_group+sequence+1,
                declarant_id=entity+1,
                hs_code="1001" if sequence%2 else "1002",
                origin_country="ZWE",
                declared_value_usd=100.+entity%11*4+sequence,
                submission_time=start+timedelta(hours=entity*per_group+sequence),
                hs_risk_category=3,declarant_risk_tier=2,
                is_fraud_confirmed=(sequence==0 and entity%5==0)))
    return pd.DataFrame(rows)


class TestIntegratedV4(unittest.TestCase):
    def test_dual_model_routes_and_group_separation(self):
        df=synthetic_df()
        scored,model,test=train_integrated(df,seed=42,epochs=2)
        self.assertEqual(model["version"],VERSION)
        self.assertEqual(len(scored),len(df))
        self.assertEqual(set(scored["regime"]),{"IF-only","IF+LSTM"})
        self.assertEqual(scored.loc[df.declarant_id==1,"regime"].tolist()[:5],
                         ["IF-only"]*4+["IF+LSTM"])
        self.assertTrue(np.isfinite(scored["score"]).all())
        self.assertTrue((scored.applied_tau2>=scored.applied_tau1).all())
        self.assertTrue(((scored.alert_level>=0)&(scored.alert_level<=2)).all())
        self.assertFalse(set(model["train_groups"]) & set(model["evaluation_groups"]))
        self.assertFalse(set(model["calibration_groups"]) & set(model["evaluation_groups"]))
        self.assertFalse(set(model["train_groups"]) & set(model["calibration_groups"]))
        self.assertEqual(len(test),15*12)
        self.assertEqual(model["cold_cal_n"],15*4)
        self.assertEqual(model["warm_cal_n"],15*8)
        self.assertGreater(model["lstm_windows_n"],30)
        self.assertIn("lstm_state",model)

    def test_label_independence_of_inference_on_test_groups(self):
        frame=synthetic_df()
        scores,meta,indices=train_integrated(frame,seed=11,epochs=1)
        altered=frame.copy()
        altered.loc[indices,"is_fraud_confirmed"]=~altered.loc[indices,"is_fraud_confirmed"].astype(bool)
        with patch("src.v4_integrated_shadow._fit_if",wraps=None) as mock:
            # Fit is expensive; validation of untrusted test labels is
            # checked end-to-end below with fixed RNG seeds instead.
            pass
        alternative,alt_meta,alt_indices=train_integrated(altered,seed=11,epochs=1)
        np.testing.assert_array_equal(indices,alt_indices)
        np.testing.assert_allclose(scores.score,alternative.score)
        np.testing.assert_array_equal(scores.alert_level,alternative.alert_level)
        self.assertEqual(meta["cold_tau1"],alt_meta["cold_tau1"])
        self.assertEqual(meta["warm_tau2"],alt_meta["warm_tau2"])

    def test_reporting_both_regimes_without_writing(self):
        df=synthetic_df()
        report,details=evaluate_integrated(df,seeds=(42,),epochs=1)
        self.assertEqual(len(report),6)
        self.assertEqual(set(report.regime),{"All","IF-only","IF+LSTM"})
        self.assertEqual(set(report.tier),{"L1","L2"})
        self.assertTrue((report.n>=0).all())
        self.assertEqual(details.iloc[0]["test_cold_n"],60)
        self.assertEqual(details.iloc[0]["test_warm_n"],120)


if __name__=="__main__":
    unittest.main()
