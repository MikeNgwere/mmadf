"""MMADF V3.3 offline conservative group-calibration regression tests."""
import unittest
from datetime import datetime,timedelta
import numpy as np
import pandas as pd

from src.v33_robust_calibration import (
    group_robust_threshold,evaluate_v33,summarize,
)
from src.v32_coldstart import split_groups


def build_frame(n_entities=100,per_entity=12):
    start=datetime(2025,1,1)
    rows=[]
    for entity in range(n_entities):
        for j in range(per_entity):
            rows.append(dict(dec_id=entity*per_entity+j+1,
                declarant_id=entity+1,
                hs_code="1001" if j%2 else "1002",origin_country="ZWE",
                declared_value_usd=100.+entity%11*3+j,
                declared_weight_kg=10.+j,
                hs_risk_category=3,declarant_risk_tier=2,
                submission_time=start+timedelta(hours=entity*per_entity+j),
                is_fraud_confirmed=(j==0 and entity%6==0)))
    return pd.DataFrame(rows)


class TestGroupCalibration(unittest.TestCase):
    def test_conservative_threshold_budgets_on_reference(self):
        scores=np.linspace(-2,2,300)
        declarants=np.repeat(np.arange(75),4)
        for budget in (.10,.05):
            output=group_robust_threshold(scores,declarants,budget,42,150)
            self.assertLessEqual(output["bootstrap_upper_fpr"],budget+1e-12)
            self.assertLessEqual(output["calibration_fpr"],budget+1e-12)
            self.assertGreaterEqual(output["calibration_groups"],15)

    def test_does_not_assume_row_independence(self):
        scores=np.r_[np.full(80,.2),np.full(20,2.)]
        groups=np.repeat(np.arange(25),4)
        a=group_robust_threshold(scores,groups,.10,11,100)
        self.assertGreaterEqual(a["threshold"],.2)
        self.assertTrue(np.isfinite(a["threshold"]))
        with self.assertRaisesRegex(ValueError,"[Nn]on-finite"):
            group_robust_threshold(np.full(100,np.nan),groups,.10,1,20)

    def test_independent_decl_split_and_end_to_end(self):
        df=build_frame()
        a,b,c=split_groups(df,23)
        self.assertFalse(set(a)&set(b))
        self.assertFalse(set(a)&set(c))
        self.assertFalse(set(b)&set(c))
        metrics,paired=evaluate_v33(df,seeds=(11,23),bootstraps=70)
        self.assertEqual(len(metrics),8)
        self.assertEqual(len(paired),4)
        self.assertEqual(set(metrics.model),{
            "V3.2 row-percentile","V3.3 group-bootstrap"})
        self.assertTrue((metrics.calibration_fpr<=.10).all())
        self.assertTrue((metrics.test_declarants==15).all())
        self.assertTrue(((metrics.fpr>=0)&(metrics.fpr<=1)).all())
        self.assertTrue((paired.f1_low<=paired.f1_high).all())
        summary=summarize(metrics)
        self.assertEqual(len(summary),4)


if __name__=="__main__":
    unittest.main()
