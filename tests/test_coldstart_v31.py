"""V3.1 cold-start validation offline regression tests."""
import unittest
from datetime import datetime,timedelta
import numpy as np
import pandas as pd

from src.v31_coldstart import (
    cold_safe_features, run_repeated_cold_validation,
    summarize_repeated, _group_bootstrap,
)


def make_dataset(n_entities=100,per_entity=12):
    records=[]
    start=datetime(2025,1,1)
    for i in range(n_entities):
        for j in range(per_entity):
            records.append(dict(
                dec_id=i*per_entity+j+1,declarant_id=i+1,
                declared_value_usd=100.+j+i%8,
                declared_weight_kg=5.+j*.5,
                hs_code="1001" if j%2 else "1002",
                origin_country="ZWE",
                submission_time=start+timedelta(hours=i*per_entity+j),
                hs_risk_category=3,declarant_risk_tier=2,
                is_fraud_confirmed=(j==0 and i%6==0)))
    return pd.DataFrame(records)


class TestColdStartV31(unittest.TestCase):
    def test_safe_features_current_row_only(self):
        df=make_dataset(n_entities=2)
        original=cold_safe_features(df)
        changed=df.copy()
        changed.loc[10:,"declared_value_usd"]=9000.
        after=cold_safe_features(changed)
        np.testing.assert_allclose(original[:10],after[:10])
        self.assertEqual(original.shape[1],10)
        self.assertTrue(np.isfinite(original).all())

    def test_repeated_group_disjoint_study(self):
        df=make_dataset()
        results=run_repeated_cold_validation(df,seeds=(11,23))
        self.assertEqual(len(results),12)
        self.assertEqual(set(results.model.unique()),
                         {"old7_warm","old7_cold","safe10_cold"})
        self.assertEqual(set(results.tier.unique()),{"L1","L2"})
        self.assertTrue((results.train_declarants==70).all())
        self.assertTrue((results.test_declarants==15).all())
        self.assertTrue(((results.fpr>=0)&(results.fpr<=1)).all())
        self.assertTrue((results.f1_low<=results.f1_high).all())
        overview=summarize_repeated(results)
        self.assertEqual(len(overview),6)
        self.assertTrue((overview.n_splits==2).all())

    def test_cluster_bootstrap_bounds(self):
        result=_group_bootstrap(
            np.array([0,1,0,1,0,1]),
            np.array([0,1,1,0,0,1]),
            np.array([1,1,2,2,3,3]),
            seed=42,repetitions=100,
        )
        self.assertTrue(result["fpr_low"]<=result["fpr_high"])
        self.assertTrue(result["f1_low"]<=result["f1_high"])


if __name__=="__main__":
    unittest.main()
