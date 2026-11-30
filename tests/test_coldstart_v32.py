"""V3.2 offline group-disjoint cold IF regression tests."""
import unittest
from datetime import datetime,timedelta
import numpy as np
import pandas as pd
from src.v32_coldstart import isolated_history_features,evaluate,paired_interval

def frame(n_entities=100,n_per=12):
    start=datetime(2025,1,1)
    rows=[]
    for i in range(n_entities):
        for j in range(n_per):
            rows.append(dict(dec_id=i*n_per+j+1,declarant_id=i+1,
                hs_code="1001" if j%2 else "1002",origin_country="ZWE",
                declared_value_usd=100.+(i%9)*3+j,declared_weight_kg=10.,
                hs_risk_category=3,declarant_risk_tier=2,
                submission_time=start+timedelta(hours=i*n_per+j),
                is_fraud_confirmed=(j==0 and i%6==0)))
    return pd.DataFrame(rows)


class TestV32(unittest.TestCase):
    def test_nontraining_entity_values_cannot_influence_future_baselines(self):
        df=frame(4)
        before=isolated_history_features(df,{1,2})
        altered=df.copy()
        altered.loc[altered.declarant_id==3,"declared_value_usd"]=100000.
        after=isolated_history_features(altered,{1,2})
        kept=altered.declarant_id==4
        np.testing.assert_allclose(before[kept,0],after[kept,0])
        self.assertTrue(np.isfinite(after).all())

    def test_repeated_evaluation_and_paired_intervals(self):
        records,paired=evaluate(frame(),seeds=(11,23))
        self.assertEqual(len(records),12)
        self.assertEqual(len(paired),8)
        self.assertEqual(set(records.model),{
            "V3.1 warm-fit 7F","V3.1 cold-fit 7F",
            "V3.2 isolated cold-fit 7F"})
        self.assertTrue((records.test_declarants==15).all())
        self.assertTrue(((records.fpr>=0)&(records.fpr<=1)).all())
        self.assertTrue((paired.f1_low<=paired.f1_high).all())

    def test_group_bootstrap_is_paired(self):
        y=np.array([0,1,1,0,0,1],dtype=bool)
        pred=np.array([0,1,0,0,1,1],dtype=bool)
        iv=paired_interval(y,np.array([1,1,2,2,3,3]),pred,pred,42,100)
        self.assertEqual(iv["f1_low"],0.)
        self.assertEqual(iv["f1_high"],0.)


if __name__=="__main__":
    unittest.main()
