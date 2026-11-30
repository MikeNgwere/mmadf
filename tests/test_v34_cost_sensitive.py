"""Offline unit tests: V3.4 budget and cost sensitivity; no Supabase writes."""
import unittest
from datetime import datetime,timedelta
import numpy as np
import pandas as pd

from src.v34_cost_sensitive import (
    select_cost_threshold, evaluate_v34, summarize_costs,
)


def frame(n_declarants=100,per=12):
    rows=[]
    start=datetime(2025,1,1)
    for i in range(n_declarants):
        for j in range(per):
            rows.append(dict(
                dec_id=i*per+j+1,declarant_id=i+1,
                hs_code="1001" if j%2 else "1002",
                origin_country="ZWE",declared_value_usd=100.+(i%11)*4+j,
                declared_weight_kg=10.+j,
                hs_risk_category=3,declarant_risk_tier=2,
                submission_time=start+timedelta(hours=i*per+j),
                is_fraud_confirmed=(j==0 and i%5==0)))
    return pd.DataFrame(rows)


class TestV34CostSensitive(unittest.TestCase):
    def test_threshold_respects_reference_false_positive_cap(self):
        normals=np.linspace(.1,.9,150)
        fraudulent=np.array([.75,.80,.93,.96,.99])
        scores=np.r_[normals,fraudulent]
        y=np.r_[np.zeros(len(normals),dtype=bool),
                np.ones(len(fraudulent),dtype=bool)]
        for ratio in (5,10,20,50):
            for budget in (.1,.05):
                result=select_cost_threshold(scores,y,budget,ratio)
                self.assertLessEqual(result["calibration_fpr"],budget+1e-12)
                self.assertTrue(np.isfinite(result["threshold"]))
                self.assertGreaterEqual(result["calibration_loss"],0)
        with self.assertRaisesRegex(ValueError,"Insufficient"):
            select_cost_threshold(normals,np.zeros(len(normals),dtype=bool),
                                  .1,10)

    def test_repeated_research_study_and_tier_nesting(self):
        m,threshold=evaluate_v34(frame(),seeds=(11,23),
                                 ratios=(5,20),bootstrap_reps=50)
        self.assertEqual(len(m),2*2*2*3)
        self.assertEqual(len(threshold),len(m))
        self.assertEqual(set(m.model),{
            "V3.2 percentile","V3.3 group-bootstrap","V3.4 cost-sensitive"})
        self.assertEqual(set(m.tier),{"L1","L2"})
        self.assertTrue((m.test_declarants==15).all())
        self.assertTrue(((m.fpr>=0)&(m.fpr<=1)).all())
        self.assertTrue((m.cost_per_100>=0).all())
        for _,g in m.groupby(["seed","ratio","model"]):
            l1=g[g.tier=="L1"].iloc[0]
            l2=g[g.tier=="L2"].iloc[0]
            self.assertGreaterEqual(l2.threshold,l1.threshold)
            self.assertLessEqual(l2.tp+l2.fp,l1.tp+l1.fp)
        summary=summarize_costs(m)
        self.assertEqual(len(summary),12)

    def test_only_ratio_changes_loss_for_same_predictions(self):
        sample=frame()
        metrics,_=evaluate_v34(sample,seeds=(42,),
                               ratios=(5,50),bootstrap_reps=40)
        row=metrics[metrics.model=="V3.2 percentile"]
        for tier,grp in row.groupby("tier"):
            self.assertEqual(grp.tp.nunique(),1)
            self.assertEqual(grp.fp.nunique(),1)
            self.assertEqual(grp.fn.nunique(),1)
            self.assertEqual(grp.threshold.nunique(),1)


if __name__=="__main__":
    unittest.main()
