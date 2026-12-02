"""V4.2 policy/calibration tests: group separation, nesting and label invariance."""
import unittest
from unittest.mock import patch
import numpy as np
from src.v42_policy_calibration import (
    policy_alerts,evaluate_v42,run_v42_study,
    CALIBRATION_METHODS,WARM_POLICIES,
)
from test_v4_integrated import synthetic_df


class TestV42(unittest.TestCase):
    def test_nesting_even_with_mixed_model_thresholds(self):
        lstm=np.array([0.,1.,2.,3.])
        hybrid=np.array([3.,2.,1.,0.])
        taus={("LSTM-only","L1"):1.,
              ("LSTM-only","L2"):2.,
              ("IF+LSTM","L1"):2.,
              ("IF+LSTM","L2"):2.5}
        a,b=policy_alerts(lstm,hybrid,taus,"Hybrid-L1 / LSTM-L2")
        self.assertFalse(np.any(b & ~a))
        np.testing.assert_array_equal(a,[True,False,False,False])
        np.testing.assert_array_equal(b,[False,False,False,False])
        with self.assertRaises(ValueError):
            policy_alerts(lstm,hybrid,taus,"unknown")

    def test_all_policies_matched_cohorts_and_reference_budgets(self):
        metrics,cal=evaluate_v42(synthetic_df(),epochs=1,bootstraps=35)
        self.assertEqual(len(metrics),2*3*2*3)
        self.assertEqual(len(cal),2*2*2)
        self.assertEqual(set(metrics.warm_policy),set(WARM_POLICIES))
        self.assertEqual(set(metrics.calibration_method),set(CALIBRATION_METHODS))
        self.assertEqual(set(metrics.regime),{"Warm","Cold","All"})
        self.assertTrue((cal.calibration_fpr<=.10+1e-12).all())
        self.assertTrue((metrics.test_declarants==15).all())
        for _,group in metrics.groupby(["calibration_method","warm_policy","regime"]):
            l1=group[group.tier=="L1"].iloc[0]
            l2=group[group.tier=="L2"].iloc[0]
            self.assertLessEqual(l2.tp+l2.fp,l1.tp+l1.fp)
            self.assertEqual(l1.n,l2.n)
        for _,g in metrics.groupby(["calibration_method","warm_policy","tier"]):
            all_row=g[g.regime=="All"].iloc[0]
            other=g[g.regime!="All"]
            for k in ("tp","fp","tn","fn","n"):
                self.assertEqual(all_row[k],int(other[k].sum()))

    def test_test_labels_do_not_select_thresholds(self):
        frame=synthetic_df()
        a,ca=evaluate_v42(frame,epochs=1,bootstraps=30)
        from src.v32_coldstart import split_groups
        _,_,test_groups=split_groups(frame,42)
        updated=frame.copy()
        mask=updated.declarant_id.isin(test_groups)
        updated.loc[mask,"is_fraud_confirmed"]=~updated.loc[mask,"is_fraud_confirmed"].astype(bool)
        b,cb=evaluate_v42(updated,epochs=1,bootstraps=30)
        np.testing.assert_allclose(ca.threshold,cb.threshold)
        np.testing.assert_allclose(ca.calibration_fpr,cb.calibration_fpr)


if __name__=="__main__":
    unittest.main()
