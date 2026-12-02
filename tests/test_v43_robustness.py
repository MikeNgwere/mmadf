"""V4.3 offline robustness regression suite."""
import unittest
import numpy as np
from test_v4_integrated import synthetic_df
from src.v43_robustness import (
    evaluate_v43_seed,summarize_v43,SEEDS,METHODS,
)

class TestV43Robustness(unittest.TestCase):
    def test_one_seed_both_regimes_and_calibration_methods(self):
        data=synthetic_df()
        metrics,tails,paired=evaluate_v43_seed(data,seed=42,epochs=1,
                                              bootstraps=30)
        self.assertEqual(len(metrics),8)
        self.assertEqual(len(paired),4)
        self.assertEqual(set(metrics.regime),{"Cold IF","Warm LSTM"})
        self.assertEqual(set(metrics.calibration_method),set(METHODS))
        self.assertTrue((metrics.calibration_fpr<=.10+1e-12).all())
        self.assertTrue((metrics.test_declarants==15).all())
        self.assertEqual(set(tails.cohort),
            {"normal_calibration","test_normal","test_fraud","test_all"})
        for _,g in metrics.groupby(["regime","calibration_method"]):
            l1=g[g.tier=="L1"].iloc[0]
            l2=g[g.tier=="L2"].iloc[0]
            self.assertGreaterEqual(l2.threshold,l1.threshold)
            self.assertLessEqual(l2.tp+l2.fp,l1.tp+l1.fp)
        self.assertTrue(np.isfinite(tails.p95).all())
        summary=summarize_v43(metrics)
        self.assertEqual(len(summary),8)
        self.assertTrue((summary.splits==1).all())

    def test_reference_thresholds_ignore_heldout_labels(self):
        data=synthetic_df()
        a,_,_=evaluate_v43_seed(data,seed=11,epochs=1,bootstraps=25)
        from src.v32_coldstart import split_groups
        _,_,groups=split_groups(data,11)
        modified=data.copy()
        idx=modified.declarant_id.isin(groups)
        modified.loc[idx,"is_fraud_confirmed"]=~modified.loc[idx,"is_fraud_confirmed"].astype(bool)
        b,_,_=evaluate_v43_seed(modified,seed=11,epochs=1,bootstraps=25)
        np.testing.assert_allclose(a.threshold,b.threshold)
        np.testing.assert_allclose(a.calibration_fpr,b.calibration_fpr)

    def test_seed_and_resample_guards(self):
        with self.assertRaisesRegex(ValueError,"predeclared"):
            evaluate_v43_seed(synthetic_df(),seed=900,epochs=1)
        with self.assertRaisesRegex(ValueError,"bootstrap"):
            evaluate_v43_seed(synthetic_df(),seed=42,epochs=1,bootstraps=5)


if __name__=="__main__":
    unittest.main()
