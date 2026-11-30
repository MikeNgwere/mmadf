"""V4.1 offline ablation and feature-time regression checks."""
import unittest
import numpy as np
from src.v41_warm_audit import (
    audit_risk_availability,evaluate_warm_ablation,ARMS,MODES,
)
from test_v4_integrated import synthetic_df


class TestV41Audit(unittest.TestCase):
    def test_risk_snapshot_limitation_is_explicit(self):
        frame=synthetic_df(n_groups=5)
        report=audit_risk_availability(frame)
        self.assertEqual(len(report),2)
        self.assertEqual(set(report.field),
            {"declarant_risk_tier","hs_risk_category"})
        self.assertFalse(report.submission_time_snapshot_available.any())

    def test_warm_ablation_same_transactions_and_tier_nesting(self):
        frame=synthetic_df()
        metrics,calibration,risk=evaluate_warm_ablation(
            frame,seed=42,epochs=1)
        self.assertEqual(len(metrics),2*3*2)
        self.assertEqual(len(calibration),12)
        self.assertEqual(set(metrics.feature_mode),set(MODES))
        self.assertEqual(set(metrics.arm),set(ARMS))
        self.assertTrue((metrics.n_test_warm==15*8).all())
        self.assertTrue((metrics.calibration_fpr<=.10).all())
        for _,g in metrics.groupby(["feature_mode","arm"]):
            l1=g[g.tier=="L1"].iloc[0]
            l2=g[g.tier=="L2"].iloc[0]
            self.assertGreaterEqual(l2.threshold,l1.threshold)
            self.assertLessEqual(l2.tp+l2.fp,l1.tp+l1.fp)
        self.assertTrue(np.isfinite(metrics.f1).all())
        self.assertEqual(len(risk),2)

    def test_single_mode_reduces_shadow_workload(self):
        df=synthetic_df()
        rows,details,risk=evaluate_warm_ablation(
            df,seed=42,epochs=1,modes=("as_stored",))
        self.assertEqual(len(rows),6)
        self.assertEqual(len(details),6)
        self.assertEqual(set(rows.feature_mode),{"as_stored"})
        self.assertTrue(np.isfinite(rows["f1"]).all())
        self.assertEqual(len(risk),2)
        with self.assertRaisesRegex(ValueError,"Unknown"):
            evaluate_warm_ablation(df,seed=42,epochs=1,modes=("invalid",))

    def test_typeerror_reports_failing_stage(self):
        from unittest.mock import patch
        from src.v41_warm_audit import evaluate_warm_ablation
        with patch("src.v41_warm_audit.train_integrated",
                   side_effect=TypeError("unsupported data input")):
            with self.assertRaisesRegex(RuntimeError,
                                        "stage=train_integrated.*TypeError"):
                evaluate_warm_ablation(synthetic_df(),seed=42,epochs=1,
                                       modes=("as_stored",))

    def test_neutral_features_are_not_driven_by_current_risk_values(self):
        data=synthetic_df()
        # Two models with risk fields neutralized should have identical
        # outputs even if current risk data are changed.
        from src.v4_integrated_shadow import train_integrated
        scored,_,_=train_integrated(data,seed=42,epochs=1,
                                   risk_features_mode="neutralized")
        alt=data.copy()
        alt["hs_risk_category"]=9
        alt["declarant_risk_tier"]=1
        rescored,_,_=train_integrated(alt,seed=42,epochs=1,
                                     risk_features_mode="neutralized")
        np.testing.assert_allclose(scored.score,rescored.score)
        np.testing.assert_array_equal(scored.alert_level,rescored.alert_level)


if __name__=="__main__":
    unittest.main()
