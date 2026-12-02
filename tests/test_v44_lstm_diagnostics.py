"""V4.4 offline diagnostic guarantees: attribution, alignment and label safety."""
import unittest
import numpy as np
from src.v44_lstm_diagnostics import (
    diagnose_seed,distribution_summary,normalization_audit,SEEDS,\n    _resolve_lstm_training_indices,
)
from test_v4_integrated import synthetic_df

class TestV44(unittest.TestCase):
    def test_summary_guards_and_tiny_denominator(self):
        with self.assertRaises(ValueError):
            distribution_summary([1.,np.nan])
        raw=np.array([1.,1.,1.,2.])
        a=normalization_audit(raw,np.array([0,1,2]))
        self.assertTrue(a["floor_applied"])
        self.assertEqual(a["denominator"],1e-9)

    def test_cohort_raw_and_normalized_attribution(self):
        report,contribution,cold=diagnose_seed(
            synthetic_df(),seed=42,epochs=1,bootstraps=25)
        self.assertEqual(set(report.cohort),
            {"train_normal","cal_normal","test_normal",
             "test_fraud","test_all"} if "test_fraud" in report.cohort.values else
            {"train_normal","cal_normal","test_normal","test_all"})
        self.assertTrue((report.normalizer_denominator>0).all())
        self.assertTrue(np.isfinite(report.raw_p99).all())
        self.assertTrue((report.raw_error_above_training_q99_fraction>=0).all())
        self.assertAlmostEqual(contribution.fraction_of_top_total.sum(),1.,places=5)
        self.assertEqual(len(cold),4)
        self.assertTrue((cold.calibration_fpr<=.10+1e-12).all())

    def test_heldout_label_change_does_not_change_raw_scores_or_thresholds(self):
        data=synthetic_df()
        a,_,cold_a=diagnose_seed(data,seed=11,epochs=1,bootstraps=25)
        from src.v32_coldstart import split_groups
        _,_,groups=split_groups(data,11)
        altered=data.copy()
        idx=altered.declarant_id.isin(groups)
        altered.loc[idx,"is_fraud_confirmed"]=~altered.loc[idx,"is_fraud_confirmed"].astype(bool)
        b,_,cold_b=diagnose_seed(altered,seed=11,epochs=1,bootstraps=25)
        for cohort in ["train_normal","cal_normal","test_all"]:
            left=a[a.cohort==cohort].iloc[0]
            right=b[b.cohort==cohort].iloc[0]
            self.assertAlmostEqual(left.raw_p95,right.raw_p95)
            self.assertAlmostEqual(left.normalized_p99,right.normalized_p99)
        np.testing.assert_allclose(cold_a.threshold,cold_b.threshold)

    def test_missing_training_indices_reconstructed_exactly(self):
        from src.v4_integrated_shadow import train_integrated
        from src.live_scoring_v3 import causal_features
        frame=synthetic_df()
        scored,meta,_=train_integrated(frame,seed=42,epochs=1,
                                       risk_features_mode="neutralized")
        ordered=frame.sort_values(["submission_time","dec_id"]).reset_index(drop=True)
        _,windows=causal_features(ordered)
        expected=np.asarray(meta["lstm_training_indices"],dtype=int)
        metadata_without_key=dict(meta)
        metadata_without_key.pop("lstm_training_indices")
        reconstructed=_resolve_lstm_training_indices(ordered,windows,
                                                      metadata_without_key)
        np.testing.assert_array_equal(reconstructed,expected)
        bad=dict(meta)
        bad["lstm_training_indices"]=expected[1:]
        with self.assertRaisesRegex(AssertionError,"disagree"):
            _resolve_lstm_training_indices(ordered,windows,bad)

    def test_unknown_seed_rejected(self):
        with self.assertRaisesRegex(ValueError,"preregistered"):
            diagnose_seed(synthetic_df(),seed=900,epochs=1)


if __name__=="__main__":
    unittest.main()
