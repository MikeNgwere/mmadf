"""Appendix screenshot mode: source integrity and safe descriptions."""
import unittest
import pandas as pd
from dashboard.appendix_paper_views import (
    MODEL,SCREENS,_safe_json,_metadata,_alert_rows,FEATURES,
)

class TestAppendixPaperViews(unittest.TestCase):
    def test_dashboard_uses_local_appendix_import(self):
        # When dashboard/dashboard.py is run directly by Streamlit,
        # 'dashboard' can resolve to dashboard.py, not its sibling folder.
        from pathlib import Path
        source=(Path(__file__).resolve().parents[1]/
                "dashboard"/"dashboard.py").read_text(encoding="utf-8")
        self.assertIn("from appendix_paper_views import render_appendix",source)
        self.assertNotIn("from dashboard.appendix_paper_views import",source)

    def test_five_distinct_paper_screens(self):
        self.assertEqual(len(SCREENS),5)
        self.assertEqual(len(set(SCREENS)),5)
        self.assertEqual(len(FEATURES),7)
        self.assertEqual(MODEL,"mmadf-v2-lstm-2026")

    def test_non_shap_json_feature_parse(self):
        self.assertEqual(_safe_json('{"freq_7d":4}'),{"freq_7d":4})
        self.assertEqual(_safe_json("not json"),{})
        self.assertEqual(_safe_json(None),{})

    def test_metadata_fallback(self):
        def fake_query(sql,params=None):
            self.assertEqual(params,(MODEL,))
            return pd.DataFrame([{"metadata":'{"tau1":0.4,"tau2":0.9}'}])
        self.assertEqual(_metadata(fake_query)["tau2"],0.9)

    def test_alerts_are_version_filtered(self):
        observed=[]
        def fake_query(sql,params):
            observed.append((sql,params))
            return pd.DataFrame()
        self.assertTrue(_alert_rows(fake_query,1).empty)
        self.assertEqual(observed[0][1],(1,MODEL))
        self.assertIn("s.model_version=%s",observed[0][0])
        self.assertIn("JOIN anomaly_scores",observed[0][0])

if __name__=="__main__":
    unittest.main()
