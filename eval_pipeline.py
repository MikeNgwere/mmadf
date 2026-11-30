"""Publication audit: recompute metrics from aligned, held-out predictions.
Usage: python eval_pipeline.py predictions.csv
CSV must contain dec_id, y_true and one binary prediction column per model.
This script does not train models or certify the provenance of predictions.
"""
import argparse
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2

def metrics(y, p):
    tp = int(np.sum((y == 1) & (p == 1)))
    tn = int(np.sum((y == 0) & (p == 0)))
    fp = int(np.sum((y == 0) & (p == 1)))
    fn = int(np.sum((y == 1) & (p == 0)))
    def ratio(a, b):
        return a / b if b else None
    return dict(tp=tp, tn=tn, fp=fp, fn=fn,
                precision=ratio(tp, tp+fp), recall=ratio(tp,tp+fn),
                f1=ratio(2*tp,2*tp+fp+fn), fpr=ratio(fp,fp+tn),
                fdr=ratio(fp,tp+fp), accuracy=ratio(tp+tn,len(y)))

def mcnemar(y, p, q):
    a, z = p == y, q == y
    b = int(np.sum(a & ~z))
    c = int(np.sum(~a & z))
    n = b+c
    stat = max(abs(b-c)-1,0)**2/n if n else 0.0
    return dict(b=b,c=c,chi2_cc=stat,
                p_exact=float(binomtest(b,n,0.5).pvalue) if n else 1.0,
                p_asymptotic=float(chi2.sf(stat,1)) if n else 1.0)

def run(path, reference):
    df = pd.read_csv(path)
    if df.empty or df.dec_id.isna().any() or df.dec_id.duplicated().any():
        raise ValueError("Require nonempty unique transaction IDs")
    cols = [c for c in df if c not in ("dec_id","y_true")]
    if reference not in cols:
        raise ValueError("Missing reference prediction column")
    for c in ["y_true"]+cols:
        if not df[c].isin([0,1]).all():
            raise ValueError(f"Nonbinary or missing value in {c}")
    y = df.y_true.to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("Both ground-truth classes required")
    result = {"n":len(y),"fraud":int(y.sum()),
              "metrics":{c:metrics(y,df[c].to_numpy()) for c in cols},
              "mcnemar":{c:mcnemar(y,df[reference].to_numpy(),df[c].to_numpy())
                         for c in cols if c != reference}}
    # Holm adjustment of exact paired-test p-values.
    tests = result["mcnemar"]
    ordered = sorted(tests,key=lambda c:tests[c]["p_exact"])
    running = 0.0
    for i,c in enumerate(ordered):
        running = max(running,min(1.0,(len(ordered)-i)*tests[c]["p_exact"]))
        tests[c]["p_holm"] = running
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions")
    parser.add_argument("--reference",default="mmadf_level2")
    args = parser.parse_args()
    run(args.predictions,args.reference)
