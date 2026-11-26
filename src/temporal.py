"""Part 5 · Temporal robustness of the single test pass. Read-only on the stored scores; no fitting.

Primary: 2013Q1–2025Q2 . Secondary: 2013–2019 and 2020–2025Q2, same model, same preprocessing, same
quarterly alert budgets. Per period: prevalence, AP with a 95% CERT-cluster bootstrap interval (1,000 draws, seed 42),
lift (AP / prevalence), ROC-AUC, failing banks caught at the 1%/5% budgets, false alarms per quarter and the median
lead time of caught banks. Budgets rank every scorable bank of the quarter; rows without an observed outcome count as
alerts that did not catch a failure, and are left out of AP, ROC-AUC and prevalence.
"""
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

import common
from evaluate import PERIODS, alert_flags

OUT = common.OUTPUTS / "temporal"
c = pl.col


def cert_bootstrap(y, p, ids, draws=1000, seed=42):
    """AP over resampled banks: each CERT keeps all its rows; draws reuse the same bank weights for every model."""
    rng = np.random.default_rng(seed)
    banks, inv = np.unique(ids, return_inverse=True)
    out = []
    for _ in range(draws):
        w = np.bincount(rng.integers(0, len(banks), len(banks)), minlength=len(banks))[inv]
        if (w * y).sum():
            out.append(average_precision_score(y, p, sample_weight=w))
    return np.percentile(out, [2.5, 97.5])


def period_row(frame, col, name, lo, hi):
    f = frame.filter(c("prediction_as_of").dt.year().is_between(lo, hi))
    y_all, p_all = f["y"].cast(pl.Float64).to_numpy(), f[col].to_numpy()
    ids_all, days = f["CERT"].to_numpy(), f["prediction_as_of"].to_numpy()
    lab = ~np.isnan(y_all)
    y, p, ids = y_all[lab].astype(int), p_all[lab], ids_all[lab]
    ap = average_precision_score(y, p)
    ci = cert_bootstrap(y, p, ids)
    row = dict(model=name, period=f"{lo}" if lo == hi else None, scored_rows=len(y_all), rows=len(y), quarters=len(np.unique(days)),
               positive_rows=int(y.sum()), events=len(np.unique(ids[y == 1])), prevalence=float(y.mean()),
               AP=ap, AP_low=ci[0], AP_high=ci[1], lift=ap / y.mean(), ROC_AUC=roc_auc_score(y, p))
    for pct in (1, 5):
        flags = alert_flags(p_all, ids_all, days, pct)
        hit = flags & (y_all == 1)
        caught = np.unique(ids_all[hit])
        lead = (f.filter(pl.Series(hit)).group_by("CERT").agg(
            lead=(c("failure_date").first() - c("prediction_as_of").min()).dt.total_days()))["lead"]
        row |= {f"caught_{pct}pct": len(caught), f"fp_per_quarter_{pct}pct": float((flags & (y_all != 1)).sum() / len(np.unique(days))),
                f"median_lead_days_{pct}pct": float(lead.median()) if len(lead) else None}
    return row


def run(frames, name="temporal_robustness"):
    """frames: {model name: frame with CERT, prediction_as_of, y, failure_date and a score column of that name}."""
    rows = []
    for label, lo, hi in PERIODS:
        for model, frame in frames.items():
            r = period_row(frame, model, model, lo, hi)
            r["period"] = label
            rows.append(r)
    t = pl.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.write_csv(OUT / f"{name}.csv", float_precision=6)
    return t
