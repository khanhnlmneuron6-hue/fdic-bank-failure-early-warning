"""Part 5 · Metrics, the single test pass, distribution drift and a capital stress test.

Ranking budgets (1% and 5% of banks) apply within each forecast quarter over every bank the models can score on that
day, ties broken by CERT: whether a bank's outcome is later observed is unknown when the list is drawn. Rows without
an observed outcome (y missing) therefore count in the alert budget and as reviews, but not in AP, ROC-AUC, Brier,
log-loss, prevalence or mean probability, which use labelled rows only.
"""
from datetime import date

import numpy as np
import polars as pl
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from accounting import cohort_keys
import dataset as D
import models as M
import panel as P

c = pl.col
PERIODS = (("2013Q1–2025Q2", 2013, 2025), ("2013–2019", 2013, 2019), ("2020–2025Q2", 2020, 2025))
DRIFT_COLS = ("eq_assets", "noncurrent_loans", "reserve_loans", "roa_ttm", "loans_deposits", "borrowed_assets",
              "log_assets", "cash_assets", "securities_assets", "brokered_assets", "deposit_growth_yoy",
              "efficiency_ttm", "funding_cost_ttm_assets")
STRESS_DAYS = [date(2019, 12, 31), date(2023, 3, 31), date(2025, 6, 30)]


def alert_flags(p, ids, dates, pct):
    alerts = np.zeros(len(p), bool)
    for q in np.unique(dates):
        idx = np.flatnonzero(dates == q)
        order = np.lexsort((ids[idx], -p[idx]))
        alerts[idx[order[:idx.size * pct // 100]]] = True
    return alerts


def counts(y, ids, flags):
    hit = flags & (y == 1)
    tp, alerts = int(hit.sum()), int(flags.sum())
    return dict(alerts=alerts, TP=tp, FP=int((flags & (y == 0)).sum()), unlabelled_alerts=int((flags & np.isnan(y)).sum()),
                precision=tp / alerts if alerts else None, events_caught=len(np.unique(ids[hit])))


def metrics(p, y, ids, days):
    """`y` is float with NaN for rows whose outcome is unobserved: they enter the quarterly ranking only."""
    assert len(y) and np.isfinite(p).all()
    y_all = np.asarray(y, float)
    budgets = {pct: counts(y_all, ids, alert_flags(p, ids, days, pct)) for pct in (1, 5)}
    lab = ~np.isnan(y_all)
    p, y, ids, days = p[lab], y_all[lab].astype(int), ids[lab], days[lab]
    year = days.astype("datetime64[Y]").astype(int) + 1970
    yearly = [average_precision_score(y[year == yr], p[year == yr]) for yr in np.unique(year) if (y[year == yr] == 1).any()]
    out = dict(scored_rows=len(y_all), rows=len(y), positive_rows=int(y.sum()), events=len(np.unique(ids[y == 1])), prevalence=float(y.mean()),
               pooled_AP=float(average_precision_score(y, p)) if y.any() else None,
               AP_yearly=float(np.mean(yearly)) if yearly else None,
               ROC_AUC=float(roc_auc_score(y, p)) if np.unique(y).size == 2 else None,
               Brier=float(brier_score_loss(y, p)), log_loss=float(log_loss(y, p, labels=[0, 1])),
               mean_probability=float(p.mean()))
    for pct, budget in budgets.items():
        out |= {f"{k}_{pct}pct": v for k, v in budget.items()}
    return out


def table(frame, names, periods=PERIODS):
    y = frame["y"].cast(pl.Float64).to_numpy()
    ids, days = (frame[n].to_numpy() for n in ("CERT", "prediction_as_of"))
    year = days.astype("datetime64[Y]").astype(int) + 1970
    rows = []
    for name in names:
        p = frame[name].to_numpy()
        for label, lo, hi in periods:
            ix = (year >= lo) & (year <= hi)
            rows.append(dict(model=name, period=label, **metrics(p[ix], y[ix], ids[ix], days[ix])))
    return pl.DataFrame(rows, infer_schema_length=None)


def score(models, spec, rows, eff, fills, lags):
    """Component and blend scores on `rows`, restricted to rows every component can score."""
    preds = {f"{name}_{m}": M.predict(b, rows, eff, fills, lags) for name, bundles in models.items() for m, b in bundles.items()}
    common = np.isfinite(np.column_stack(list(preds.values()))).all(axis=1)
    out = rows.select("CERT", "prediction_as_of", "report_period_end", "y", "maturity", "failure_date", "failure_name")
    out = out.with_columns(**{k: v for k, v in preds.items()}).filter(pl.Series(common))
    blends = {name: M.blend({m: out[f"{name}_{m}"].to_numpy() for m in M.LEARNERS}, spec[name]["weights"]) for name in models}
    return out.with_columns(**blends)


def score_test(models, spec, clean):
    """The single test pass: forecasts 2013Q1–2025Q2, predictors up to the 2025Q1 report. Every scorable row is kept,
    labelled or not (y missing), so that quarterly alert budgets cover all banks known on the forecast day."""
    with threadpool_limits(limits=1):
        rows, eff, fills, lags = D.test_rows(clean)
        assert rows["report_period_end"].max() <= date(2025, 3, 31) and rows["maturity"].max() <= P.DATA_END
        return score(models, spec, rows, eff, fills, lags), (rows, eff, fills, lags)


def bucket(values, edges):
    out = np.searchsorted(edges, values, side="right")
    out[~np.isfinite(values)] = len(edges) + 1
    return out


def drift(train, test):
    """Train-decile PSI (with a missing bucket) and KS between training rows and each test sub-period."""
    rows = []
    for name in DRIFT_COLS:
        a = train[name].to_numpy()
        good = a[np.isfinite(a)]
        edges = np.unique(np.quantile(good, np.arange(1, 10) / 10))
        m = len(edges) + 2
        ra = (np.bincount(bucket(a, edges), minlength=m) + .5) / (len(a) + m * .5)
        for label, lo, hi in PERIODS[1:]:
            b = test.filter(c("prediction_as_of").dt.year().is_between(lo, hi))[name].to_numpy()
            rb = (np.bincount(bucket(b, edges), minlength=m) + .5) / (len(b) + m * .5)
            gb = b[np.isfinite(b)]
            rows.append(dict(period=label, feature=name, train_median=float(np.median(good)),
                             test_median=float(np.median(gb)) if len(gb) else None,
                             PSI=float(np.sum((rb - ra) * np.log(rb / ra))),
                             KS=float(ks_2samp(good, gb, method="asymp").statistic) if len(gb) else None))
    return pl.DataFrame(rows)


def stress(models, spec, clean, scores):
    """One-quarter equity write-down (20% / 60%) at three report dates, assets unchanged (other liabilities absorb
    it), Tier 1 leverage cut proportionally. M1 is rescored with the same models; returns the score changes."""
    raw = P.read_reports(D.HISTORY_START, date(2025, 3, 31))
    report_days = [date(2019, 9, 30), date(2022, 12, 31), date(2025, 3, 31)]
    keys = scores.filter(c("prediction_as_of").is_in(STRESS_DAYS)).select(*cohort_keys, "prediction_as_of", "M1")
    out = []
    for loss in (.2, .6):
        hit = c("report_period_end").is_in(report_days) & (c("EQ") > 0) & c("EQ").is_finite()
        shocked = raw.with_columns(EQ=pl.when(hit).then(c("EQ") * (1 - loss)).otherwise(c("EQ")),
                                   EQUPGR=pl.when(hit).then(c("EQUPGR") - c("EQ") * loss).otherwise(c("EQUPGR")),
                                   LIAB=pl.when(hit).then(c("LIAB") + c("EQ") * loss).otherwise(c("LIAB")),
                                   RBC1AAJ=pl.when(hit).then(c("RBC1AAJ") * (1 - loss)).otherwise(c("RBC1AAJ")))
        panel, _, _ = P.build(shocked.filter(c("report_period_end") >= date(2001, 3, 31)), write=False)
        rows = panel.filter(c("prediction_as_of").is_in(STRESS_DAYS))
        rows = rows.join(keys.select(cohort_keys), on=cohort_keys, how="semi")
        built, eff, fills, lags = D.model_rows(rows, shocked)
        built = built.join(keys.select(*cohort_keys, "M1"), on=cohort_keys, validate="1:1", maintain_order="left")
        after = M.blend({m: M.predict(b, built, eff, fills, lags) for m, b in models["M1"].items()}, spec["M1"]["weights"])
        before = built["M1"].to_numpy()
        for day in STRESS_DAYS:
            ix = (built["prediction_as_of"] == day).to_numpy() & np.isfinite(after)
            delta = after[ix] - before[ix]
            out.append(dict(prediction_as_of=str(day), equity_reduction=loss, banks=int(ix.sum()),
                            mean_before=float(before[ix].mean()), mean_after=float(after[ix].mean()),
                            mean_delta=float(delta.mean()), share_higher=float((delta > 1e-10).mean())))
    return pl.DataFrame(out)
