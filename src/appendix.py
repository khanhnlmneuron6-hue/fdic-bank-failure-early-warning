"""Appendix · Annual refit of M1 (H1) and the same refit with drifting level features as percentiles (H2).

H1 refits M1's recipe for every year Y from 2013 to 2025 on all labels that matured by December 31 of Y-1 (forecasts
from 2002Q2): preprocessing, feature selection and the three learners are relearned; M1's blend weights are kept.
H2 is H1 after a development-only rule: a level feature becomes its within-quarter percentile among eligible banks
when its distribution shifts between training and Validation 2011 (PSI > 0.25) and the percentile ranks failures
better on development rows (larger |AUC - 0.5|). EWMA and past-value fills of a switched feature use past percentiles.
"""
from datetime import date

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from accounting import MODEL_FEATURES, c, cohort_keys
import dataset as D
import evaluate as ev
from features import weighted_quarters
import models as M

KEYS = ["CERT", "prediction_as_of"]
YEARS = range(2013, 2026)


def psi(ref, cur):
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    a, b = (np.clip(np.histogram(x, edges)[0] / len(x), 1e-6, None) for x in (ref, cur))
    return float(np.sum((b - a) * np.log(b / a)))


def percentile_rule(train, validation):
    """Development-only drift rule over the 30 level ratios; returns the table and the switched features."""
    dev = pl.concat([train.select("prediction_as_of", "y", *MODEL_FEATURES), validation.select("prediction_as_of", "y", *MODEL_FEATURES)])
    rows = []
    for f in MODEL_FEATURES:
        ok = dev.filter(c(f).is_finite()).with_columns(
            pct=c(f).rank("average").over("prediction_as_of") / c(f).count().over("prediction_as_of"))
        level, pct = (roc_auc_score(ok["y"], ok[n]) for n in (f, "pct"))
        shift = psi(train[f].to_numpy(), validation[f].to_numpy())
        rows.append(dict(feature=f, psi_train_vs_2011=shift, auc_level=level, auc_percentile=pct,
                         switch=shift > .25 and abs(pct - .5) > abs(level - .5)))
    table = pl.DataFrame(rows)
    return table, table.filter(c("switch"))["feature"].to_list()


def to_percentiles(rows, fills, names):
    """Same-quarter midrank percentiles; the EWMA and the past-value fill of each feature use earlier percentiles."""
    quarter = "report_period_end"
    ranks = rows.select(*cohort_keys, "qi", *[((c(n).rank("average").over(quarter) - .5) / c(n).count().over(quarter)).alias(n)
                                              for n in names])
    out, fills = rows.with_columns(ranks.select(names)), fills
    for n in names:
        lagged = ranks.select(*cohort_keys, "qi", n)
        for lag in range(1, 8):
            lagged = lagged.join(ranks.select("CERT", (c("qi") + lag).alias("qi"), c(n).alias(f"{n}_{lag}")),
                                 on=["CERT", "qi"], how="left", validate="1:1", maintain_order="left")
        values = [c(n), *[c(f"{n}_{lag}") for lag in range(1, 8)]]
        if f"{n}_ewma" in out.columns:
            out = out.with_columns(lagged.select(weighted_quarters(values).alias(f"{n}_ewma")))
        if f"locf_{n}" in fills.columns:
            past = lagged.select(*cohort_keys, pl.coalesce(*values[1:5]).alias("past"))
            fills = fills.join(past, on=cohort_keys, how="left", validate="1:1").with_columns(
                pl.when(c(f"locf_{n}").is_not_null()).then(c("past")).alias(f"locf_{n}")).drop("past")
    return out, fills


def run(clean, scores, spec, train, validation, jobs=-1):
    """Annual refits for 2013–2025 on the scored test rows (labelled or not: unlabelled rows only enter the alert
    budgets). Fits use matured labels only. Returns the scored frame, the drift rule, the audit and
    the 2025 H1 bundles (for SHAP)."""
    rule, switched = percentile_rule(train, validation)
    rows, eff, fills, lags = D.all_rows(clean)
    rows_h2, fills_h2 = to_percentiles(rows, fills, switched)  # ranks over all eligible banks, before labels
    no_cap = [*switched, *[f"{n}_ewma" for n in switched if f"{n}_ewma" in M.POOL]]
    weights = spec["M1"]["weights"]
    keep = scores.select(*KEYS, "y", "failure_name", "failure_date", "M1")
    parts, audit, last = [], [], {}
    with threadpool_limits(limits=1):
        for year in YEARS:
            cutoff = date(year - 1, 12, 31)
            joined = keep.filter(c("prediction_as_of").dt.year() == year)
            for arm, data, f in (("H1", rows, fills), ("H2", rows_h2, fills_h2)):
                fit = data.filter(c("y").is_not_null() & (c("maturity") <= cutoff)).sort("prediction_as_of", "CERT")
                hold = joined.select(KEYS).join(data, on=KEYS, validate="1:1", maintain_order="left")
                assert fit["prediction_as_of"].max() <= date(year - 2, 12, 31) and fit["maturity"].max() <= cutoff
                bundles, preds, chosen = M.fit_components(fit, hold, eff, f, lags, M.DEFAULT,
                                                          percentile=no_cap if arm == "H2" else (), jobs=jobs)
                comp = np.column_stack([preds[m] for m in M.LEARNERS])
                w = np.array([weights[m] for m in M.LEARNERS])
                score = np.nansum(comp * w, axis=1) / (np.isfinite(comp) @ w)  # renormalise if a learner cannot score
                joined = joined.with_columns(pl.Series(arm, score))
                y = hold["y"].cast(pl.Float64).to_numpy()
                lab = ~np.isnan(y)
                audit.append(dict(year=year, arm=arm, train_rows=fit.height, train_failed_banks=fit.filter(c("y") == 1)["CERT"].n_unique(),
                                  hold_rows=int(lab.sum()), AP=float(average_precision_score(y[lab], score[lab])) if (y[lab] == 1).any() else None,
                                  irf_features=",".join(chosen["iRF"])))
                if year == YEARS[-1] and arm == "H1":
                    last = dict(bundles=bundles, weights=weights, rows=hold.filter(c("y").is_not_null()), eff=eff, fills=f, lags=lags)
            parts.append(joined)
            print(f"{year} refit done", flush=True)
    scored = pl.concat(parts)
    assert scored.select(*KEYS, "y").equals(keep.select(*KEYS, "y"))
    return scored, rule, pl.DataFrame(audit), last


def paired_bootstrap(frame, arms=("M1", "H1", "H2"), comparisons=(("H1", "M1"), ("H2", "H1"), ("H2", "M1")), draws=1000):
    """AP differences with a paired CERT bootstrap: each draw reweights banks identically for every model."""
    labels = frame["y"].to_numpy()
    bank, index = np.unique(frame["CERT"].to_numpy(), return_inverse=True)
    groups = []
    for p in (frame[name].to_numpy() for name in arms):  # preorder score groups once, exact ties as in sklearn AP
        order = np.argsort(-p, kind="stable")
        end = np.r_[np.flatnonzero(np.diff(p[order])), len(order) - 1]
        groups.append((index[order], labels[order], end))

    def ap(weights, group):
        cid, target, end = group
        w = weights[cid]
        tp, total = np.cumsum(w * target)[end], np.cumsum(w)[end]
        if not tp[-1]:
            return np.nan
        precision = np.divide(tp, total, out=np.zeros(len(total)), where=total > 0)
        return np.sum(np.diff(tp, prepend=0) * precision) / tp[-1]

    point = [ap(np.ones(len(bank), dtype=int), g) for g in groups]
    rng = np.random.default_rng(42)
    sample = np.array([[ap(w, g) for g in groups] for w in
                       (np.bincount(rng.integers(len(bank), size=len(bank)), minlength=len(bank)) for _ in range(draws))])
    rows = []
    for newer, older in comparisons:
        i, j = arms.index(newer), arms.index(older)
        delta = sample[:, i] - sample[:, j]
        valid = delta[np.isfinite(delta)]
        lo, hi = np.quantile(valid, [.025, .975])
        rows.append(dict(newer=newer, older=older, delta_ap=point[i] - point[j], ci_low=lo, ci_high=hi))
    return pl.DataFrame(rows)


def compare(scored):
    """Metrics of M1, H1, H2 by period and paired bootstrap differences."""
    metrics = ev.table(scored, ["M1", "H1", "H2"])
    labelled = scored.filter(c("y").is_not_null())
    boot = pl.concat([paired_bootstrap(labelled.filter(c("prediction_as_of").dt.year().is_between(lo, hi)))
                      .with_columns(period=pl.lit(label)) for label, lo, hi in ev.PERIODS])
    return metrics, boot
