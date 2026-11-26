"""Part 5 · Explainability of M1 on the test period: SHAP, partial dependence and a surrogate tree. No refit.

Test inputs are rebuilt with the scoring functions; each component is replayed and must match its stored test score
(atol 1e-12) before anything is explained.
- SHAP: iRF by exact cover-based Tree SHAP on the probability scale (with a brute-force Shapley self-test); XGBoost by
  its TreeSHAP (pred_contribs, log-odds); logistic regression by exact linear SHAP on the log-odds scale with the
  training mean as reference (0 after standardisation). Log-odds attributions are rescaled row by row onto the
  probability scale so that they still sum to p(x) - p(reference). M1 is linear in its component probabilities, so its
  attribution is the weighted sum of component attributions; additivity is asserted.
- PDP: a grid of raw values of one feature is written into every component's input space, other inputs unchanged.
- Surrogate: a depth-3 regression tree on raw features predicting logit(M1), fitted on model scores only (no labels).
Tree SHAP is adapted from the author's earlier audited module (ey-fdic-risk-analytics/src/fdic_risk/explain.py).
"""
from datetime import date

import numpy as np
import polars as pl
import xgboost as xgb
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeRegressor, _tree

import common
from accounting import c
import models as M

OUT = common.OUTPUTS / "xai"
CASES = [(15426, date(2020, 6, 30)), (8758, date(2022, 12, 31)), (24735, date(2022, 12, 31))]
PDP_FEATURES = ["leverage_ratio", "noncurrent_loans", "roa_ttm", "funding_cost_ttm_assets"]
KEYS = ["CERT", "prediction_as_of"]
SEED = 42


# ---------- exact Tree SHAP for imodels trees (cover-based), from the audited explain.py ----------
def tree_arrays(t):
    return (t.children_left_, t.children_right_, t.feature_, t.threshold_,
            np.asarray(t.value_)[:, 1].astype(np.float64), np.asarray(t.weighted_n_node_samples_, dtype=np.float64))


def route_left(xv, thr):
    return float(np.float64(np.float32(xv))) <= float(thr)


def expvalue(arr, x, S):
    cl, cr, ft, th, v, w = arr

    def g(j):
        if cl[j] < 0:
            return v[j]
        if ft[j] in S:
            return g(cl[j]) if route_left(x[ft[j]], th[j]) else g(cr[j])
        return (w[cl[j]] * g(cl[j]) + w[cr[j]] * g(cr[j])) / w[j]
    return g(0)


def treeshap_tree(arr, x, M):
    cl, cr, ft, th, v, w = arr
    phi = np.zeros(M)

    def extend(m, pz, po, pi):
        m = [list(e) for e in m]
        n = len(m)
        m.append([pi, pz, po, 1.0 if n == 0 else 0.0])
        for i in range(n - 1, -1, -1):
            m[i + 1][3] += po * m[i][3] * (i + 1) / (n + 1)
            m[i][3] = pz * m[i][3] * (n - i) / (n + 1)
        return m

    def unwind(m, i):
        n = len(m) - 1
        top = m[n][3]
        z, o = m[i][1], m[i][2]
        m = [list(e) for e in m]
        for j in range(n - 1, -1, -1):
            if o != 0:
                t = m[j][3]
                m[j][3] = top * (n + 1) / ((j + 1) * o)
                top = t - m[j][3] * z * (n - j) / (n + 1)
            else:
                m[j][3] = (m[j][3] * (n + 1)) / (z * (n - j))
        for j in range(i, n):
            m[j][0], m[j][1], m[j][2] = m[j + 1][0], m[j + 1][1], m[j + 1][2]
        return m[:n]

    def unwound_sum(m, i):
        n = len(m) - 1
        z, o = m[i][1], m[i][2]
        top = m[n][3]
        tot = 0.0
        for j in range(n - 1, -1, -1):
            if o != 0:
                t = top * (n + 1) / ((j + 1) * o)
                tot += t
                top = m[j][3] - t * z * (n - j) / (n + 1)
            else:
                tot += (m[j][3] / z) / ((n - j) / (n + 1))
        return tot

    def recurse(j, m, pz, po, pi):
        m = extend(m, pz, po, pi)
        if cl[j] < 0:
            for i in range(1, len(m)):
                phi[m[i][0]] += unwound_sum(m, i) * (m[i][2] - m[i][1]) * v[j]
            return
        d = ft[j]
        hot, cold = (cl[j], cr[j]) if route_left(x[d], th[j]) else (cr[j], cl[j])
        iz = io = 1.0
        k = next((i for i in range(1, len(m)) if m[i][0] == d), None)
        if k is not None:
            iz, io = m[k][1], m[k][2]
            m = unwind(m, k)
        recurse(hot, m, iz * w[hot] / w[j], io, d)
        recurse(cold, m, iz * w[cold] / w[j], 0.0, d)
    recurse(0, [], 1.0, 1.0, -1)
    return phi


def forest_shap(clf, X, n_jobs=8):
    trees = [tree_arrays(t) for t in clf.forest_.estimators_]
    M = X.shape[1]
    ev = float(np.mean([(a[5][a[0] < 0] * a[4][a[0] < 0]).sum() / a[5][0] for a in trees]))

    def one(rows):
        return np.vstack([np.mean([treeshap_tree(a, x, M) for a in trees], axis=0) for x in rows])
    chunks = [ch for ch in np.array_split(X, max(1, min(len(X), n_jobs * 6))) if len(ch)]
    return np.vstack(Parallel(n_jobs=n_jobs)(delayed(one)(ch) for ch in chunks)), ev


def self_test():
    """Tree SHAP equals brute-force Shapley on toy imodels trees, and is additive (from the audited module)."""
    from itertools import combinations
    from math import factorial

    from imodels import IRFClassifier
    rng = np.random.default_rng(7)
    X = rng.normal(size=(3000, 5))
    y = ((X[:, 0] + X[:, 1] * X[:, 2] + 0.5 * rng.normal(size=3000)) > 0.5).astype(int)
    toy = IRFClassifier(n_estimators=4, n_iterations=2, n_bootstraps=0, max_depth=5, min_samples_leaf=20,
                        random_state=3, n_jobs=1).fit(X, y)
    for t in toy.forest_.estimators_:
        a = tree_arrays(t)
        feats = sorted({int(f) for f in a[2][a[0] >= 0]})
        for x in X[:4]:
            brute = np.zeros(5)
            for f in feats:
                others = [g for g in feats if g != f]
                for r in range(len(others) + 1):
                    wgt = factorial(r) * factorial(len(feats) - r - 1) / factorial(len(feats))
                    for S in combinations(others, r):
                        brute[f] += wgt * (expvalue(a, x, set(S) | {f}) - expvalue(a, x, set(S)))
            assert np.max(np.abs(treeshap_tree(a, x, 5) - brute)) < 1e-10
    phi, ev = forest_shap(toy, X[:30], n_jobs=2)
    assert np.max(np.abs(phi.sum(1) + ev - toy.predict_proba(X[:30])[:, 1])) < 1e-9
    return True


# ---------- component attributions ----------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def to_probability(phi, base, p):
    """Rescale log-odds attributions per row so they sum to p(x) - sigmoid(base), with p the model's own output
    (XGBoost contributions are float32, so their sum differs from the margin by about 1e-6)."""
    phi = np.asarray(phi, dtype=np.float64)
    p0 = sigmoid(base)
    gap = phi.sum(1)
    safe = np.abs(gap) > 1e-12
    scale = np.where(safe, (p - p0) / np.where(safe, gap, 1.0), 0.0)
    return phi * scale[:, None], p0


def explain_component(bundle, x):
    kind, model = bundle["preprocessing"]["kind"], bundle["model"]
    if kind == "irf":
        return forest_shap(model, x.astype(np.float32))
    p = predict(bundle, x)
    if kind == "native":
        contrib = model.get_booster().predict(xgb.DMatrix(x, missing=np.nan), pred_contribs=True)
        return to_probability(contrib[:, :-1], float(np.mean(contrib[:, -1])), p)
    phi = model.coef_[0] * x  # standardized inputs: training mean is the zero reference
    return to_probability(phi, float(model.intercept_[0]), p)


def predict(bundle, x):
    if bundle["preprocessing"]["kind"] == "irf":
        x = x.astype(np.float32)
    return bundle["model"].predict_proba(x)[:, 1].astype(np.float64)  # XGB returns float32


def combined_shap(models, weights, X, rows):
    """Weighted per-feature attribution on the probability scale; returns long table and base value."""
    parts, base = [], 0.0
    for name, bundle in models.items():
        phi, b = explain_component(bundle, X[name])
        p = predict(bundle, X[name])
        assert np.max(np.abs(phi.sum(1) + b - p)) < 1e-8, f"additivity {name}"
        base += weights[name] * b
        parts.append(pl.DataFrame(phi * weights[name], schema=bundle["features"]).with_row_index("row")
                     .unpivot(index="row", variable_name="feature", value_name="phi").with_columns(component=pl.lit(name)))
    long = pl.concat(parts)
    total = long.group_by("row").agg(c("phi").sum()).sort("row")["phi"].to_numpy() + base
    blend = sum(weights[n] * predict(b, X[n]) for n, b in models.items())
    assert np.max(np.abs(total - blend)) < 1e-8, "blend additivity"
    keys = rows.select(KEYS).with_row_index("row")
    return long.join(keys, on="row"), base


def usable(models, X):
    ok = np.ones(len(next(iter(X.values()))), bool)
    for n, b in models.items():
        if b["preprocessing"]["kind"] != "native":
            ok &= np.isfinite(X[n]).all(axis=1)
    return ok


def subset(X, idx):
    return {n: x[idx] for n, x in X.items()}


# ---------- outputs ----------
def global_table(long, rows, raw_cols):
    g = (long.group_by("feature", "component").agg(mean_abs=c("phi").abs().mean())
         .pivot(on="component", index="feature", values="mean_abs").fill_null(0))
    total = long.group_by("row", "feature").agg(c("phi").sum()).group_by("feature").agg(
        mean_abs_total=c("phi").abs().mean(), mean_signed=c("phi").mean())
    # Direction: correlation between the raw feature value and its total attribution.
    per = long.group_by("row", "feature").agg(c("phi").sum()).join(
        rows.with_row_index("row").select("row", *[f for f in raw_cols if f in rows.columns])
        .unpivot(index="row", variable_name="feature", value_name="value"), on=["row", "feature"], how="left")
    corr = per.drop_nulls().group_by("feature").agg(spearman=pl.corr("value", "phi", method="spearman"))
    return total.join(g, on="feature").join(corr, on="feature", how="left").sort("mean_abs_total", descending=True)


def pdp(models, weights, X, raw, feature, grid):
    out = []
    for v in grid:
        blend = np.zeros(len(next(iter(X.values()))))
        for n, b in models.items():
            x = X[n].copy()
            if feature in b["features"]:
                j = b["features"].index(feature)
                st = b["preprocessing"]
                if st["kind"] == "linear":
                    vv = np.clip(v, *[w if w is not None else s for w, s in zip(st["winsor"].get(feature, (None, None)),
                                                                                (-np.inf, np.inf), strict=True)])
                    k = list(st["pool"]).index(feature)
                    x[:, j] = (vv - st["scaler"].mean_[k]) / st["scaler"].scale_[k]
                else:
                    x[:, j] = v
            blend += weights[n] * predict(b, x)
        out.append(dict(feature=feature, value=float(v), mean_score=float(blend.mean())))
    return out


def surrogate(rows, score, features, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    cut = int(0.7 * len(idx))
    Xr = rows.select(features).to_numpy().astype(float)
    target = np.log(score / (1 - score))
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=500, random_state=seed).fit(Xr[idx[:cut]], target[idx[:cut]])
    pred = tree.predict(Xr[idx[cut:]])
    r2 = 1 - ((target[idx[cut:]] - pred) ** 2).sum() / ((target[idx[cut:]] - target[idx[cut:]].mean()) ** 2).sum()
    t = tree.tree_
    paths = {}

    def walk(node, rule):
        if t.feature[node] == _tree.TREE_UNDEFINED:
            paths[node] = rule
            return
        f, thr = features[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], [*rule, f"{f} <= {thr:.3f}"])
        walk(t.children_right[node], [*rule, f"{f} > {thr:.3f}"])
    walk(0, [])
    leaf = tree.apply(Xr)
    y = rows["y"].to_numpy() if "y" in rows.columns else np.full(len(rows), np.nan)
    rules = pl.DataFrame([dict(leaf=int(k), rule=" AND ".join(v), rows=int((leaf == k).sum()),
                               mean_score=float(score[leaf == k].mean()),
                               failure_rate=float(np.nanmean(y[leaf == k])) if (leaf == k).any() else None)
                          for k, v in paths.items()]).sort("mean_score", descending=True)
    return rules, float(r2)




def test_inputs(models, spec, scores, data):
    """M1 component inputs on the scored test rows; each must replay its stored score before it is explained."""
    rows, eff, fills, lags = data
    weights = spec["M1"]["weights"]
    bundles = {m: b for m, b in models["M1"].items() if weights[m] > 0}
    target = scores.select(*KEYS, "y", "failure_name", "failure_date", *[f"M1_{m}" for m in bundles], "M1").join(
        rows.drop("y", "failure_name", "failure_date", "maturity"), on=KEYS, how="left", validate="1:1", maintain_order="left")
    X = {m: M.inputs(b, target, eff, fills, lags) for m, b in bundles.items()}
    for m, b in bundles.items():
        diff = np.max(np.abs(predict(b, X[m]) - target[f"M1_{m}"].to_numpy()))
        assert diff <= 1e-12, f"replay {m}: {diff}"
    return bundles, {m: weights[m] for m in bundles}, target, X


def explain(models, spec, scores, data):
    """SHAP (global + three cases), PDP and surrogate rules for M1. Returns a receipt dictionary."""
    OUT.mkdir(parents=True, exist_ok=True)
    tested = self_test()
    bundles, weights, target, X = test_inputs(models, spec, scores, data)
    models = bundles
    ok = usable(models, X)
    rng = np.random.default_rng(SEED)
    pos = np.flatnonzero(ok & (target["y"].to_numpy() == 1))
    neg = rng.choice(np.flatnonzero(ok & (target["y"].to_numpy() == 0)), 700, replace=False)
    case_idx = [int(target.with_row_index("i").filter((c("CERT") == k) & (c("prediction_as_of") == d))["i"].item())
                for k, d in CASES]
    idx = np.unique(np.r_[pos, neg, case_idx])
    long, base = combined_shap(models, weights, subset(X, idx), target[idx])
    raw_cols = sorted({f for b in models.values() for f in b["features"]})
    glob = global_table(long.filter(c("row").is_in(np.flatnonzero(np.isin(idx, np.r_[pos, neg])).tolist())),
                        target[idx], raw_cols)
    glob.write_csv(OUT / "m1_shap_global.csv", float_precision=8)
    case_rows = [int(np.flatnonzero(idx == i)[0]) for i in case_idx]
    want = pl.DataFrame({"CERT": [k for k, _ in CASES], "prediction_as_of": [d for _, d in CASES]}).cast(
        {"CERT": target["CERT"].dtype, "prediction_as_of": target["prediction_as_of"].dtype})
    cases = (long.filter(c("row").is_in(case_rows)).group_by(*KEYS, "feature").agg(c("phi").sum())
             .join(target.select(*KEYS, "failure_name", "M1").join(want, on=KEYS, how="semi"), on=KEYS))
    values = (target.join(want, on=KEYS, how="semi").select(*KEYS, *[f for f in raw_cols if f in target.columns])
              .unpivot(index=KEYS, variable_name="feature", value_name="raw_value"))
    cases = cases.join(values, on=[*KEYS, "feature"], how="left").with_columns(base=pl.lit(base))
    cases.write_csv(OUT / "m1_shap_cases.csv", float_precision=8)
    s = rng.choice(np.flatnonzero(ok), 3000, replace=False)
    pd_rows = []
    for f in PDP_FEATURES:
        vals = target[s][f].drop_nulls().to_numpy()
        grid = np.unique(np.quantile(vals, np.linspace(0.02, 0.98, 25)))
        pd_rows += pdp(models, weights, subset(X, s), target[s], f, grid)
    pdp_table = pl.DataFrame(pd_rows)
    pdp_table.write_csv(OUT / "m1_pdp.csv", float_precision=8)
    pl.DataFrame({f: target[s][f] for f in PDP_FEATURES}).write_csv(OUT / "m1_pdp_sample_values.csv", float_precision=6)
    m = rng.choice(np.flatnonzero(ok), 60000, replace=False)
    feats = glob["feature"].head(10).to_list()
    rules, r2 = surrogate(target[m], target[m]["M1"].to_numpy(), feats)
    rules.write_csv(OUT / "m1_surrogate_rules.csv", float_precision=8)
    receipt = dict(tree_shap_self_test=tested, shap_rows=len(idx), positives=len(pos), negatives=700, base_value=base,
                   pdp_rows=3000, surrogate_rows=60000, surrogate_features=feats, surrogate_r2_holdout=r2,
                   replay_atol=1e-12, refit=False)
    common.write_json(OUT / "receipt.json", receipt)
    return glob, cases, pdp_table, rules, receipt


def caught_vs_missed(models, spec, universe, data):
    """Mean attribution per feature for test positives inside vs outside the quarterly top-1% list (drawn over every
    scorable bank, as in the main metrics). Explains which signals separate the failures M1 ranks high from those it
    misses; no refit, scores replayed first."""
    import evaluate as ev
    flags = ev.alert_flags(universe["M1"].to_numpy(), universe["CERT"].to_numpy(), universe["prediction_as_of"].to_numpy(), 1)
    flagged = universe.with_columns(top1=pl.Series(flags)).filter(c("y") == 1).select(*KEYS, "top1")
    labelled = universe.filter(c("y").is_not_null())
    bundles, weights, target, X = test_inputs(models, spec, labelled, data)
    target = target.join(flagged, on=KEYS, how="left", maintain_order="left").with_columns(c("top1").fill_null(False))
    ok = usable(bundles, X)
    idx = np.flatnonzero(ok & (target["y"].to_numpy() == 1))
    long, base = combined_shap(bundles, weights, subset(X, idx), target[idx])
    rows = target[idx].with_row_index("row").select("row", "top1", "CERT", "prediction_as_of")
    table = (long.group_by("row", "feature").agg(c("phi").sum()).join(rows, on="row")
             .group_by("feature", "top1").agg(mean_phi=c("phi").mean(), rows=pl.len(), banks=c("CERT").n_unique()))
    table.write_csv(OUT / "m1_shap_caught_missed.csv", float_precision=8)
    return table, base


def explain_refit(last):
    """Appendix: SHAP and PDP of the annual refit fitted for 2025 (labels matured by 2024-12-31), on forecasts of 2025."""
    models, weights, rows = last["bundles"], last["weights"], last["rows"]
    models = {m: b for m, b in models.items() if weights[m] > 0}
    X = {m: M.inputs(b, rows, last["eff"], last["fills"], last["lags"]) for m, b in models.items()}
    ok = usable(models, X)
    rng = np.random.default_rng(SEED)
    idx = np.unique(np.r_[np.flatnonzero(ok & (rows["y"].to_numpy() == 1)), rng.choice(np.flatnonzero(ok), 600, replace=False)])
    long, base = combined_shap(models, weights, subset(X, idx), rows[idx])
    raw_cols = sorted({f for b in models.values() for f in b["features"]})
    glob = global_table(long, rows[idx], raw_cols)
    glob.write_csv(OUT / "h1_2025_shap_global.csv", float_precision=8)
    s = rng.choice(np.flatnonzero(ok), 3000, replace=False)
    pd_rows = []
    for f in PDP_FEATURES:
        vals = rows[s][f].drop_nulls().to_numpy()
        grid = np.unique(np.quantile(vals, np.linspace(0.02, 0.98, 25)))
        pd_rows += pdp(models, weights, subset(X, s), rows[s], f, grid)
    table = pl.DataFrame(pd_rows)
    table.write_csv(OUT / "h1_2025_pdp.csv", float_precision=8)
    return glob, table
