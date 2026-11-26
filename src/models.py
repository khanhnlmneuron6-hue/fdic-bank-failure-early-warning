"""Part 4/5 · Feature selection, train-only preprocessing and the models, all learned on the training window.

One recipe serves every model: (1) preprocessing learned on the fit rows (efficiency cap, winsor limits, scaler,
nearest-neighbour donors from earlier training quarters); (2) feature selection on the fit rows: 64-tree random-forest
importance (top 15 for the iterative random forest, top 40 for XGBoost) and L1 logistic regression (C = 0.1, non-zero
coefficients) for the logistic model; (3) the three learners. M1 blends them with weights from ensemble selection on
forward out-of-fold predictions inside the training window; M2 averages the three tuned learners equally.
"""
from contextlib import contextmanager
from datetime import date
from itertools import product
import json
from pathlib import Path

import imodels
import joblib
import numpy as np
import polars as pl
from joblib import parallel_backend
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

import accounting
from accounting import MODEL_FEATURES, TWO_TAIL, UPPER_TAIL, apply_flow_fills, c, cohort_keys, eff_with_cap, fit_eff_cap
from features import ewma_cols, smoothed_eff

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "data/models"
ROW_KEYS = ["CERT", "report_period_end", "prediction_as_of", "form"]
WIDE = ["asset_growth_yoy", "eq_assets_chg4", "noncurrent_loans_chg4", "roa_ttm_chg4", "div_assets", "reserve_loans_chg4",
        "loans_deposits_chg4", "borrowed_assets_chg4", "ore_assets_chg4", "npa_assets_chg4", "eq_assets_chg1",
        "eq_assets_vol4", "noncurrent_loans_chg1", "noncurrent_loans_vol4", "npa_assets_chg1", "npa_assets_vol4",
        "loans_deposits_chg1", "loans_deposits_vol4", "eq_assets_d2", "noncurrent_loans_d2", "eq_assets_peerpct",
        "noncurrent_loans_peerpct", "npa_assets_peerpct", "roa_ttm_peerpct", "loans_deposits_peerpct", "state_npl_stress"]
# The uninsured-deposit share is left out: its definition breaks inside the training window (insurance limit raised
# from 100,000 to 250,000 USD in 2008–2010; Section 3).
POOL = [*MODEL_FEATURES, *WIDE, *ewma_cols, "deposit_growth_qoq", "deposit_growth_yoy"]
assert len(POOL) == len(set(POOL)) == 63
LEARNERS = ("iRF", "LR", "XGB")
DEFAULT = {"iRF": {"max_depth": 8, "min_samples_leaf": 20},
           "XGB": {"max_depth": 3, "min_child_weight": 20, "reg_lambda": 10}, "LR": {"C": 1.0}}
GRID = {"iRF": {"max_depth": [6, 8, 10], "min_samples_leaf": [10, 20, 40]},
        "XGB": {"max_depth": [2, 3, 4], "min_child_weight": [10, 20, 40], "reg_lambda": [5, 15]},
        "LR": {"C": [.1, .25, .5, 1., 2.]}}
FOLDS = {"2008H1": (date(2007, 12, 31), date(2008, 6, 30)), "2008H2": (date(2008, 6, 30), date(2008, 12, 31)),
         "2009H1": (date(2008, 12, 31), date(2009, 6, 30)), "2009H2": (date(2009, 6, 30), date(2009, 12, 31))}
WEIGHT_FOLDS = ("2009H1", "2009H2")


def factory(learner, params, jobs=-1):
    if learner == "iRF":
        return imodels.IRFClassifier(n_bootstraps=0, n_iterations=2, n_estimators=150, n_jobs=jobs, random_state=42, **params)
    if learner == "LR":
        return LogisticRegression(max_iter=1000, random_state=42, **params)
    return XGBClassifier(subsample=.8, colsample_bytree=.8, learning_rate=.05, n_estimators=300, eval_metric="logloss",
                         random_state=42, n_jobs=jobs, **params)


@contextmanager
def recorded_donors(captured):
    """Capture the observed, scaled KNN donor pool of the linear preprocessing (it is reused at scoring time)."""
    original = accounting.fill_feature_knn

    def record(rows, pool, **kwargs):
        if rows is pool:
            captured.append(pool)
        return original(rows, pool, **kwargs)

    accounting.fill_feature_knn = record
    try:
        yield
    finally:
        accounting.fill_feature_knn = original


def prepare(fit, hold, eff, fills, lags, percentile=()):
    """Native (trees) and linear (complete, winsorised, scaled) matrices; every state is learned on `fit`."""
    cap = fit_eff_cap(fit["eff_reference"].drop_nulls())
    smooth = smoothed_eff(lags, cap)
    x, z = (rows.join(smooth, on=cohort_keys, how="left", validate="1:1", maintain_order="left").select(*ROW_KEYS, *POOL)
            for rows in (fit, hold))
    tails = TWO_TAIL | {n for n in POOL if n.endswith(("_chg4", "_chg1", "_d2")) or n in
                        {"asset_growth_yoy", "state_npl_stress", "deposit_growth_qoq", "deposit_growth_yoy", "roa_ttm_ewma"}}
    upper = (UPPER_TAIL | {n for n in POOL if n.endswith("_vol4") or n == "funding_cost_ttm_assets_ewma"}) - set(percentile)
    native = accounting.prepare_model_fold(x, z, eff, needs_complete=False, model_features=POOL)
    donors = []
    with recorded_donors(donors):
        linear = accounting.prepare_model_fold(x, z, eff, needs_complete=True, flow_fills=fills, model_features=POOL,
                                               two_tail=tails, upper_tail=upper)
    assert native["eff_cap"] == linear["eff_cap"] == cap and len(donors) == 1
    assert donors[0]["prediction_as_of"].max() <= fit["prediction_as_of"].max()
    return native, linear, cap, donors[0]


def select(native, linear, y, jobs=-1):
    """Train-only feature selection: RF importance (ties broken by name) and L1 logistic regression."""
    rf = RandomForestClassifier(n_estimators=64, max_depth=6, min_samples_leaf=15, n_jobs=jobs, random_state=42)
    rf.fit(native["X_train"].to_numpy(), y)
    order = [n for n, _ in sorted(zip(POOL, rf.feature_importances_, strict=True), key=lambda t: (-t[1], t[0]))]
    a = linear["X_train"].select(POOL).to_numpy()
    good = np.isfinite(a).all(axis=1)
    l1 = LogisticRegression(solver="liblinear", penalty="l1", C=.1, max_iter=2000, random_state=42).fit(a[good], y[good])
    assert l1.n_iter_.max() < 2000
    chosen = {"iRF": order[:15], "XGB": order[:40], "LR": [n for n, v in zip(POOL, l1.coef_[0], strict=True) if v != 0]}
    assert chosen["LR"]
    return chosen


def matrices(fit, hold, eff, fills, lags, chosen=None, percentile=(), jobs=-1, prepared=None):
    """Preprocessing, selection (unless `chosen` is given) and the per-learner matrices and states.
    `prepared` reuses the output of prepare() for the same fit/hold rows."""
    native, linear, cap, linear_donors = prepared or prepare(fit, hold, eff, fills, lags, percentile)
    y = fit["y"].to_numpy()
    chosen = chosen or select(native, linear, y, jobs)
    needed = set(chosen["iRF"]) | set(accounting.distance_features)
    irf_pool = [n for n in POOL if n in needed]
    ix, iz = (apply_flow_fills(rows.select(ROW_KEYS).hstack(native[key].select(irf_pool)), fills, irf_pool, cap)
              for rows, key in ((fit, "X_train"), (hold, "X_eval")))
    sources = {"iRF": {"X_train": accounting.fill_feature_knn(ix, ix, feature_cols=irf_pool),
                       "X_eval": accounting.fill_feature_knn(iz, ix, feature_cols=irf_pool)},
               "LR": linear, "XGB": native}
    states = {"iRF": dict(kind="irf", pool=irf_pool, cap=cap, donors=ix),
              "LR": dict(kind="linear", pool=linear["X_train"].columns, cap=cap, scaler=linear["scaler"],
                         winsor=linear["winsor_limits"], donors=linear_donors),
              "XGB": dict(kind="native", pool=native["X_train"].columns, cap=cap)}
    out = {}
    for learner in LEARNERS:
        a, b = (sources[learner][k].select(chosen[learner]).to_numpy() for k in ("X_train", "X_eval"))
        if learner == "iRF":
            a, b = a.astype(np.float32), b.astype(np.float32)
        ok_a = np.ones(len(a), bool) if learner == "XGB" else np.isfinite(a).all(axis=1)
        ok_b = np.ones(len(b), bool) if learner == "XGB" else np.isfinite(b).all(axis=1)
        out[learner] = dict(x=a[ok_a], y=y[ok_a], z=b, ok=ok_b, features=chosen[learner], state=states[learner])
    return out, chosen


def fit_predict(m, learner, params, jobs=-1):
    model = factory(learner, params, jobs)
    with parallel_backend("threading"):
        model.fit(m["x"], m["y"])
        p = np.full(len(m["z"]), np.nan)
        p[m["ok"]] = model.predict_proba(m["z"][m["ok"]])[:, 1]
    return model, p


def fit_components(fit, hold, eff, fills, lags, params=None, chosen=None, percentile=(), jobs=-1):
    """Fit the three learners on `fit`; returns bundles, predictions on `hold` and the chosen features."""
    params = params or DEFAULT
    mats, chosen = matrices(fit, hold, eff, fills, lags, chosen, percentile, jobs)
    bundles, preds = {}, {}
    for learner in LEARNERS:
        model, preds[learner] = fit_predict(mats[learner], learner, params[learner], jobs)
        bundles[learner] = dict(model=model, features=mats[learner]["features"], preprocessing=mats[learner]["state"])
    return bundles, preds, chosen


def fold_rows(train, fold):
    cutoff, last = FOLDS[fold]
    fit = train.filter(c("maturity") <= cutoff)
    hold = train.filter(c("prediction_as_of").is_between(cutoff, last, closed="right"))
    assert fit["maturity"].max() <= cutoff < hold["prediction_as_of"].min()
    assert fit.filter(c("y") == 1)["CERT"].n_unique() >= 10, f"{fold}: fewer than 10 failing banks to learn from"
    return fit, hold


def fold_audit(train):
    """Per forward fold: the rows a fold learns from and scores, the latest label maturity it sees, and the efficiency
    cap learned from its own fit rows (prepare() recomputes this cap, the winsor limits, the scaler and the KNN donors
    on the fit rows of every fold, and asserts that no donor is later than the last fit forecast)."""
    rows = []
    for fold in FOLDS:
        fit, hold = fold_rows(train, fold)
        rows.append(dict(fold=fold, fit_rows=fit.height, fit_first=fit["prediction_as_of"].min(), fit_last=fit["prediction_as_of"].max(),
                         latest_label_maturity=fit["maturity"].max(), fit_failed_banks=fit.filter(c("y") == 1)["CERT"].n_unique(),
                         score_first=hold["prediction_as_of"].min(), score_last=hold["prediction_as_of"].max(), score_rows=hold.height,
                         eff_cap_fit_rows=fit_eff_cap(fit["eff_reference"].drop_nulls()), used_for="tuning (M2)" + (", M1 weights" if fold in WEIGHT_FOLDS else "")))
    out = pl.DataFrame(rows)
    assert (out["latest_label_maturity"] < out["score_first"]).all()
    return out


CORE7 = ["eq_assets", "noncurrent_loans", "reserve_loans", "roa_ttm", "loans_deposits", "borrowed_assets", "log_assets"]


EXTRA = ("RF", "HGB", "LinearSVC")  # comparison-only learners; fitted on the XGB (native) or LR (linear) matrix
LAYER_LEVEL = list(MODEL_FEATURES)
LAYER_DYNAMIC = LAYER_LEVEL + [n for n in POOL if n not in LAYER_LEVEL and not n.endswith("_peerpct") and n != "state_npl_stress"]


def extra_predict(m, learner, jobs=-1):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.svm import LinearSVC
    model = {"RF": RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_features="sqrt", n_jobs=jobs, random_state=42),
             "HGB": HistGradientBoostingClassifier(max_iter=300, learning_rate=.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=42),
             "LinearSVC": LinearSVC(C=.1, dual=False, max_iter=5000)}[learner]
    model.fit(m["x"], m["y"])
    p = np.full(len(m["z"]), np.nan)
    p[m["ok"]] = (model.decision_function if learner == "LinearSVC" else lambda z: model.predict_proba(z)[:, 1])(m["z"][m["ok"]])
    return p


def candidate_sets(prep, y_fit, jobs=-1):
    """Candidate feature sets of one fold, learned on its fit rows only: literature (CAMELS 7), information layers
    (level; level + dynamics; all 63 with peer and state context), a univariate filter (top 20 by |ROC-AUC − 0.5|),
    and the embedded selectors (L1 logistic; random-forest importance top 15 / 25 / 40)."""
    from sklearn.metrics import roc_auc_score
    base = select(prep[0], prep[1], y_fit, jobs)
    x = prep[0]["X_train"]
    order = [n for n, _ in sorted(zip(POOL, RandomForestClassifier(n_estimators=64, max_depth=6, min_samples_leaf=15, n_jobs=jobs,
             random_state=42).fit(x.to_numpy(), y_fit).feature_importances_, strict=True), key=lambda t: (-t[1], t[0]))]
    assert order[:40] == base["XGB"] and order[:15] == base["iRF"]
    auc = {}
    for n in POOL:
        v = x[n].to_numpy().astype(float); ok = np.isfinite(v)
        auc[n] = abs(roc_auc_score(y_fit[ok], v[ok]) - .5)
    return {"CAMELS 7": CORE7, "Lớp mức (30)": LAYER_LEVEL, "Mức + động thái": LAYER_DYNAMIC, "Toàn bộ 63": list(POOL),
            "Lọc đơn biến top 20": sorted(POOL, key=lambda n: (-auc[n], n))[:20], "L1 (C = 0,1)": base["LR"],
            "RF top 15": order[:15], "RF top 25": order[:25], "RF top 40": order[:40]}


def model_grid(train, eff, fills, lags, folds=tuple(FOLDS), skip=frozenset(), pred_dir=None, jobs=-1):
    """Development-only grid on the forward folds: six learners (iRF, LR, XGB with default parameters; RF, HGB and
    LinearSVC for comparison) × nine candidate feature sets, scored on each fold's held-out half-year. `skip` holds
    (fold, set, learner) already computed; `pred_dir` keeps the held-out predictions for ensemble experiments."""
    rows = []
    for fold in folds:
        fit, hold = fold_rows(train, fold)
        prep = prepare(fit, hold, eff, fills, lags)
        y_fit, y = fit["y"].to_numpy(), hold["y"].to_numpy()
        preds = hold.select("CERT", "prediction_as_of", "y")
        for name, cols in candidate_sets(prep, y_fit, jobs).items():
            todo = [m for m in (*LEARNERS, *EXTRA) if (fold, name, m) not in skip]
            if not todo:
                continue
            mats, _ = matrices(fit, hold, eff, fills, lags, chosen={m: cols for m in LEARNERS}, jobs=jobs, prepared=prep)
            for learner in todo:
                p = (fit_predict(mats[learner], learner, DEFAULT[learner], jobs)[1] if learner in LEARNERS
                     else extra_predict(mats["LR" if learner == "LinearSVC" else "XGB"], learner, jobs))
                ok = np.isfinite(p)
                rows.append(dict(fold=fold, feature_set=name, n_features=len(cols), learner=learner,
                                 AP=float(average_precision_score(y[ok], p[ok])),
                                 Brier=None if learner == "LinearSVC" else float(brier_score_loss(y[ok], p[ok])),
                                 scored=float(ok.mean()), constant=bool(np.nanstd(p) == 0)))
                preds = preds.with_columns(pl.Series(f"{learner}|{name}", p))
                print(fold, name, learner, round(rows[-1]["AP"], 4), flush=True)
        if pred_dir:
            Path(pred_dir).mkdir(parents=True, exist_ok=True)
            preds.write_parquet(Path(pred_dir) / f"{fold}.parquet")
    return pl.DataFrame(rows)


def oob_check(train, validation, eff, fills, lags, jobs=-1):
    """AP of the 64-tree selection forest three ways: out-of-bag on the whole training window (each row scored only by
    trees whose bootstrap sample left it out), on each forward fold (fit on that fold's fit rows) and on validation 2011."""
    from sklearn.metrics import roc_auc_score

    def forest(fit, hold):
        native = prepare(fit, hold, eff, fills, lags)[0]
        rf = RandomForestClassifier(n_estimators=64, max_depth=6, min_samples_leaf=15, n_jobs=jobs, random_state=42, oob_score=True)
        rf.fit(native["X_train"].to_numpy(), fit["y"].to_numpy())
        return rf, rf.predict_proba(native["X_eval"].to_numpy())[:, 1]

    def row(name, y, p):
        return dict(evaluation=name, rows=len(y), AP=float(average_precision_score(y, p)), ROC_AUC=float(roc_auc_score(y, p)))

    rows = []
    for fold in FOLDS:
        fit, hold = fold_rows(train, fold)
        rows.append(row(f"OOT {fold}", hold["y"].to_numpy(), forest(fit, hold)[1]))
    rf, p = forest(train, validation)
    y, oob = train["y"].to_numpy(), rf.oob_decision_function_[:, 1]
    ok = np.isfinite(oob)
    return [row("OOB train 2002Q2–2009Q4", y[ok], oob[ok])] + rows + [row("Validation 2011", validation["y"].to_numpy(), p)]


def configurations(learner):
    """The grid plus the default (the default need not be a grid point)."""
    names = list(GRID[learner])
    grid = [dict(zip(names, values, strict=True)) for values in product(*GRID[learner].values())]
    return grid + ([DEFAULT[learner]] if DEFAULT[learner] not in grid else [])


def forward_folds(train, eff, fills, lags, jobs=-1, cache=None):
    """Every configuration on four forward folds inside train (selection relearned in each fold). `cache` (a folder)
    keeps finished folds so an interrupted run can resume; the notebook runs without it."""
    rows, oof = [], {}
    for fold in FOLDS:
        if cache and (Path(cache) / f"{fold}.joblib").exists():
            done = joblib.load(Path(cache) / f"{fold}.joblib")
            rows += done["rows"]
            oof |= done["oof"]
            continue
        start = len(rows)
        fit, hold = fold_rows(train, fold)
        mats, _ = matrices(fit, hold, eff, fills, lags, jobs=jobs)
        y = hold["y"].to_numpy()
        for learner in LEARNERS:
            for params in configurations(learner):
                _, p = fit_predict(mats[learner], learner, params, jobs)
                ok = np.isfinite(p)
                rows.append(dict(fold=fold, learner=learner, params=json.dumps(params), hold_rows=len(y),
                                 AP=float(average_precision_score(y[ok], p[ok])), Brier=float(brier_score_loss(y[ok], p[ok])),
                                 log_loss=float(log_loss(y[ok], p[ok], labels=[0, 1]))))
                if fold in WEIGHT_FOLDS and params == DEFAULT[learner]:
                    oof[(fold, learner)] = (hold.select("CERT", "prediction_as_of", "y"), p)
        if cache:
            Path(cache).mkdir(parents=True, exist_ok=True)
            joblib.dump(dict(rows=rows[start:], oof={k: v for k, v in oof.items() if k[0] == fold}), Path(cache) / f"{fold}.joblib")
        print(f"{fold} done", flush=True)
    return pl.DataFrame(rows), oof


def tuned_params(grid_table):
    """Per learner: the configuration with the best mean fold AP, adopted only if its mean Brier and log-loss are
    not worse than the default's (otherwise the default stays)."""
    mean = grid_table.group_by("learner", "params").agg(c("AP").mean(), c("Brier").mean(), c("log_loss").mean(),
                                                        c("AP").min().alias("worst_AP"))
    out = {}
    for learner in LEARNERS:
        g = mean.filter(c("learner") == learner)
        best = g.sort(["AP", "params"], descending=[True, False]).row(0, named=True)
        base = next(r for r in g.iter_rows(named=True) if json.loads(r["params"]) == DEFAULT[learner])
        keep = best["Brier"] <= base["Brier"] and best["log_loss"] <= base["log_loss"]
        out[learner] = json.loads(best["params"]) if keep else DEFAULT[learner]
    return out, mean


def ensemble_selection(predictions, y, ensemble_size=25, seed=0, names=LEARNERS):
    """Caruana et al. (2004) forward selection with replacement on AP; keeps the best prefix of the path."""
    rng, ensemble, used, trajectory = np.random.RandomState(seed), [], set(), []
    current = np.zeros(len(y))
    for _ in range(ensemble_size):
        s = len(ensemble)
        scores = np.array([average_precision_score(y, (s * current + p) / (s + 1)) for p in predictions.T]).round(6)
        best_all = np.flatnonzero(scores == scores.max())
        if len(best_all) > 1 and used & set(best_all):
            best_all = np.array([b for b in best_all if b in used])
        best = rng.choice(best_all)
        current = (s * current + predictions[:, best]) / (s + 1)
        ensemble.append(best)
        used.add(best)
        trajectory.append(scores[best])
    path = ensemble[: int(np.argmax(trajectory)) + 1]
    weights = np.bincount(path, minlength=predictions.shape[1]) / len(path)
    return dict(zip(names, weights.tolist(), strict=True)), float(max(trajectory))


LOCKED = {"iRF": "iRF|RF top 15", "LR": "LR|L1 (C = 0,1)", "XGB": "XGB|RF top 40"}  # M1's components in model_grid names


def ensemble_trials(pred_dir, top=8):
    """Ensemble techniques on the out-of-fold predictions of the two weight folds (2009H1, 2009H2) kept by
    model_grid. Rows: M1's three components alone, the best single grid model, equal and rank averages, stacking
    (logistic on component logits) and Caruana selection, the last two cross-fitted between the halves (fit on one,
    scored on the other), and Caruana as used for M1 (selected and scored on the same predictions), on M1's three
    components and on the `top` grid models by AP."""
    from scipy.stats import rankdata
    d = pl.concat([pl.read_parquet(Path(pred_dir) / f"{f}.parquet").with_columns(fold=pl.lit(f)) for f in WEIGHT_FOLDS], how="diagonal")
    y, half = d["y"].to_numpy(), d["fold"].to_numpy()
    prob = [k for k in d.columns if "|" in k and not k.startswith("LinearSVC")]
    P = {k: d[k].to_numpy() for k in prob}

    def ap(p, ok):
        return float(average_precision_score(y[ok], p[ok]))

    def crossfit(cols, fit):
        out = np.full(len(y), np.nan)
        for a, b in (WEIGHT_FOLDS, WEIGHT_FOLDS[::-1]):
            out[half == b] = fit(cols[half == a], y[half == a], cols[half == b])
        return out

    def stack(xa, ya, xb):
        lg = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6)))
        return LogisticRegression(max_iter=1000).fit(lg(xa), ya).predict_proba(lg(xb))[:, 1]

    def caruana(xa, ya, xb):
        w, _ = ensemble_selection(xa, ya, names=range(xa.shape[1]))
        return xb @ np.array(list(w.values()))

    L = np.column_stack([P[k] for k in LOCKED.values()])
    ok = np.isfinite(L).all(axis=1)
    singles = {k: ap(P[k], ok & np.isfinite(P[k])) for k in prob}
    best = max(singles, key=singles.get)
    top_names = sorted(singles, key=singles.get, reverse=True)[:top]
    T = np.column_stack([P[k] for k in top_names])
    okt = ok & np.isfinite(T).all(axis=1)
    w3, a3 = ensemble_selection(L[ok], y[ok])
    wt, at = ensemble_selection(T[okt], y[okt], names=top_names)
    rows = [*(dict(technique=f"Đơn lẻ: {m}", members=k, AP=singles[k], fitted_on="—") for m, k in LOCKED.items()),
            dict(technique="Đơn lẻ tốt nhất trong lưới", members=best, AP=singles[best], fitted_on="—"),
            dict(technique="Trung bình đều 3 thành phần", members="iRF, LR, XGB", AP=ap(L.mean(axis=1), ok), fitted_on="không học"),
            dict(technique="Trung bình hạng 3 thành phần", members="iRF, LR, XGB",
                 AP=ap(np.column_stack([rankdata(x) for x in L.T]).mean(axis=1), ok), fitted_on="không học"),
            dict(technique="Stacking logistic (chéo nửa năm)", members="iRF, LR, XGB", AP=ap(crossfit(np.nan_to_num(L), stack), ok), fitted_on="nửa còn lại"),
            dict(technique="Caruana (chéo nửa năm)", members="iRF, LR, XGB", AP=ap(crossfit(np.nan_to_num(L), caruana), ok), fitted_on="nửa còn lại"),
            dict(technique="Caruana trên cả hai nửa (M1)", members=", ".join(f"{m} {w:.2f}" for m, w in w3.items()), AP=a3, fitted_on="cùng dữ liệu"),
            dict(technique=f"Caruana trên {top} mô hình tốt nhất lưới", members=", ".join(f"{m} {w:.2f}" for m, w in wt.items() if w), AP=at, fitted_on="cùng dữ liệu")]
    return pl.DataFrame(rows).with_columns(rows_scored=pl.lit(int(ok.sum())))


def blend(preds, weights):
    p = np.column_stack([preds[m] for m in LEARNERS])
    w = np.array([weights[m] for m in LEARNERS])
    assert np.isclose(w.sum(), 1)
    return p @ w


def transform(rows, eff, fills, state):
    """Apply a fitted preprocessing state to new rows (validation or test). Nothing is re-learned."""
    cap, pool = state["cap"], state["pool"]
    inputs = rows.select(cohort_keys).join(eff, on=cohort_keys, how="left", validate="1:1", maintain_order="left")
    assert inputs["_bad_revenue"].null_count() == 0
    x = rows.select(*ROW_KEYS, *pool).with_columns(eff_with_cap(inputs, cap)["efficiency_ttm"])
    if state["kind"] == "native":
        return x.select(pool)
    x = apply_flow_fills(x, fills, pool, cap)
    if state["kind"] == "linear":
        x = x.with_columns(c(n).clip(*v) for n, v in state["winsor"].items())
        values = state["scaler"].transform(x.select(pool).to_numpy())
        x = x.with_columns(pl.Series(n, values[:, j], nan_to_null=True) for j, n in enumerate(pool))
    return accounting.fill_feature_knn(x, state["donors"], standardized=state["kind"] == "linear", feature_cols=pool).select(pool)


def inputs(bundle, rows, eff, fills, lags):
    """Model input matrix for new rows: the fitted preprocessing state replayed."""
    state = bundle["preprocessing"]
    target = rows.join(smoothed_eff(lags, state["cap"]), on=cohort_keys, how="left", validate="1:1", maintain_order="left")
    return transform(target, eff, fills, state).select(bundle["features"]).to_numpy()


def predict(bundle, rows, eff, fills, lags):
    """Score new rows with a fitted bundle (preprocessing replayed, then the model)."""
    state = bundle["preprocessing"]
    x = inputs(bundle, rows, eff, fills, lags)
    ok = np.ones(len(x), bool) if state["kind"] == "native" else np.isfinite(x).all(axis=1)
    if state["kind"] == "irf":
        x = x.astype(np.float32)
    p = np.full(len(x), np.nan)
    if ok.any():
        p[ok] = bundle["model"].predict_proba(x[ok])[:, 1]
    return p


def save(models):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, bundles in models.items():
        joblib.dump(bundles, MODEL_DIR / f"{name}.joblib", compress=3)


def train_models(train, validation, eff, fills, lags, grid_table=None, oof=None, jobs=-1, cache=None):
    """Fit M1 and M2 on the whole training window and score Validation 2011. Returns specs, bundles, predictions."""
    with threadpool_limits(limits=1):
        if grid_table is None:
            grid_table, oof = forward_folds(train, eff, fills, lags, jobs, cache)
        tuned, grid_mean = tuned_params(grid_table)
        parts = [oof[(f, "iRF")][0] for f in WEIGHT_FOLDS]
        stacked = np.column_stack([np.concatenate([oof[(f, m)][1] for f in WEIGHT_FOLDS]) for m in LEARNERS])
        y_oof = pl.concat(parts)["y"].to_numpy()
        ok = np.isfinite(stacked).all(axis=1)
        weights, oof_ap = ensemble_selection(stacked[ok], y_oof[ok])
        m1, p1, chosen = fit_components(train, validation, eff, fills, lags, DEFAULT, jobs=jobs)
        m2, p2, _ = fit_components(train, validation, eff, fills, lags, tuned, chosen, jobs=jobs)
    preds = validation.select("CERT", "prediction_as_of", "y").with_columns(
        **{f"M1_{m}": p1[m] for m in LEARNERS}, **{f"M2_{m}": p2[m] for m in LEARNERS},
        M1=blend(p1, weights), M2=blend(p2, {m: 1 / 3 for m in LEARNERS}))
    spec = dict(features=chosen, M1=dict(params=DEFAULT, weights=weights, oof_ap=oof_ap),
                M2=dict(params=tuned, weights={m: 1 / 3 for m in LEARNERS}))
    return spec, {"M1": m1, "M2": m2}, preds, grid_table, grid_mean


def lock(spec, cut_offs, path=ROOT / "config/models.json"):
    """Write the configuration chosen on development data, or check that a rerun chose exactly the same one."""
    record = json.loads(json.dumps(dict(spec=spec, thresholds=cut_offs, pool=POOL, grid=GRID, folds=list(FOLDS),
                                        weight_folds=list(WEIGHT_FOLDS))))
    if path.exists():
        assert json.loads(path.read_text()) == record, "development choices differ from config/models.json"
    else:
        path.write_text(json.dumps(record, indent=1) + "\n")
    return record
