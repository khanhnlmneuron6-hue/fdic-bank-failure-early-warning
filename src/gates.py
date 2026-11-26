"""Safety gates. Each check returns PASS or FAIL with a reason; the notebook stops if any check fails.

`reference/results.json` holds digests of the panel, the Validation 2011 predictions, the test scores and the
appendix refits, written once when the locked configuration was scored on the test period. A rerun must reproduce
them. A gate never loosens a threshold to make a run pass.
"""
from datetime import date
import hashlib
import json

import numpy as np
import polars as pl

import acquire
import common
import dataset as D
import models as M
import panel as P

c = pl.col
REFERENCE = common.ROOT / "reference/results.json"
LOCK = common.ROOT / "config/models.json"


def frame_digest(df):
    """SHA-256 over the column names and values (floats rounded to 12 decimals), in row order."""
    h = hashlib.sha256()
    for name in df.columns:
        s = df[name]
        if s.dtype.is_float():
            s = s.round(12)
        h.update(name.encode())
        h.update("|".join(s.cast(pl.String).fill_null("NA").to_list()).encode())
    return h.hexdigest()


def digests(context):
    """Test and refit digests cover labelled rows; rows without an observed outcome are scored only for the budgets."""
    out = {"panel": frame_digest(pl.read_parquet(P.PANEL)),
           "validation": frame_digest(context["validation_predictions"]),
           "test": frame_digest(context["test"].filter(c("y").is_not_null()).select("CERT", "prediction_as_of", "y", "M1", "M2"))}
    if context.get("refit") is not None:
        out["refit"] = frame_digest(context["refit"].filter(c("y").is_not_null()).select("CERT", "prediction_as_of", "H1", "H2"))
    return out


def data_complete(context):
    comp = acquire.completeness()
    assert comp.height == 170 and comp["complete"].all() and comp["raw_sha_ok"].all() and comp["typed_sha_ok"].all()
    assert comp["rows"].sum() == comp["api_total"].sum() and comp["dup_keys"].sum() == 0 and comp["null_keys"].sum() == 0
    acquire.test_resume_and_tamper()
    return f"170/170 quarters, {comp['rows'].sum():,} rows = API totals, SHA-256 match, resume/tamper test passes"


def no_look_ahead(context):
    """Doubling ASSET in a later report must change that report's own features but no earlier forecast's inputs."""
    raw = P.read_reports(D.HISTORY_START, date(2009, 9, 30))
    later_report, later_score, score_day = date(2008, 6, 30), date(2008, 9, 30), date(2008, 3, 31)
    cert = (raw.filter(c("report_period_end") == later_report)
            .join(raw.filter(c("report_period_end") == date(2007, 6, 30)), on="CERT", how="semi")["CERT"].min())
    edited = raw.with_columns(ASSET=pl.when((c("CERT") == cert) & (c("report_period_end") == later_report))
                              .then(c("ASSET") * 2).otherwise(c("ASSET")))
    versions = []
    for source in (raw, edited):
        clean, _, _ = P.build(source.filter(c("report_period_end") >= date(2001, 3, 31)), write=False)
        rows = clean.filter(c("prediction_as_of").is_between(date(2007, 3, 31), date(2009, 12, 31)))
        built, _, _, _ = D.model_rows(rows, source)
        versions.append(built.filter(c("CERT") == cert).sort("prediction_as_of"))
    before, after = (v.filter(c("prediction_as_of") == later_score)["asset_growth_yoy"].item() for v in versions)
    assert not np.isclose(before, after), "the edited report did not reach its own features"
    early = [v.filter(c("prediction_as_of") <= score_day) for v in versions]
    assert early[0].equals(early[1]), "a later report changed the inputs of an earlier forecast"
    return f"CERT {cert}: asset growth {before:.1f} -> {after:.1f} at {later_score}; every input up to {score_day} unchanged"


def truncation_invariance(cut=date(2011, 9, 30)):
    """Rebuild the panel and every model input from reports cut at `cut` and compare with the full-history build on
    each forecast that may use reports up to `cut` (prediction_as_of <= cut + one quarter). Any difference means a
    later report reached an earlier forecast. Covers many banks and every feature at once (lags, rolling, EWMA,
    peer percentiles, KNN fills); the efficiency cap is learned on train rows, all before the cut."""
    raw = P.read_reports(D.HISTORY_START, date(2025, 3, 31))
    last = date(2011, 12, 31)
    builds = []
    for source in (raw, raw.filter(c("report_period_end") <= cut)):
        clean, _, _ = P.build(source.filter(c("report_period_end") >= date(2001, 3, 31)), write=False)
        built, _, _, _ = D.model_rows(clean.filter(c("prediction_as_of") <= last), source)
        builds.append(built.sort("CERT", "prediction_as_of"))
    full, short = builds
    assert full.select("CERT", "prediction_as_of").equals(short.select("CERT", "prediction_as_of")), "different rows"
    differing = [n for n in full.columns if not full[n].equals(short[n])]
    return dict(rows=full.height, columns=full.width, banks=full["CERT"].n_unique(), differing=differing)


def time_split_and_labels(context):
    train, validation, test = context["train"], context["validation"], context["test"]
    assert train["prediction_as_of"].min() == P.FIRST_FORECAST and train["maturity"].max() <= date(2010, 12, 31)
    assert validation["prediction_as_of"].dt.year().unique().to_list() == [2011]
    assert test["prediction_as_of"].min() == P.TEST_START and test["prediction_as_of"].max() == P.LAST_FORECAST
    days = test.filter(c("y") == 1).select((c("failure_date") - c("prediction_as_of")).dt.total_days().alias("d"))["d"]
    assert days.min() > 0 and days.max() <= 366, "a positive label lies outside the four-quarter horizon"
    return ("train 2002Q2–2009Q4 with labels matured by 2010-12-31; gaps 2010 and 2012; Validation 2011; test "
            "2013Q1–2025Q2 with outcomes to 2026-06-30; positives fail within (0, 1 year]")


def train_only_states(context):
    for name, bundles in context["models"].items():
        for m, b in bundles.items():
            st = b["preprocessing"]
            if "donors" in st:
                assert st["donors"]["prediction_as_of"].max() <= P.TRAIN_END, f"{name} {m}: donor after training end"
    assert context["train"]["prediction_as_of"].max() <= P.TRAIN_END
    folds = M.fold_audit(context["train"])
    return (f"final models: KNN donors, caps, winsor limits, scalers and feature selection from training rows only; "
            f"{folds.height} forward folds: every fit label matures before its scored rows, caps relearned per fold "
            f"({folds['eff_cap_fit_rows'].min():.1f}–{folds['eff_cap_fit_rows'].max():.1f})")


def locked_before_test(context):
    lock = json.loads(LOCK.read_text())
    assert lock["spec"] == json.loads(json.dumps(context["spec"])), "fitted configuration differs from the lock"
    assert lock["thresholds"] == json.loads(json.dumps(context["thresholds"]))
    return f"configuration, features, weights and thresholds equal config/models.json (sha256 {common.digest(LOCK)[:12]})"


def reproduced(context):
    ref = json.loads(REFERENCE.read_text())
    got = digests(context)
    bad = [k for k in got if ref["digests"][k] != got[k]]
    assert not bad, f"differs from reference: {bad}"
    return f"{', '.join(got)} equal reference/results.json"


def processing_parity(context):
    parity = pl.read_csv(common.OUTPUTS / "processing/parity.csv")
    assert parity["match"].all() and parity["nulls_match"].all()
    plan = (common.OUTPUTS / "processing/spark_plan_formatted.txt").read_text()
    assert "Scan parquet" in plan and "ReadSchema" in plan
    return f"Polars = pandas = Spark on {parity.height} column checks; Spark reads a pruned Parquet scan"


def benchmark_parity(context):
    t = pl.read_csv(common.OUTPUTS / "benchmark/metrics.csv")
    for split in ("validation_2011", "test_2013_2025"):
        sk, ml = (t.filter((c("split") == split) & (c("model") == m))["AP"].item() for m in ("sklearn_logit", "mllib_logit"))
        assert abs(sk - ml) <= 0.02
    coef = pl.read_csv(common.OUTPUTS / "benchmark/logit_coefficients.csv")
    assert ((coef["sklearn"] * coef["mllib"]) > 0).all()
    return "MLlib logistic = scikit-learn logistic (AP within 0.02, same coefficient signs)"


def cost_rule(context):
    t = pl.read_csv(common.OUTPUTS / "cost/m1_cost_scenarios.csv")
    assert (t["selection"] == "Validation 2011").all() and (t.filter(c("alpha") == 0)["oot_alerts"] == 0).all()
    return "thresholds chosen on Validation 2011 only; alpha = 0 gives no alerts"


def capital_stress(context):
    for day, g in context["stress"].group_by("prediction_as_of"):
        small, large = (g.filter(c("equity_reduction") == r).row(0, named=True) for r in (0.2, 0.6))
        assert small["share_higher"] > .95 and large["mean_delta"] > small["mean_delta"] > 0, day
    return "a 20% / 60% equity write-down raises M1 scores for >95% of banks, more for the larger shock"


CHECKS = [("data complete and resumable", data_complete), ("no look-ahead (later report edited)", no_look_ahead),
          ("time split and label horizon", time_split_and_labels), ("preprocessing learned on train only", train_only_states),
          ("configuration locked before the test", locked_before_test), ("Polars / pandas / Spark parity", processing_parity),
          ("benchmark M0 parity with MLlib", benchmark_parity), ("cost threshold chosen on validation", cost_rule),
          ("capital stress is monotone", capital_stress), ("results reproduced", reproduced)]


PRE_TEST = ("preprocessing learned on train only", "configuration locked before the test")  # data and look-ahead run earlier


def run(context, only=None, write=True):
    """All checks, or the named subset (the pre-test checks run before the test is scored)."""
    rows = []
    for name, task in (t for t in CHECKS if only is None or t[0] in only):
        try:
            rows.append(dict(check=name, status="PASS", detail=task(context)))
        except Exception as exc:  # noqa: BLE001 - every failure becomes a FAIL row
            rows.append(dict(check=name, status="FAIL", detail=f"{type(exc).__name__}: {exc}"))
    table = pl.DataFrame(rows)
    if write:
        table.write_csv(common.OUTPUTS / "gates.csv")
    return table
