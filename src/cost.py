"""Part 5 · Alarm threshold from costs: data-based, per failure event.

L(t) = review cost(t) + alpha x sum of FDIC COST of failures missed in time at threshold p >= t.
- Review cost: every alert (true or false) costs review hours; a CERT alerted in the previous calendar quarter is a
  repeat review. Rate 110 USD/hour (OCC Bulletin 2011-46, 2012 prices) and 4 or 12 first-review hours (FDIC OIG
  EVAL-20-002) are cited proxies, not measured FDIC costs; repeat/first ratio is a project assumption.
- A failure counts once. It is caught in time if some alert on one of its labelled rows comes >= 90 days before the
  failure date.
- COST: FDIC estimated loss (thousands USD), latest snapshot = retrospective severity weight. Missing COST is kept
  apart from COST = 0.
- alpha is a decision parameter (0 and small values). Cole & White (2017) forbearance savings (13.3%, 37.1%) are a
  separate reference branch, not an estimate of what an alert saves. Escalation to a full exam (335 / 1,820 hours,
  FDIC OIG AUD-12-011) is a separate sensitivity branch with assumed escalation shares.
- Thresholds are absolute probabilities chosen on past out-of-sample predictions with matured labels only:
  M1 on its Validation 2011 predictions (development), then applied once to 2013Q1-2025Q2; the annual refit H1
  (appendix) for year Y on its own predictions of years <= Y-2 (labels matured before Y), from 2015 on.
- Legacy row-level penalty FP + k FN (k = 10, 50, 100) kept as a comparison.
"""

from datetime import date
from itertools import product

import common
import numpy as np
import polars as pl
from common import OUTPUTS as OUTPUT
from common import ROOT

c = pl.col
OUT = OUTPUT / "cost"
RATE = 110.0
H_NEW = (4.0, 12.0)
REPEAT = (0.25, 0.5, 1.0)
ALPHA = (0.0, 1e-5, 1e-4, 1e-3, 1e-2)
ALPHA_REF = (0.133, 0.371)
ESCALATE = dict(share=(0.01, 0.05, 0.10), hours=(335.0, 1820.0))
LEAD_DAYS = 90
GRID = np.r_[np.geomspace(1e-5, 0.9, 400), 1.01]  # 1.01 = never alert
K_LEGACY = (10, 50, 100)
KEYS = ["CERT", "prediction_as_of"]


def failure_cost():
    f = (
        pl.read_parquet(ROOT / "data/interim/failures.parquet")
        .filter(c("RESTYPE") == "FAILURE")
        .select("CERT", c("FAILDATE").str.strptime(pl.Date, "%m/%d/%Y").alias("failure_date"), "COST")
        .sort("failure_date")
        .group_by("CERT")
        .agg(c("failure_date").first(), c("COST").first())
    )
    return f


def prepared(frame, score):
    """Rows with score, previous-quarter score of the same CERT, and in-time eligibility of positive rows."""
    f = frame.select(*KEYS, "y", s=c(score)).join(failure_cost(), on="CERT", how="left")
    prev = f.select(
        "CERT",
        c("prediction_as_of").dt.offset_by("3mo").dt.month_end().alias("prediction_as_of"),
        c("s").alias("s_prev"),
    )
    f = f.join(prev, on=KEYS, how="left")
    eligible = (c("y") == 1) & ((c("failure_date") - c("prediction_as_of")).dt.total_days() >= LEAD_DAYS)
    return f.with_columns(eligible=eligible.fill_null(False), quarter=c("prediction_as_of"))


def curves(f):
    """Counts as functions of the threshold (closed form via sorted scores)."""
    s, both = f["s"].to_numpy(), np.fmin(f["s"].to_numpy(), f["s_prev"].fill_null(-1.0).to_numpy())
    alerts = len(s) - np.searchsorted(np.sort(s), GRID, side="left")
    repeats = len(both) - np.searchsorted(np.sort(both), GRID, side="left")
    ev = f.filter(c("y") == 1).group_by("CERT").agg(c("COST").first(), c("s").filter(c("eligible")).max().alias("best"))
    best = ev["best"].fill_null(-1.0).to_numpy()
    cost = ev["COST"].to_numpy()
    known = np.isfinite(cost)
    missed = best[None, :] < GRID[:, None]
    return dict(
        alerts=alerts,
        repeats=repeats,
        new=alerts - repeats,
        events=len(best),
        missed_events=missed.sum(axis=1),
        missed_cost=(missed[:, known] * cost[known]).sum(axis=1) * 1000,
        cost_missing=int((~known).sum()),
        frame=f,
    )


def loss(cv, h_new, ratio, alpha, extra=0.0):
    hours = (h_new + extra) * cv["new"] + h_new * ratio * cv["repeats"]
    return RATE * hours + alpha * cv["missed_cost"], hours


def choose(cv, h_new, ratio, alpha, extra=0.0):
    value, _ = loss(cv, h_new, ratio, alpha, extra)
    best = np.flatnonzero(value == value.min())
    return float(GRID[best[-1]])  # ties -> the higher threshold (fewer alerts)


def outcome(f, t, h_new, ratio, alpha, extra=0.0):
    """Row-wise evaluation at a fixed threshold (independent of the closed form, used to check it)."""
    alert = f["s"].to_numpy() >= t
    rep = alert & (f["s_prev"].fill_null(-1.0).to_numpy() >= t)
    g = f.with_columns(alert=pl.Series(alert), rep=pl.Series(rep))
    ev = g.filter(c("y") == 1).group_by("CERT").agg(c("COST").first(), (c("alert") & c("eligible")).any().alias("hit"))
    missed = ev.filter(~c("hit"))
    hours = (h_new + extra) * int((alert & ~rep).sum()) + h_new * ratio * int(rep.sum())
    by_q = g.group_by("quarter").agg(
        h=((c("alert") & ~c("rep")).sum() * (h_new + extra) + c("rep").sum() * h_new * ratio)
    )
    review = RATE * hours
    missed_cost = float(missed["COST"].fill_null(0).sum()) * 1000
    return dict(
        threshold=t,
        alerts=int(alert.sum()),
        new_reviews=int((alert & ~rep).sum()),
        repeat_reviews=int(rep.sum()),
        tp_rows=int((alert & (f["y"].to_numpy() == 1)).sum()),
        fp_rows=int((alert & (f["y"].to_numpy() == 0)).sum()),
        hours=hours,
        peak_quarter_hours=float(by_q["h"].max()),
        review_cost_usd=review,
        events=ev.height,
        caught_in_time=int(ev["hit"].sum()),
        missed=missed.height,
        missed_cost_usd=missed_cost,
        missed_cost_unknown=int(missed["COST"].null_count()),
        loss_usd=review + alpha * missed_cost,
    )


def scenarios():
    base = [dict(branch="main", h_new=h, ratio=r, alpha=a, extra=0.0) for h, r, a in product(H_NEW, REPEAT, ALPHA)]
    ref = [
        dict(branch="reference_cole_white", h_new=h, ratio=0.5, alpha=a, extra=0.0)
        for h, a in product(H_NEW, ALPHA_REF)
    ]
    esc = [
        dict(branch="escalation", h_new=4.0, ratio=0.5, alpha=1e-3, extra=s * hrs)
        for s, hrs in product(ESCALATE["share"], ESCALATE["hours"])
    ]
    return base + ref + esc


def main_model(dev, oot):
    """Threshold chosen on M1's Validation 2011 predictions, applied once to the test period."""
    assert dev["prediction_as_of"].max().year == 2011 and oot["prediction_as_of"].min().year == 2013
    fd, fo = prepared(dev, "M1"), prepared(oot, "M1")
    cv = curves(fd)
    rows = []
    for sc in scenarios():
        t = choose(cv, sc["h_new"], sc["ratio"], sc["alpha"], sc["extra"])
        dev_out = outcome(fd, t, sc["h_new"], sc["ratio"], sc["alpha"], sc["extra"])
        closed, _ = loss(cv, sc["h_new"], sc["ratio"], sc["alpha"], sc["extra"])
        assert abs(closed[np.searchsorted(GRID, t)] - dev_out["loss_usd"]) <= 1e-6 * max(1, dev_out["loss_usd"])
        test = outcome(fo, t, sc["h_new"], sc["ratio"], sc["alpha"], sc["extra"])
        none = outcome(fo, GRID[-1], sc["h_new"], sc["ratio"], sc["alpha"], sc["extra"])
        rows.append(
            dict(
                model="M1",
                **sc,
                selection="Validation 2011",
                dev_loss_usd=dev_out["loss_usd"],
                **{f"oot_{k}": v for k, v in test.items()},
                oot_no_alert_loss_usd=none["loss_usd"],
            )
        )
    return pl.DataFrame(rows, infer_schema_length=None), fd, fo, cv


def annual_refit(pred):
    """H1 (appendix): threshold for year Y chosen on H1's own predictions of years <= Y-2."""
    full = prepared(pred, "H1")
    rows = []
    for sc in scenarios():
        parts = []
        for year in range(2015, 2026):
            past = full.filter(c("prediction_as_of").dt.year() <= year - 2)  # labels matured before year
            t = choose(curves(past), sc["h_new"], sc["ratio"], sc["alpha"], sc["extra"])
            parts.append(full.filter(c("prediction_as_of").dt.year() == year).with_columns(t=pl.lit(t)))
        g = pl.concat(parts)
        alert = g["s"].to_numpy() >= g["t"].to_numpy()
        g = g.with_columns(s=pl.Series(np.where(alert, 1.0, 0.0)), s_prev=pl.lit(None, pl.Float64))
        # s_prev must use the previous quarter's decision under that quarter's own threshold
        prev = g.select(
            "CERT",
            c("prediction_as_of").dt.offset_by("3mo").dt.month_end().alias("prediction_as_of"),
            c("s").alias("prev_alert"),
        )
        g = g.drop("s_prev").join(prev, on=KEYS, how="left").rename({"prev_alert": "s_prev"})
        out = outcome(g, 0.5, sc["h_new"], sc["ratio"], sc["alpha"], sc["extra"])
        out.pop("threshold")
        thresholds = g.group_by(c("prediction_as_of").dt.year().alias("y")).agg(c("t").first()).sort("y")["t"]
        rows.append(
            dict(
                model="H1",
                **sc,
                selection="own predictions of years <= Y-2",
                thresholds_2015_2025=",".join(f"{v:.4g}" for v in thresholds),
                **{f"oot_{k}": v for k, v in out.items()},
            )
        )
    return pl.DataFrame(rows, infer_schema_length=None)


def legacy(fd, fo):
    rows = []
    for k in K_LEGACY:
        s, y = fd["s"].to_numpy(), fd["y"].to_numpy()
        fp = np.array([((s >= t) & (y == 0)).sum() for t in GRID])
        fn = np.array([((s < t) & (y == 1)).sum() for t in GRID])
        t = float(GRID[np.flatnonzero((fp + k * fn) == (fp + k * fn).min())[-1]])
        so, yo = fo["s"].to_numpy(), fo["y"].to_numpy()
        rows.append(
            dict(
                model="M1",
                k=k,
                threshold=t,
                bayes_threshold=1 / (1 + k),
                oot_fp_rows=int(((so >= t) & (yo == 0)).sum()),
                oot_fn_rows=int(((so < t) & (yo == 1)).sum()),
                oot_penalty=int(((so >= t) & (yo == 0)).sum() + k * ((so < t) & (yo == 1)).sum()),
            )
        )
    return pl.DataFrame(rows)


def data_facts(fd, fo):
    rows = []
    for name, f in (("Validation 2011", fd), ("OOT 2013-2025Q2", fo)):
        ev = (
            f.filter(c("y") == 1).group_by("CERT").agg(c("COST").first(), c("eligible").any().alias("in_time_possible"))
        )
        rows.append(
            dict(
                split=name,
                rows=f.height,
                positive_rows=int(f["y"].sum()),
                events=ev.height,
                events_with_cost=int(ev["COST"].is_not_null().sum()),
                cost_zero=int((ev["COST"] == 0).sum()),
                median_cost_musd=float(ev["COST"].median()) / 1000,
                total_cost_musd=float(ev["COST"].sum()) / 1000,
                events_catchable_90d=int(ev["in_time_possible"].sum()),
            )
        )
    return pl.DataFrame(rows)


def run(dev, oot):
    OUT.mkdir(parents=True, exist_ok=True)
    self_test()
    table, fd, fo, _ = main_model(dev, oot)
    table.write_csv(OUT / "m1_cost_scenarios.csv", float_precision=6)
    legacy(fd, fo).write_csv(OUT / "legacy_row_penalty.csv", float_precision=6)
    facts = data_facts(fd, fo)
    facts.write_csv(OUT / "cost_data_facts.csv", float_precision=6)
    common.write_json(
        OUT / "receipt.json",
        dict(
            rate_usd_hour=RATE,
            h_new=H_NEW,
            repeat_ratio=REPEAT,
            alpha=ALPHA,
            alpha_reference=ALPHA_REF,
            escalation=ESCALATE,
            lead_days=LEAD_DAYS,
            grid_points=len(GRID),
            cost_snapshot="FDIC failures table downloaded 2026-11-06 (retrospective severity weight)",
        ),
    )
    return facts, table.filter((c("branch") == "main") & (c("h_new") == 4) & (c("ratio") == 0.5)).select(
            "alpha",
            "oot_threshold",
            "oot_alerts",
            "oot_caught_in_time",
            "oot_missed",
            "oot_review_cost_usd",
            "oot_missed_cost_usd",
            "oot_loss_usd",
            "oot_no_alert_loss_usd",
        )


def self_test():
    f = pl.DataFrame(
        {
            "CERT": [1, 1, 2, 2],
            "prediction_as_of": [date(2011, 3, 31), date(2011, 6, 30)] * 2,
            "y": [0, 1, 0, 0],
            "s": [0.2, 0.6, 0.9, 0.1],
        }
    )
    f = f.with_columns(
        failure_date=pl.when(c("CERT") == 1).then(pl.date(2012, 1, 31)),
        COST=pl.lit(100.0),
        s_prev=pl.Series([None, 0.2, None, 0.9]),
        eligible=pl.Series([False, True, False, False]),
        quarter=c("prediction_as_of"),
    )
    out = outcome(f, 0.5, 4.0, 0.5, 1e-3)
    # alerts: (1, Q2) new and (2, Q1) new; (2, Q2) not alerted; event CERT 1 caught.
    assert out["alerts"] == 2 and out["new_reviews"] == 2 and out["caught_in_time"] == 1 and out["missed"] == 0
    assert out["review_cost_usd"] == RATE * 8 and out["loss_usd"] == RATE * 8
    miss = outcome(f, 0.7, 4.0, 0.5, 1e-3)
    assert miss["missed"] == 1 and miss["missed_cost_usd"] == 100_000 and miss["loss_usd"] == RATE * 4 + 100.0



def thresholds(dev):
    """Threshold of every cost scenario, chosen on M1's Validation 2011 predictions only (locked before the test)."""
    cv = curves(prepared(dev, "M1"))
    return {"|".join(str(sc[k]) for k in ("branch", "h_new", "ratio", "alpha", "extra")):
            choose(cv, sc["h_new"], sc["ratio"], sc["alpha"], sc["extra"]) for sc in scenarios()}
