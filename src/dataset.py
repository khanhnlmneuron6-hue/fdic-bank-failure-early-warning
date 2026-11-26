"""Part 4 · Model rows and labels, built the same way for training, validation and test.

Features come from the panel plus same-bank history (lags, four-quarter changes, volatility, EWMA, deposit growth)
and same-quarter peer percentiles; only reports up to the forecast date are read. Label: failure within the four
quarters after the forecast date. A negative needs the bank still reporting at the end of that horizon; rows whose
outcome cannot be observed by the cutoff stay unlabelled and are dropped.
"""
from datetime import date

import polars as pl

from accounting import ALLOWED_CLASSES, build_eff_inputs, cohort_keys, flow_fill_inputs, label_rows, quarterly_reports
from features import deposit_and_ewma_inputs, wide_panel
import panel as P

c = pl.col
KEYS = ["CERT", "prediction_as_of"]
HISTORY_START = date(1997, 3, 31)  # long enough for eight-quarter EWMA and year-on-year changes at 2002Q2


def previous_quarter_end(day):
    y, q = (day.year, (day.month - 1) // 3) if day.month > 3 else (day.year - 1, 4)
    return P.quarter_end(y, q)


def model_rows(clean, raw):
    """Panel rows joined with history-based features. `raw` must end at the last report usable for `clean`."""
    quarterly = quarterly_reports(raw)
    reports, eff = build_eff_inputs(quarterly)
    rows, fills = flow_fill_inputs(clean, reports, eff)
    wide, _, _ = wide_panel(rows, quarterly)
    extra, lags = deposit_and_ewma_inputs(reports, eff, rows.select(cohort_keys))
    rows = rows.join(wide, on=cohort_keys, how="left", validate="1:1", maintain_order="left")
    rows = rows.join(extra, on=cohort_keys, how="left", validate="1:1", maintain_order="left")
    assert rows.height == clean.height
    return rows, eff, fills, lags


def label(rows, outcome_end):
    """Failure labels with outcomes up to `outcome_end`; follow-up reports only confirm the bank was observed."""
    outcomes = (pl.scan_parquet(P.INTERIM / "failures.parquet")
                .select("CERT", "NAME", "RESTYPE", c("FAILDATE").str.strptime(pl.Date, "%m/%d/%Y").alias("event_day"))
                .filter(c("CERT").is_not_null() & (c("event_day") <= outcome_end)).collect())
    failure = outcomes.filter(c("RESTYPE") == "FAILURE").sort("event_day").unique("CERT", keep="first")
    assistance = outcomes.filter(c("RESTYPE") == "ASSISTANCE").select("CERT", c("event_day").alias("assistance_exit"))
    follow = P.read_reports(rows["report_period_end"].min(), previous_quarter_end(outcome_end))
    observed = follow.filter(c("BKCLASS").is_in(ALLOWED_CLASSES)).select(
        "CERT", c("prediction_as_of").alias("maturity"), pl.lit(True).alias("observed_horizon"))
    out = label_rows(rows, observed, failure.select("CERT", c("event_day").alias("failure_date")), assistance,
                     outcome_end).sort("prediction_as_of", "CERT")
    return out.join(failure.select("CERT", c("NAME").alias("failure_name")), on="CERT", how="left",
                    validate="m:1", maintain_order="left")


def split(clean, first, last, outcome_end, labelled_only=True):
    """Labelled model rows for forecast dates in [first, last]; reports end one quarter before `last`."""
    rows = clean.filter(c("prediction_as_of").is_between(first, last))
    raw = P.read_reports(HISTORY_START, previous_quarter_end(last))
    built, eff, fills, lags = model_rows(rows, raw)
    labeled = label(built, outcome_end)
    assert labeled.select(KEYS).equals(built.sort("prediction_as_of", "CERT").select(KEYS))
    return (labeled.filter(c("y").is_not_null()) if labelled_only else labeled), eff, fills, lags


def development(clean, labelled_only=True):
    """Train (forecasts 2002Q2–2009Q4, outcomes to 2010-12-31) and Validation 2011 (outcomes to 2012-12-31).
    Features read reports up to 2011Q3 only. `labelled_only=False` keeps validation rows without an observed outcome
    (for the quarterly alert budgets); models, weights and thresholds are chosen on labelled rows."""
    rows = clean.filter(c("prediction_as_of").is_between(P.FIRST_FORECAST, P.VAL_END))
    built, eff, fills, lags = model_rows(rows, P.read_reports(HISTORY_START, date(2011, 9, 30)))
    validation = label(built.filter(c("prediction_as_of") >= P.VAL_START), date(2012, 12, 31))
    validation = validation.filter(c("y").is_not_null()) if labelled_only else validation
    train = label(built.filter(c("prediction_as_of") <= P.TRAIN_END), date(2010, 12, 31)).filter(c("y").is_not_null())
    assert train["maturity"].max() <= date(2010, 12, 31) < validation["prediction_as_of"].min()
    return train, validation, eff, fills, lags


def test_rows(clean):
    """Test forecasts 2013Q1–2025Q2: reports up to 2025Q1, outcomes up to 2026-06-30. Rows whose outcome is not
    observed stay in (y missing): the quarterly alert budget is drawn before outcomes are known."""
    return split(clean, P.TEST_START, P.LAST_FORECAST, P.DATA_END, labelled_only=False)


def all_rows(clean):
    """Every forecast 2002Q2–2025Q2, labelled or not, outcomes to 2026-06-30 (refits keep matured labels only)."""
    return split(clean, P.FIRST_FORECAST, P.LAST_FORECAST, P.DATA_END, labelled_only=False)
