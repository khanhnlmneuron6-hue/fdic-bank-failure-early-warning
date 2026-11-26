"""Part 2 · Point-in-time bank-quarter panel, forecast quarters 2002Q2–2025Q2, built in one pass.

A report for quarter r is used for the forecast at the end of quarter r + 1 (filing lag). Year-to-date income is
turned into quarterly flows; banks are kept only while they are insured, have not failed and have not left the panel
before the forecast date. Every rule that learns from data (the efficiency-ratio cap and the nearest-neighbour
estimates of missing source fields) uses training rows only: forecast dates 2002Q2–2009Q4.
"""
from calendar import monthrange
from datetime import date
from pathlib import Path

import polars as pl

from accounting import ALLOWED_CLASSES, build_eff_inputs, clean_features, cohort_keys, fields, fit_eff_cap, quarterly_reports

c = pl.col
ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data/interim"
SUPPLEMENT_DIR = ROOT / "data/supplement/financials"
PANEL = ROOT / "data/processed/panel.parquet"
SUPPLEMENT = ["EQUPGR", "NOIJQ"]  # the two supplementary fields that feed features
RAW_FIELDS = [*fields, "STNAME", "DEPDOM", "DEPUNINS", *SUPPLEMENT]
FIRST_FORECAST, TRAIN_END = date(2002, 6, 30), date(2009, 12, 31)
VAL_START, VAL_END, TEST_START, LAST_FORECAST = date(2011, 3, 31), date(2011, 12, 31), date(2013, 3, 31), date(2025, 6, 30)
DATA_END = date(2026, 6, 30)


def quarter_end(y, q):
    return date(y, 3 * q, monthrange(y, 3 * q)[1])


def financial_files(first, last):
    return [INTERIM / f"financials/REPDTE={d:%Y%m%d}.parquet" for y in range(first.year, last.year + 1)
            for q in range(1, 5) if first <= (d := quarter_end(y, q)) <= last]


def report_dates(frame):
    return frame.with_columns(report_period_end=c("REPDTE").str.strptime(pl.Date, "%Y%m%d")).with_columns(
        qi=c("report_period_end").dt.year() * 4 + c("report_period_end").dt.quarter().cast(pl.Int32) - 1,
        prediction_as_of=c("report_period_end").dt.offset_by("3mo").dt.month_end())


def read_reports(first, last):
    """Call Reports with report dates in [first, last], main and supplementary fields joined 1:1."""
    files = financial_files(first, last)
    extras = [SUPPLEMENT_DIR / (p.stem + "_extra.parquet") for p in files]
    return (pl.scan_parquet(files, hive_partitioning=False).select([n for n in RAW_FIELDS if n not in SUPPLEMENT])
            .join(pl.scan_parquet(extras, hive_partitioning=False).select("CERT", "REPDTE", *SUPPLEMENT),
                  on=["CERT", "REPDTE"], how="left", validate="1:1").pipe(report_dates).collect().sort("CERT", "qi"))


def build_events(fail: pl.DataFrame, data_end: date) -> pl.DataFrame:
    """One row per Failures record with a CERT and FAILDATE <= data_end. Audit table, not a label."""
    ev = (fail.filter(pl.col("CERT").is_not_null())
              .with_columns(fd=pl.col("FAILDATE").str.strptime(pl.Date, "%m/%d/%Y"))
              .filter(pl.col("fd") <= data_end)
              .with_columns(event_class=pl.when(pl.col("RESTYPE") == "FAILURE").then(pl.lit("failure"))
                                          .when(pl.col("RESTYPE") == "ASSISTANCE").then(pl.lit("assistance"))
                                          .otherwise(pl.lit("unclassified")))
              .sort("CERT", "fd"))
    ev = ev.with_columns(seq_in_class=pl.col("fd").rank("ordinal").over("CERT", "event_class").cast(pl.Int32))
    # label event = first FAILURE of a CERT: FAILDATE = date it ceased to be a privately held going concern
    # (FDIC dictionary); a later FAILURE record of the same CERT (FSLIC management takeover, later RTC resolution)
    # is kept for audit but does not create a second failure.
    ev = ev.with_columns(label_event=(pl.col("event_class") == "failure") & (pl.col("seq_in_class") == 1))
    return ev.select("CERT", "NAME", "fd", "RESTYPE", "RESTYPE1", "SAVR", "event_class", "seq_in_class", "label_event")

def build_exits(keys: pl.DataFrame, ev: pl.DataFrame, inst: pl.DataFrame, data_end: date) -> pl.DataFrame:
    """One row per CERT in Financials: last report and the evidence for why reporting stopped."""
    life = keys.group_by("CERT").agg(first_rd=pl.col("rd").min(), last_rd=pl.col("rd").max(), n_reports=pl.len())
    ff = ev.filter(pl.col("label_event")).select("CERT", first_failure=pl.col("fd"))
    asst = ev.filter(pl.col("event_class") == "assistance").select("CERT", "fd")
    a_after = (life.select("CERT", "last_rd").join(asst, on="CERT")
                   .filter(pl.col("fd") > pl.col("last_rd")).group_by("CERT").agg(assist_exit_date=pl.col("fd").min()))
    ins = inst.select("CERT", "ACTIVE", "CHANGEC1",
                      end=pl.col("ENDEFYMD").str.strptime(pl.Date, "%m/%d/%Y", strict=False),
                      ult=pl.col("ULTCERT").cast(pl.Int64, strict=False))
    x = (life.join(ff, on="CERT", how="left").join(a_after, on="CERT", how="left").join(ins, on="CERT", how="left")
             .with_columns(end=pl.when(pl.col("end").dt.year() < 2100).then(pl.col("end"))))
    stopped = pl.col("last_rd") < data_end
    x = x.with_columns(
        exit_class=pl.when(~stopped).then(pl.lit("none_observed"))
          .when(pl.col("first_failure").is_not_null()).then(pl.lit("failure"))
          .when(pl.col("assist_exit_date").is_not_null()).then(pl.lit("assistance_exit"))
          .when((pl.col("ACTIVE") == 0) & pl.col("ult").is_not_null() & (pl.col("ult") != pl.col("CERT"))
                & pl.col("end").is_not_null() & (pl.col("end") > pl.col("last_rd"))).then(pl.lit("merger_or_acquisition"))
          .when((pl.col("ACTIVE") == 0) & (pl.col("ult") == pl.col("CERT"))
                & pl.col("end").is_not_null() & (pl.col("end") > pl.col("last_rd"))).then(pl.lit("closure_unverified"))
          .otherwise(pl.lit("exit_unknown")))
    x = x.with_columns(exit_date=pl.when(pl.col("exit_class") == "failure").then(pl.col("first_failure"))
                                   .when(pl.col("exit_class") == "assistance_exit").then(pl.col("assist_exit_date"))
                                   .when(pl.col("exit_class").is_in(["merger_or_acquisition", "closure_unverified"])).then(pl.col("end")))
    return x


def window_of(day):
    return (pl.when(day < FIRST_FORECAST).then(pl.lit("history")).when(day <= TRAIN_END).then(pl.lit("train"))
            .when(day < VAL_START).then(pl.lit("gap_2010")).when(day <= VAL_END).then(pl.lit("validation"))
            .when(day < TEST_START).then(pl.lit("gap_2012")).otherwise(pl.lit("test")))


def exit_table():
    """Why each Financials CERT stopped reporting, from its whole reporting life (all 170 quarters). A forecast row
    is dropped only when its exit or failure date is on or before the forecast date, i.e. already known that day."""
    life = (pl.scan_parquet(financial_files(date(1984, 3, 31), quarter_end(2026, 2)), hive_partitioning=False)
            .select("CERT", rd=c("REPDTE").str.strptime(pl.Date, "%Y%m%d")).collect())
    failures, institutions = (pl.read_parquet(INTERIM / f"{n}.parquet") for n in ("failures", "institutions"))
    return build_exits(life, build_events(failures, DATA_END), institutions, DATA_END)


def build(raw=None, write=True):
    """Clean panel (written to data/processed/panel.parquet). Returns the panel, the efficiency cap and the number
    of nearest-neighbour estimates. `raw` can be an edited copy of the reports (used by the look-ahead gate)."""
    # Four quarters of history before the first forecast feed trailing sums and lags.
    raw = read_reports(date(2001, 3, 31), quarter_end(2025, 1)) if raw is None else raw
    exits = exit_table()
    panel = quarterly_reports(raw).join(exits.select("CERT", "first_failure", "exit_date"), on="CERT", how="left", validate="m:1")
    eligible = (c("BKCLASS").is_in(ALLOWED_CLASSES)
                & (c("first_failure").is_null() | (c("first_failure") > c("prediction_as_of")))
                & (c("exit_date").is_null() | (c("exit_date") > c("prediction_as_of"))))
    panel = panel.with_columns(eligible=eligible.fill_null(False), window=window_of(c("prediction_as_of")))
    panel = panel.filter(c("prediction_as_of") <= LAST_FORECAST)
    panel, eff = build_eff_inputs(panel)
    train_keys = panel.filter(c("eligible") & (c("window") == "train")).select(cohort_keys)
    cap = fit_eff_cap(eff.join(train_keys, on=cohort_keys, how="semi")["eff_reference"].drop_nulls())
    clean, estimates = clean_features(panel, eff, cap)
    assert clean["prediction_as_of"].min() == FIRST_FORECAST and (clean["prediction_as_of"].max() == LAST_FORECAST or not write)
    assert clean.select(cohort_keys).is_unique().all()
    if write:
        PANEL.parent.mkdir(parents=True, exist_ok=True)
        clean.write_parquet(PANEL)
    return clean, cap, estimates
