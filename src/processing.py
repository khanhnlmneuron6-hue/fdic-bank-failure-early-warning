"""Part 3 (Scalable Processing): the same core transformations in Polars (lazy), pandas and PySpark.

Steps, identical in every engine, on the full 1984Q1-2026Q2 panel:
1. report date, calendar quarter index qi, prediction date = report end + 1 quarter (filing lag);
2. quarterly net income from year-to-date NETINC: Q1 as reported, later quarters minus the exact previous quarter of
   the same year (null if that report is missing);
3. exact-calendar-quarter lag join (qi - 4) for asset growth;
4. ratios (equity, noncurrent loans, reserves, annualised quarterly ROA);
5. label: FDIC FAILURE in (prediction date, prediction date + 1 year]; mergers/assistance are not failures;
6. quarterly aggregate (banks, failures ahead, mean equity ratio).
Outputs: timings, parity tables, Polars/Spark plans, scaling table. Nothing here feeds a model.
"""

from datetime import date
import os
import platform
import statistics
import time

import numpy as np
import pandas as pd
import polars as pl

import common
from common import OUTPUTS as OUTPUT, ROOT

c = pl.col
SOURCE = ROOT / "data/interim/financials"
FAILURES = ROOT / "data/interim/failures.parquet"
OUT = OUTPUT / "processing"
COLS = ["CERT", "REPDTE", "ASSET", "EQ", "NETINC", "LNLSGR", "NCLNLS", "LNATRES"]
ROW_OUT = [
    "CERT",
    "report_period_end",
    "netinc_q",
    "asset_growth_yoy",
    "eq_assets",
    "noncurrent_loans",
    "reserve_loans",
    "roa_q",
    "y",
]
AGG_OUT = ["report_period_end", "banks", "failures_ahead", "mean_eq_assets"]
RUNS = 3
JAVA = "/opt/homebrew/opt/openjdk/libexec/openjdk.jdk/Contents/Home"  # Homebrew OpenJDK 26 (no install needed)


def files():
    found = sorted(SOURCE.glob("REPDTE=*.parquet"))
    assert len(found) == 170
    return found


# ------------------------------------------------------------------ Polars (lazy)


def polars_rows(fin, fail):
    d = c("report_period_end")
    base = (
        fin.select(COLS)
        .with_columns(report_period_end=c("REPDTE").str.strptime(pl.Date, "%Y%m%d"))
        .with_columns(
            qi=d.dt.year().cast(pl.Int32) * 4 + d.dt.quarter().cast(pl.Int32) - 1,
            prediction_as_of=d.dt.offset_by("3mo").dt.month_end(),
        )
    )
    prev = base.select(
        "CERT",
        (c("qi") + 1).alias("qi"),
        c("NETINC").alias("netinc_prev"),
        c("report_period_end").dt.year().alias("prev_year"),
    )
    lag4 = base.select("CERT", (c("qi") + 4).alias("qi"), c("ASSET").alias("asset_lag4"))
    failed = (
        fail.filter(c("RESTYPE") == "FAILURE")
        .select("CERT", c("FAILDATE").str.strptime(pl.Date, "%m/%d/%Y").alias("failure_date"))
        .group_by("CERT")
        .agg(c("failure_date").min())
    )
    pos = lambda num, den: pl.when(c(den) > 0).then(100 * c(num) / c(den))  # noqa: E731
    p = c("prediction_as_of")
    return (
        base.join(prev, on=["CERT", "qi"], how="left")
        .join(lag4, on=["CERT", "qi"], how="left")
        .join(failed, on="CERT", how="left")
        .with_columns(
            netinc_q=pl.when(d.dt.quarter() == 1)
            .then(c("NETINC"))
            .when(c("prev_year") == d.dt.year())
            .then(c("NETINC") - c("netinc_prev"))
        )
        .with_columns(
            eq_assets=pos("EQ", "ASSET"),
            noncurrent_loans=pos("NCLNLS", "LNLSGR"),
            reserve_loans=pos("LNATRES", "LNLSGR"),
            roa_q=pl.when(c("ASSET") > 0).then(400 * c("netinc_q") / c("ASSET")),
            asset_growth_yoy=pl.when((c("ASSET") > 0) & (c("asset_lag4") > 0)).then(
                100 * (c("ASSET") / c("asset_lag4") - 1)
            ),
            y=((c("failure_date") > p) & (c("failure_date") <= p.dt.offset_by("1y").dt.month_end()))
            .fill_null(False)
            .cast(pl.Int8),
        )
        .select(ROW_OUT)
    )


def polars_agg(rows):
    return (
        rows.group_by("report_period_end")
        .agg(banks=pl.len(), failures_ahead=c("y").sum().cast(pl.Int64), mean_eq_assets=c("eq_assets").mean())
        .sort("report_period_end")
    )


def polars_lazy():
    return polars_rows(pl.scan_parquet(files()), pl.scan_parquet(FAILURES))


# ------------------------------------------------------------------ pandas


def pandas_rows(fin, fail):
    fin = fin[COLS].copy()
    d = pd.to_datetime(fin["REPDTE"], format="%Y%m%d")
    fin["report_period_end"] = d
    fin["qi"] = d.dt.year * 4 + d.dt.quarter - 1
    fin["prediction_as_of"] = d + pd.offsets.MonthEnd(3)
    prev = (
        fin[["CERT", "qi", "NETINC"]]
        .assign(qi=fin["qi"] + 1, prev_year=d.dt.year)
        .rename(columns={"NETINC": "netinc_prev"})
    )
    lag4 = fin[["CERT", "qi", "ASSET"]].assign(qi=fin["qi"] + 4).rename(columns={"ASSET": "asset_lag4"})
    failed = (
        fail[fail["RESTYPE"] == "FAILURE"]
        .assign(failure_date=pd.to_datetime(fail["FAILDATE"], format="%m/%d/%Y"))
        .groupby("CERT", as_index=False)["failure_date"]
        .min()
    )
    f = (
        fin.merge(prev, on=["CERT", "qi"], how="left")
        .merge(lag4, on=["CERT", "qi"], how="left")
        .merge(failed, on="CERT", how="left")
    )
    year, q1 = f["report_period_end"].dt.year, f["report_period_end"].dt.quarter == 1
    f["netinc_q"] = np.where(q1, f["NETINC"], np.where(f["prev_year"] == year, f["NETINC"] - f["netinc_prev"], np.nan))
    ratio = lambda num, den: np.where(f[den] > 0, 100 * f[num] / f[den].where(f[den] > 0), np.nan)  # noqa: E731
    f["eq_assets"], f["noncurrent_loans"], f["reserve_loans"] = (
        ratio("EQ", "ASSET"),
        ratio("NCLNLS", "LNLSGR"),
        ratio("LNATRES", "LNLSGR"),
    )
    f["roa_q"] = np.where(f["ASSET"] > 0, 400 * f["netinc_q"] / f["ASSET"].where(f["ASSET"] > 0), np.nan)
    ok = (f["ASSET"] > 0) & (f["asset_lag4"] > 0)
    f["asset_growth_yoy"] = np.where(ok, 100 * (f["ASSET"] / f["asset_lag4"].where(ok) - 1), np.nan)
    horizon = f["prediction_as_of"] + pd.DateOffset(years=1) + pd.offsets.MonthEnd(0)
    f["y"] = ((f["failure_date"] > f["prediction_as_of"]) & (f["failure_date"] <= horizon)).astype("int8")
    return f[ROW_OUT]


def pandas_agg(rows):
    out = rows.groupby("report_period_end", as_index=False).agg(
        banks=("CERT", "size"), failures_ahead=("y", "sum"), mean_eq_assets=("eq_assets", "mean")
    )
    return out.sort_values("report_period_end").reset_index(drop=True)


def pandas_pipeline():
    fin = pd.read_parquet([str(f) for f in files()], columns=COLS)
    return pandas_agg(pandas_rows(fin, pd.read_parquet(FAILURES, columns=["CERT", "RESTYPE", "FAILDATE"])))


# ------------------------------------------------------------------ PySpark


def spark_session():
    os.environ.setdefault("JAVA_HOME", JAVA)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.master("local[*]")
        .appName("bft65b-part3")
        .config("spark.driver.memory", "6g")
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def spark_rows(spark):
    from pyspark.sql import functions as F

    fin = spark.read.parquet(*[str(f) for f in files()]).select(*COLS)
    d = F.to_date("REPDTE", "yyyyMMdd")
    base = (
        fin.withColumn("report_period_end", d)
        .withColumn("qi", F.year(d) * 4 + F.quarter(d) - 1)
        .withColumn("prediction_as_of", F.last_day(F.add_months(d, 3)))
    )
    prev = base.select(
        "CERT",
        (F.col("qi") + 1).alias("qi"),
        F.col("NETINC").alias("netinc_prev"),
        F.year("report_period_end").alias("prev_year"),
    )
    lag4 = base.select("CERT", (F.col("qi") + 4).alias("qi"), F.col("ASSET").alias("asset_lag4"))
    failed = (
        spark.read.parquet(str(FAILURES))
        .where(F.col("RESTYPE") == "FAILURE")
        .select("CERT", F.to_date("FAILDATE", "M/d/yyyy").alias("failure_date"))
        .groupBy("CERT")
        .agg(F.min("failure_date").alias("failure_date"))
    )
    pos = lambda num, den: F.when(F.col(den) > 0, 100 * F.col(num) / F.col(den))  # noqa: E731
    p, fd = F.col("prediction_as_of"), F.col("failure_date")
    return (
        base.join(prev, ["CERT", "qi"], "left")
        .join(lag4, ["CERT", "qi"], "left")
        .join(failed, "CERT", "left")
        .withColumn(
            "netinc_q",
            F.when(F.quarter("report_period_end") == 1, F.col("NETINC")).when(
                F.col("prev_year") == F.year("report_period_end"), F.col("NETINC") - F.col("netinc_prev")
            ),
        )
        .withColumn("eq_assets", pos("EQ", "ASSET"))
        .withColumn("noncurrent_loans", pos("NCLNLS", "LNLSGR"))
        .withColumn("reserve_loans", pos("LNATRES", "LNLSGR"))
        .withColumn("roa_q", F.when(F.col("ASSET") > 0, 400 * F.col("netinc_q") / F.col("ASSET")))
        .withColumn(
            "asset_growth_yoy",
            F.when((F.col("ASSET") > 0) & (F.col("asset_lag4") > 0), 100 * (F.col("ASSET") / F.col("asset_lag4") - 1)),
        )
        .withColumn(
            "y",
            F.coalesce(((fd > p) & (fd <= F.last_day(F.add_months(p, 12)))).cast("tinyint"), F.lit(0).cast("tinyint")),
        )
        .select(*ROW_OUT)
    )


def spark_agg(rows):
    from pyspark.sql import functions as F

    return (
        rows.groupBy("report_period_end")
        .agg(
            F.count(F.lit(1)).alias("banks"),
            F.sum("y").cast("long").alias("failures_ahead"),
            F.avg("eq_assets").alias("mean_eq_assets"),
        )
        .orderBy("report_period_end")
    )


# ------------------------------------------------------------------ checks


def timed(fn, runs=RUNS):
    seconds = []
    for _ in range(runs):
        start = time.perf_counter()
        out = fn()
        seconds.append(time.perf_counter() - start)
    return statistics.median(seconds), min(seconds), out


def to_polars(frame):
    out = pl.from_pandas(frame) if isinstance(frame, pd.DataFrame) else frame
    return out.with_columns(c("report_period_end").cast(pl.Date)).sort(
        [k for k in ("report_period_end", "CERT") if k in out.columns]
    )


def parity(name, left, right, keys):
    a, b = to_polars(left), to_polars(right)
    assert a.height == b.height, (name, a.height, b.height)
    assert a.select(keys).equals(b.select(keys)), f"{name}: keys differ"
    rows = []
    for col in a.columns:
        if col in keys:
            continue
        x, y = a[col].cast(pl.Float64).to_numpy(), b[col].cast(pl.Float64).to_numpy()
        same_null = bool((np.isnan(x) == np.isnan(y)).all())
        diff = float(np.nanmax(np.abs(x - y))) if np.isfinite(x).any() else 0.0
        ok = same_null and np.allclose(x, y, rtol=1e-12, atol=1e-9, equal_nan=True)
        rows.append(
            dict(comparison=name, column=col, rows=a.height, nulls_match=same_null, max_abs_diff=diff, match=ok)
        )
        assert ok, (name, col, diff)
    return rows


def replicate(fin, fail, k):
    """k copies of the panel with disjoint CERTs, to measure how each engine scales with rows."""
    shift = int(fin["CERT"].max()) + 1
    fins = [fin.with_columns(c("CERT") + i * shift) for i in range(k)]
    fails = [fail.with_columns(c("CERT") + i * shift) for i in range(k)]
    return pl.concat(fins), pl.concat(fails)


CHILD = """import resource, sys
sys.path.insert(0, sys.argv[3])
import pandas as pd, polars as pl
import processing as p
engine, k = sys.argv[1], int(sys.argv[2])
fail = pl.read_parquet(p.FAILURES, columns=["CERT", "RESTYPE", "FAILDATE"])
if engine == "polars_scan":
    p.polars_agg(p.polars_lazy()).collect()
else:
    fin, fail = p.replicate(pl.read_parquet(p.files(), columns=p.COLS), fail, k)
    if engine == "polars":
        p.polars_agg(p.polars_rows(fin.lazy(), fail.lazy())).collect()
    else:
        p.pandas_agg(p.pandas_rows(fin.to_pandas(), fail.to_pandas()))
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
"""


def peak_memory():
    """Peak resident memory (MB) of the core chain, each run in a fresh Python process so the OS maximum is its own."""
    import subprocess
    import sys
    unit = 2**20 if sys.platform == "darwin" else 2**10  # ru_maxrss is bytes on macOS, KiB on Linux
    rows = []
    for engine, k in (("polars_scan", 1), ("polars", 1), ("pandas", 1), ("polars", 4), ("pandas", 4)):
        out = subprocess.run([sys.executable, "-c", CHILD, engine, str(k), str(ROOT / "src")], capture_output=True, text=True, check=True)
        rows.append(dict(engine=engine, copies=k, rows=1_682_616 * k, peak_rss_mb=int(out.stdout.split()[-1]) / unit))
    table = pl.DataFrame(rows)
    table.write_csv(OUT / "memory.csv", float_precision=1)
    return table


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    fail_pl = pl.read_parquet(FAILURES, columns=["CERT", "RESTYPE", "FAILDATE"])
    timings = []

    pol_s, pol_min, pol_agg = timed(lambda: polars_agg(polars_lazy()).collect())
    timings.append(
        dict(
            engine="Polars lazy (scan_parquet)",
            task="end-to-end quarterly table",
            median_s=pol_s,
            min_s=pol_min,
            rows_in=1_682_616,
        )
    )
    pan_s, pan_min, pan_agg = timed(pandas_pipeline)
    timings.append(
        dict(engine="pandas", task="end-to-end quarterly table", median_s=pan_s, min_s=pan_min, rows_in=1_682_616)
    )
    pol_rows = polars_lazy().collect()
    pan_rows = pandas_rows(pd.read_parquet([str(f) for f in files()], columns=COLS), fail_pl.to_pandas())
    checks = parity("polars_vs_pandas_rows", pol_rows, pan_rows, ["CERT", "report_period_end"])
    checks += parity("polars_vs_pandas_quarterly", pol_agg, pan_agg, ["report_period_end"])

    for optimized in (True, False):
        plan = polars_agg(polars_lazy()).explain(optimized=optimized).replace(str(ROOT), "<DATA_ROOT>")
        (OUT / f"polars_plan_{'optimized' if optimized else 'unoptimized'}.txt").write_text(plan)

    spark = spark_session()
    try:
        rows_sp = spark_rows(spark)
        agg_sp = spark_agg(rows_sp)
        agg_sp.collect()  # warm-up: JVM start, file listing, code generation
        # Each timed run plans a fresh query: re-running one DataFrame would reuse its shuffle files.
        sp_s, sp_min, sp_agg = timed(lambda: spark_agg(spark_rows(spark)).toPandas())
        timings.append(
            dict(
                engine=f"PySpark {spark.version} local[*]",
                task="end-to-end quarterly table (warm)",
                median_s=sp_s,
                min_s=sp_min,
                rows_in=1_682_616,
            )
        )
        checks += parity("polars_vs_spark_quarterly", pol_agg, sp_agg, ["report_period_end"])
        checks += parity("polars_vs_spark_rows", pol_rows, rows_sp.toPandas(), ["CERT", "report_period_end"])
        plan = spark._jvm.PythonSQLUtils.explainString(agg_sp._jdf.queryExecution(), "formatted")
        (OUT / "spark_plan_formatted.txt").write_text(plan.replace(str(ROOT), "<DATA_ROOT>"))
    finally:
        spark.stop()

    fin_all = pl.read_parquet(files(), columns=COLS)
    scaling = []
    for k in (1, 2, 4):
        fin_k, fail_k = replicate(fin_all, fail_pl, k)
        p_s, _, _ = timed(lambda f=fin_k, g=fail_k: polars_agg(polars_rows(f.lazy(), g.lazy())).collect())
        pdf, pfail = fin_k.to_pandas(), fail_k.to_pandas()
        d_s, _, _ = timed(lambda f=pdf, g=pfail: pandas_agg(pandas_rows(f, g)))
        scaling.append(
            dict(
                copies=k,
                rows=fin_k.height,
                polars_s=p_s,
                pandas_s=d_s,
                input_mb_in_memory=fin_k.estimated_size("mb"),
                pandas_input_mb=pdf.memory_usage(deep=True).sum() / 2**20,
            )
        )
    pl.DataFrame(timings).write_csv(OUT / "benchmark.csv", float_precision=6)
    pl.DataFrame(checks).write_csv(OUT / "parity.csv", float_precision=12)
    pl.DataFrame(scaling).write_csv(OUT / "scaling.csv", float_precision=6)
    common.write_json(
        OUT / "receipt.json",
        dict(
            machine=platform.platform(),
            cpus=os.cpu_count(),
            polars=pl.__version__,
            pandas=pd.__version__,
            runs=RUNS,
            failures_rows=fail_pl.height,
            label_rows_positive=int(pol_rows["y"].sum()),
            immature_labels="rows with prediction date after 2025-06-30 have incomplete labels (benchmark only)",
            generated=str(date.today()),
        ),
    )


if __name__ == "__main__":
    run()


def ablation():
    """Same representative workload four ways, to separate the engine from the query optimiser: pandas eager (the
    baseline in run()), Polars eager (read every column, then the same expressions), Polars lazy (projection and
    predicate pushdown), Polars lazy with the streaming engine. Output identical across Polars variants."""
    fail = FAILURES
    variants = {"Polars eager": lambda: polars_rows(pl.read_parquet(files()), pl.read_parquet(fail)),
                "Polars lazy": lambda: polars_lazy().collect(),
                "Polars lazy, streaming": lambda: polars_lazy().collect(engine="streaming"),
                "pandas eager": pandas_pipeline}
    rows, ref = [], None
    for name, fn in variants.items():
        median, best, out = timed(fn)
        if name.startswith("Polars"):
            out = out.sort("CERT", "report_period_end")
            assert ref is None or out.equals(ref), name
            ref = out if ref is None else ref
        rows.append(dict(variant=name, median_s=median, min_s=best, threads=pl.thread_pool_size(), cores=os.cpu_count()))
    table = pl.DataFrame(rows)
    table.write_csv(OUTPUT / "processing/ablation.csv", float_precision=4)
    return table


def pipeline_stages():
    """Wall time and peak resident memory of each stage of the real test-period pipeline (Polars), run in order:
    the stages the representative workload leaves out (full accounting cleaning, exit-aware labels, rolling, EWMA and
    peer-group features) included. Memory: process RSS sampled every 10 ms; the table reports the RSS at the start of
    the stage and the peak increase during it (the stage's working memory, whatever the session already holds)."""
    import threading
    import psutil
    import accounting, dataset, panel as P
    proc = psutil.Process()
    rows, state = [], {}

    def stage(name, fn):
        peak, stop = [proc.memory_info().rss], threading.Event()

        def sample():
            while not stop.is_set():
                peak.append(proc.memory_info().rss)
                time.sleep(.01)
        t = threading.Thread(target=sample)
        t.start()
        start = time.perf_counter()
        out = fn()
        seconds = time.perf_counter() - start
        stop.set(); t.join()
        rows.append(dict(stage=name, seconds=seconds, rss_start_mb=peak[0] / 2**20, peak_increase_mb=(max(peak) - peak[0]) / 2**20,
                         rows_out=out.height if hasattr(out, "height") else None))
        return out

    raw = stage("1. Đọc 97 quý báo cáo Parquet (2001Q1–2025Q1), kiểm schema", lambda: P.read_reports(date(2001, 3, 31), date(2025, 3, 31)))
    assert raw["CERT"].null_count() == 0
    stage("2. Làm sạch kế toán, YTD → quý", lambda: accounting.quarterly_reports(raw))
    stage("3. Phân loại lý do rời panel", P.exit_table)
    clean = stage("4. Panel: đủ điều kiện, trần chi phí, điền KNN", lambda: P.build(raw, write=False)[0])
    state["rows"] = stage("5. Lag, biến 4 quý, EWMA, phân vị nhóm, nhãn",
                          lambda: dataset.test_rows(clean)[0])
    stage("6. Ghi bảng biến (Parquet Zstd)", lambda: (state["rows"].write_parquet(OUTPUT / "processing/_stage_tmp.parquet"), state["rows"])[1])
    (OUTPUT / "processing/_stage_tmp.parquet").unlink()
    table = pl.DataFrame(rows)
    table.write_csv(OUTPUT / "processing/pipeline_stages.csv", float_precision=4)
    return table
