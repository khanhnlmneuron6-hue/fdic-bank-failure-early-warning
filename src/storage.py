"""Part 1 (Acquisition & Storage): completeness check and CSV vs Parquet layout benchmark on the full panel.

Input: the typed Financials panel (data/interim/financials, 170 quarters 1984Q1-2026Q2,
87 fields) and its acquisition manifest. Benchmark copies are
written to a temporary folder and deleted; only measurements are kept.
"""
import gzip
import json
from pathlib import Path
import platform
import shutil
import statistics
import sys
import tempfile
import time

import pandas as pd
import polars as pl

import common
from common import OUTPUTS as OUTPUT, ROOT

c = pl.col
SOURCE = ROOT / "data/interim/financials"
MANIFEST = ROOT / "data/manifests/manifest_financials.json"
SMALL = ROOT / "data/manifests/manifest_small.json"
OUT = OUTPUT / "storage"
PROJECT = ["CERT", "REPDTE", "ASSET", "EQ", "NETINC", "NCLNLS"]
RUNS = 3


def completeness():
    manifest = json.loads(MANIFEST.read_text())
    files = sorted(SOURCE.glob("REPDTE=*.parquet"))
    assert len(manifest) == len(files) == 170, "expected 170 quarters 1984Q1-2026Q2"
    rows = []
    for f in files:
        q = f.stem.split("=")[1]
        m = manifest[q]
        frame = pl.read_parquet(f, columns=["CERT", "REPDTE"])
        rows.append(dict(quarter=q, rows=frame.height, api_total=m["checks"]["api_total"],
                         duplicate_keys=frame.height - frame.n_unique(), null_cert=frame["CERT"].null_count(),
                         wrong_repdte=int((frame["REPDTE"] != q).sum()),
                         typed_sha_ok=common.digest(f) == m["typed_sha256"]))
    table = pl.DataFrame(rows)
    assert (table["rows"] == table["api_total"]).all() and table["duplicate_keys"].sum() == 0
    assert table["typed_sha_ok"].all() and table["null_cert"].sum() == 0 and table["wrong_repdte"].sum() == 0
    return table


def timed(fn):
    seconds, result = [], None
    for _ in range(RUNS):
        start = time.perf_counter()
        result = fn()
        seconds.append(time.perf_counter() - start)
    return statistics.median(seconds), min(seconds), result


def size(path):
    path = Path(path)
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.is_dir() else path.stat().st_size


def benchmark(panel, tmp):
    years = c("REPDTE").str.slice(0, 4)
    window = years.is_between(pl.lit("2008"), pl.lit("2012"))
    sorted_panel = panel.sort("REPDTE", "CERT")
    layouts = {
        "csv": (lambda p: sorted_panel.write_csv(p), tmp / "panel.csv"),
        "csv_gzip": (lambda p: _gzip_csv(sorted_panel, p), tmp / "panel.csv.gz"),
        "parquet_single_snappy": (lambda p: sorted_panel.write_parquet(p, compression="snappy"),
                                  tmp / "snappy.parquet"),
        "parquet_single_zstd": (lambda p: sorted_panel.write_parquet(p, compression="zstd"), tmp / "zstd.parquet"),
        "parquet_by_year_zstd": (lambda p: sorted_panel.with_columns(year=years.cast(pl.Int32)).write_parquet(
            p, compression="zstd", partition_by="year"), tmp / "by_year"),
    }
    rows = []
    for name, (write, path) in layouts.items():
        write_s, _, _ = timed(lambda w=write, p=path: (shutil.rmtree(p) if p.is_dir() else None, w(p)))
        rows.append(dict(layout=name, operation="write", median_s=write_s, bytes=size(path)))
    main_layout = sorted(SOURCE.glob("REPDTE=*.parquet"))
    rows.append(dict(layout="parquet_per_quarter_zstd (main)", operation="write", median_s=None,
                     bytes=sum(f.stat().st_size for f in main_layout)))
    rows.append(dict(layout="raw_jsonl_gz (API pages)", operation="write", median_s=None,
                     bytes=size(ROOT / "data/raw/financials")))
    scans = {
        "csv": lambda: pl.scan_csv(tmp / "panel.csv", schema=panel.schema),
        "parquet_single_zstd": lambda: pl.scan_parquet(tmp / "zstd.parquet"),
        "parquet_by_year_zstd": lambda: pl.scan_parquet(tmp / "by_year", hive_partitioning=True),
        "parquet_per_quarter_zstd (main)": lambda: pl.scan_parquet(main_layout),
    }
    for name, scan in scans.items():
        for op, query in (("polars_full_read", lambda s: s), ("polars_project_6_cols", lambda s: s.select(PROJECT)),
                          ("polars_filter_2008_2012_project", lambda s: s.filter(window).select(PROJECT))):
            seconds, _, out = timed(lambda s=scan, q=query: q(s()).collect())
            rows.append(dict(layout=name, operation=op, median_s=seconds, rows_out=out.height))
    pandas_reads = {
        "csv": lambda cols: pd.read_csv(tmp / "panel.csv", usecols=cols, dtype={"REPDTE": str}),
        "parquet_single_zstd": lambda cols: pd.read_parquet(tmp / "zstd.parquet", columns=cols),
    }
    for name, read in pandas_reads.items():
        for op, cols in (("pandas_full_read", None), ("pandas_project_6_cols", PROJECT)):
            seconds, _, out = timed(lambda r=read, k=cols: r(k))
            rows.append(dict(layout=name, operation=op, median_s=seconds, rows_out=len(out)))
    return pl.DataFrame(rows, infer_schema_length=None)


def _gzip_csv(frame, path):
    with gzip.open(path, "wb", compresslevel=6) as handle:
        frame.write_csv(handle)


def small_summary(small):
    fields = ("rows", "api_total", "complete")
    return {k: {f: v.get(f) for f in fields} for k, v in small.items() if k != "dictionaries"}


def schema_table(panel):
    return pl.DataFrame([dict(column=n, dtype=str(t), null_share=panel[n].null_count() / panel.height)
                         for n, t in panel.schema.items()])


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    check = completeness()
    check.write_csv(OUT / "completeness_by_quarter.csv")
    panel = pl.read_parquet(sorted(SOURCE.glob("REPDTE=*.parquet")))
    assert panel.height == check["rows"].sum() == 1_682_616 and panel.width == 87
    small = json.loads(SMALL.read_text())
    schema_table(panel).write_csv(OUT / "schema.csv", float_precision=6)
    with tempfile.TemporaryDirectory(dir=OUT) as folder:
        table = benchmark(panel, Path(folder))
    table.write_csv(OUT / "benchmark.csv", float_precision=6)
    common.write_json(OUT / "receipt.json", dict(
        rows=panel.height, columns=panel.width, quarters=check.height, banks=panel["CERT"].n_unique(),
        manifest_sha256=common.digest(MANIFEST), small_tables=small_summary(small),
        machine=platform.platform(), python=sys.version.split()[0], polars=pl.__version__, pandas=pd.__version__,
        runs=RUNS, note="warm OS cache; median of runs; benchmark copies deleted",))


if __name__ == "__main__":
    run()
