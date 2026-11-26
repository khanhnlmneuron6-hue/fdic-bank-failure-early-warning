"""Part 1 · Acquisition: resumable download from the FDIC BankFind API with raw/typed layers and manifests.

Every quarter keeps the API response as received (gzip JSON lines, raw layer), a typed Parquet copy (typed layer)
and a manifest entry with row counts and SHA-256. A rerun skips quarters whose files match the manifest, rebuilds a
typed file from verified raw bytes, and downloads only what is missing. Adapted from the course starter script
fdic_download_starter.py (pagination, retry with back-off, per-quarter manifest).
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_BYTES = (ROOT / "config.yaml").read_bytes()
CFG = yaml.safe_load(CONFIG_BYTES)
CONFIG_SHA256 = hashlib.sha256(CONFIG_BYTES).hexdigest()
DL = CFG["download"]
P = {k: ROOT / v for k, v in CFG["paths"].items()}
MANIFEST_FIN = P["manifests"] / "manifest_financials.json"
MANIFEST_SMALL = P["manifests"] / "manifest_small.json"
REQUEST_LOG = P["manifests"] / "request_log.jsonl"
SUPPLEMENT = ROOT / "data/supplement"
EXTRA_FIELDS = CFG["supplementary_fields"]
EXTRA_REQUEST = ["CERT", "REPDTE", "ASSET", *EXTRA_FIELDS]  # ASSET again: same-vintage check

FIN_FIELDS: list[str] = []
for group in CFG["financial_fields"].values():
    FIN_FIELDS += [f for f in group if f not in FIN_FIELDS]
RUN_DOWNLOAD = False  # set by run(); False = never call the API, only verify and rebuild from disk
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "BFT65B-student-pipeline/1.0"})


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def quarter_ends(start: date, end: date) -> list[date]:
    out = []
    for y in range(start.year, end.year + 1):
        for m, d in ((3, 31), (6, 30), (9, 30), (12, 31)):
            q = date(y, m, d)
            if start <= q <= end:
                out.append(q)
    return out


def repdte(d: date) -> str:
    return d.strftime("%Y%m%d")


FULL_SCOPE = quarter_ends(date.fromisoformat(DL["start"]), date.fromisoformat(DL["end"]))


def log_request(entry: dict) -> None:
    with open(REQUEST_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def get_text(endpoint: str, params: dict) -> str:
    """GET {base}/{endpoint}; the body exactly as received. Every attempt is logged; back-off 2^attempt s."""
    url = f"{DL['base_url']}/{endpoint}"
    for attempt in range(1, DL["max_retries"] + 1):
        t0 = time.perf_counter()
        status, err, n_bytes = None, None, 0
        try:
            r = SESSION.get(url, params=params, timeout=180)
            status, n_bytes = r.status_code, len(r.content)
        except requests.RequestException as exc:
            err = type(exc).__name__
        log_request({"utc": utc_now(), "endpoint": endpoint, "params": params, "attempt": attempt,
                     "status": status, "error": err, "bytes": n_bytes, "seconds": round(time.perf_counter() - t0, 2)})
        if status == 200:
            time.sleep(DL["pause_s"])
            return r.text
        time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"Giving up on {url} {params}")


def fetch_raw_pages(endpoint: str, fields: list[str], filters: str | None = None, sort_by: str = "CERT") -> dict:
    pages, offset, total, index = [], 0, None, None
    while True:
        params = {"fields": ",".join(fields), "limit": DL["page_size"], "offset": offset,
                  "sort_by": sort_by, "sort_order": "ASC", "format": "json"}
        if filters:
            params["filters"] = filters
        text = get_text(endpoint, params)
        js = json.loads(text)
        pages.append(text)
        total = js["meta"]["total"]
        index = js["meta"].get("index", {}).get("name")
        n = len(js["data"])
        offset += n
        if n == 0 or offset >= total:
            break
        if len(pages) > 1000:
            raise RuntimeError("pagination did not terminate")
    return {"pages": pages, "api_total": total, "api_index": index, "n_pages": len(pages),
            "query": {"endpoint": endpoint, "filters": filters, "sort_by": sort_by,
                      "page_size": DL["page_size"], "n_fields": len(fields)}}


def write_raw_atomic(pages: list[str], target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with open(tmp, "wb") as fh:
        with gzip.GzipFile(fileobj=fh, mode="wb", mtime=0) as gz:  # mtime=0: same bytes for the same content
            for text in pages:
                gz.write(text.replace("\n", " ").encode("utf-8") + b"\n")
    os.replace(tmp, target)
    return sha256_file(target)


def read_raw_records(path: Path) -> tuple[list[dict], list[dict]]:
    records, metas = [], []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            js = json.loads(line)
            metas.append(js["meta"])
            records.extend(rec["data"] for rec in js["data"])
    return records, metas


def load_dictionary(name: str) -> dict:
    return yaml.safe_load((P["raw"] / "dictionaries" / name).read_text())["properties"]["data"]["properties"]


def arrow_schema(fields: list[str], props: dict) -> pa.Schema:
    cols = []
    for f in fields:
        if f == "CERT":
            cols.append(pa.field(f, pa.int64()))
        elif props.get(f, {}).get("type") == "number":
            cols.append(pa.field(f, pa.float64()))
        else:
            cols.append(pa.field(f, pa.string()))
    return pa.schema(cols)


def _parse_number(v, as_int: bool):
    """(value, ok). '' and None are genuine missing values (ok=True)."""
    if v is None or v == "":
        return None, True
    if isinstance(v, bool):
        return None, False
    try:
        x = float(v)
        if as_int:
            if x != int(x):
                return None, False
            return int(x), True
        return x, True
    except (TypeError, ValueError):
        return None, False


def to_typed_table(records: list[dict], schema: pa.Schema) -> tuple[pa.Table, dict]:
    requested = set(schema.names)
    seen = set().union(*(r.keys() for r in records)) if records else set()
    report = {"unparsed": {}, "requested_never_returned": sorted(requested - seen),
              "returned_not_requested": sorted(seen - requested - {"ID"})}
    cols = {}
    for fld in schema:
        raw_vals = [r.get(fld.name) for r in records]
        if pa.types.is_string(fld.type):
            vals = [None if v is None else str(v) for v in raw_vals]
        else:
            vals, bad = [], []
            as_int = pa.types.is_integer(fld.type)
            for v in raw_vals:
                x, ok = _parse_number(v, as_int)
                vals.append(x)
                if not ok:
                    bad.append(v)
            if bad:
                report["unparsed"][fld.name] = {"count": len(bad), "examples": sorted({str(b) for b in bad})[:3]}
        cols[fld.name] = pa.array(vals, type=fld.type)
    return pa.table(cols, schema=schema), report


def write_parquet_atomic(table: pa.Table, target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, target)
    return sha256_file(target)


def acquire_dictionaries() -> dict:
    out = {}
    for name in DL["dictionaries"]:
        target = P["raw"] / "dictionaries" / name
        if not target.exists():
            if not RUN_DOWNLOAD:
                raise FileNotFoundError(f"{target} missing and RUN_DOWNLOAD=False")
            text = get_text(f"docs/{name}", {})
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, target)
        out[name] = {"sha256": sha256_file(target), "bytes": target.stat().st_size}
    return out


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def save_json_atomic(obj: dict, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def resume_decision(entry: dict | None, raw_path: Path, typed_path: Path, fields: list[str]) -> str:
    """'skip' | 'rebuild_typed' (raw verified, no API call) | 'download'."""
    if not entry or not entry.get("complete") or entry.get("fields") != fields:
        return "download"
    if not raw_path.exists() or sha256_file(raw_path) != entry.get("raw_sha256"):
        return "download"
    if not typed_path.exists() or sha256_file(typed_path) != entry.get("typed_sha256"):
        return "rebuild_typed"
    return "skip"


def build_typed(raw_path: Path, typed_path: Path, schema: pa.Schema):
    records, metas = read_raw_records(raw_path)
    table, conv = to_typed_table(records, schema)
    return table, conv, write_parquet_atomic(table, typed_path), metas


def financial_checks(table: pa.Table, q: date, api_total: int) -> dict:
    df = pl.from_arrow(table.select(["CERT", "REPDTE"]))
    n = df.height
    return {"rows": n, "api_total": api_total, "rows_match_api": n == api_total,
            "duplicate_keys": n - df.unique().height,
            "null_keys": int(df["CERT"].null_count() + df["REPDTE"].null_count()),
            "wrong_repdte": int((df["REPDTE"] != repdte(q)).sum())}


def acquire_financial_quarter(q: date, manifest: dict, risview: dict) -> str:
    key = repdte(q)
    raw_path = P["raw"] / "financials" / f"REPDTE={key}.jsonl.gz"
    typed_path = P["interim"] / "financials" / f"REPDTE={key}.parquet"
    action = resume_decision(manifest.get(key), raw_path, typed_path, FIN_FIELDS)
    if action == "skip":
        return action
    if action == "download":
        if not RUN_DOWNLOAD:
            return "missing (RUN_DOWNLOAD=False)"
        t0 = time.perf_counter()
        res = fetch_raw_pages("financials", FIN_FIELDS, filters=f"REPDTE:{key}")
        if res["api_total"] == 0:
            return "no data published"
        entry = {"query": res["query"], "fields": FIN_FIELDS, "api_index": res["api_index"],
                 "n_pages": res["n_pages"], "downloaded_utc": utc_now(),
                 "download_seconds": round(time.perf_counter() - t0, 1),
                 "raw_file": str(raw_path.relative_to(ROOT)), "raw_sha256": write_raw_atomic(res["pages"], raw_path),
                 "config_sha256": CONFIG_SHA256}
    else:
        entry = dict(manifest[key])
    table, conv, typed_sha, metas = build_typed(raw_path, typed_path, arrow_schema(FIN_FIELDS, risview))
    checks = financial_checks(table, q, metas[0]["total"])
    entry.update({"typed_file": str(typed_path.relative_to(ROOT)), "typed_sha256": typed_sha,
                  "conversion": conv, "checks": checks,
                  "complete": checks["rows_match_api"] and checks["duplicate_keys"] == 0
                  and checks["null_keys"] == 0 and checks["wrong_repdte"] == 0})
    manifest[key] = entry
    save_json_atomic(manifest, MANIFEST_FIN)  # saved after every quarter -> resumable
    return action + (" OK" if entry["complete"] else " INCOMPLETE")


def acquire_small_table(endpoint: str, props: dict, sort_by: str, manifest: dict, refresh: bool) -> str:
    fields = list(props)
    raw_path = P["raw"] / f"{endpoint}.jsonl.gz"
    typed_path = P["interim"] / f"{endpoint}.parquet"
    action = resume_decision(manifest.get(endpoint), raw_path, typed_path, fields)
    if refresh and RUN_DOWNLOAD:
        action = "download"
    if action == "skip":
        return action
    if action == "download":
        if not RUN_DOWNLOAD:
            return "missing (RUN_DOWNLOAD=False)"
        res = fetch_raw_pages(endpoint, fields, sort_by=sort_by)
        entry = {"query": res["query"], "fields": fields, "api_index": res["api_index"],
                 "n_pages": res["n_pages"], "downloaded_utc": utc_now(),
                 "raw_file": str(raw_path.relative_to(ROOT)),
                 "raw_sha256": write_raw_atomic(res["pages"], raw_path), "config_sha256": CONFIG_SHA256}
    else:
        entry = dict(manifest[endpoint])
    table, conv, typed_sha, metas = build_typed(raw_path, typed_path, arrow_schema(fields, props))
    entry.update({"typed_file": str(typed_path.relative_to(ROOT)), "typed_sha256": typed_sha,
                  "conversion": conv, "rows": table.num_rows, "api_total": metas[0]["total"],
                  "complete": table.num_rows == metas[0]["total"]})
    manifest[endpoint] = entry
    save_json_atomic(manifest, MANIFEST_SMALL)
    return action + (" OK" if entry["complete"] else " INCOMPLETE")


# Supplementary fields: one extra request per quarter with its own stamp (same raw/typed/SHA pattern).
def acquire_supplement(period: str) -> Path:
    local = SUPPLEMENT / "financials" / f"REPDTE={period}_extra.parquet"
    stamp = local.with_suffix(".json")
    record = load_json(stamp)
    if record.get("complete") and record.get("fields") == EXTRA_REQUEST:
        file = SUPPLEMENT / record["typed_file"]
        if file.is_file() and sha256_file(file) == record["typed_sha256"]:
            return file
    if not RUN_DOWNLOAD:
        raise FileNotFoundError(f"supplement {period} missing and RUN_DOWNLOAD=False")
    pages, offset = [], 0
    while True:
        params = dict(fields=",".join(EXTRA_REQUEST), sort_by="CERT", sort_order="ASC", format="json",
                      limit=DL["page_size"], offset=offset, filters=f"REPDTE:{period}")
        page = json.loads(get_text("financials", params))
        pages.append(page)
        offset += len(page["data"])
        if offset >= page["meta"]["total"]:
            break
        if not page["data"]:
            raise ValueError(f"empty page inside {period}")
    rows = [item["data"] for page in pages for item in page["data"]]
    if not rows or any(page["meta"]["total"] != len(rows) for page in pages):
        raise ValueError(f"API returned an incomplete supplement for {period}")
    columns = {}
    for field in EXTRA_REQUEST:
        values = [row.get(field) for row in rows]
        if field == "REPDTE":
            columns[field] = pl.Series(field, [None if v is None else str(v) for v in values], dtype=pl.String)
            continue
        series = pl.Series(field, [None if v in (None, "") else str(v) for v in values]).cast(pl.Float64)
        if field == "CERT":
            assert series.drop_nulls().eq(series.drop_nulls().floor()).all(), "non-integer CERT"
            series = series.cast(pl.Int64)
        columns[field] = series
    df = pl.DataFrame(columns)
    assert df["CERT"].null_count() == 0 and df["CERT"].n_unique() == df.height
    assert df["REPDTE"].null_count() == 0 and (df["REPDTE"] == period).all()
    local.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=local.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    df.write_parquet(temp_path)
    os.replace(temp_path, local)
    raw_local = local.with_suffix(".jsonl.gz")
    with gzip.open(raw_local, "wt") as handle:
        for page in pages:
            handle.write(json.dumps(page, separators=(",", ":")) + "\n")
    save_json_atomic(dict(complete=True, fields=EXTRA_REQUEST, typed_file=str(local.relative_to(SUPPLEMENT)),
                          typed_sha256=sha256_file(local), rows=df.height,
                          raw_file=str(raw_local.relative_to(SUPPLEMENT)), raw_sha256=sha256_file(raw_local),
                          retrieved_at_utc=utc_now()), stamp)
    return local


def completeness() -> pl.DataFrame:
    man = load_json(MANIFEST_FIN)
    rows = []
    for q in FULL_SCOPE:
        key = repdte(q)
        e = man.get(key, {})
        raw_p = P["raw"] / "financials" / f"REPDTE={key}.jsonl.gz"
        typ_p = P["interim"] / "financials" / f"REPDTE={key}.parquet"
        c = e.get("checks", {})
        rows.append({"REPDTE": key, "raw_sha_ok": raw_p.exists() and sha256_file(raw_p) == e.get("raw_sha256"),
                     "typed_sha_ok": typ_p.exists() and sha256_file(typ_p) == e.get("typed_sha256"),
                     "rows": c.get("rows"), "api_total": c.get("api_total"), "dup_keys": c.get("duplicate_keys"),
                     "null_keys": c.get("null_keys"), "wrong_repdte": c.get("wrong_repdte"),
                     "fields_match_config": e.get("fields") == FIN_FIELDS, "complete": bool(e.get("complete"))})
    return pl.DataFrame(rows)


def test_resume_and_tamper() -> dict:
    """The resume rule must skip intact files, rebuild a tampered typed file and re-download a tampered raw file."""
    man = load_json(MANIFEST_FIN)
    e = next(e for e in man.values() if e.get("complete"))
    fields = e["fields"]
    with tempfile.TemporaryDirectory() as td:
        raw_c, typ_c = Path(td) / "raw.jsonl.gz", Path(td) / "typed.parquet"
        raw_c.write_bytes((ROOT / e["raw_file"]).read_bytes())
        typ_c.write_bytes((ROOT / e["typed_file"]).read_bytes())
        cases = {"intact copy": resume_decision(e, raw_c, typ_c, fields),
                 "different field list": resume_decision(e, raw_c, typ_c, fields[:-1]),
                 "manifest says incomplete": resume_decision({**e, "complete": False}, raw_c, typ_c, fields)}
        with open(typ_c, "r+b") as f:
            f.seek(100)
            b = f.read(1)
            f.seek(100)
            f.write(bytes([b[0] ^ 0xFF]))
        cases["typed file tampered"] = resume_decision(e, raw_c, typ_c, fields)
        typ_c.unlink()
        cases["typed file missing"] = resume_decision(e, raw_c, typ_c, fields)
        with open(raw_c, "r+b") as f:
            f.seek(50)
            b = f.read(1)
            f.seek(50)
            f.write(bytes([b[0] ^ 0xFF]))
        cases["raw file tampered"] = resume_decision(e, raw_c, typ_c, fields)
    expected = {"intact copy": "skip", "different field list": "download", "manifest says incomplete": "download",
                "typed file tampered": "rebuild_typed", "typed file missing": "rebuild_typed",
                "raw file tampered": "download"}
    assert cases == expected, cases
    return cases


def run(*, run_download: bool = False, refresh_small: bool = False) -> dict:
    """Acquire (or verify) the full exam scope; returns actions and the completeness table."""
    global RUN_DOWNLOAD
    RUN_DOWNLOAD = run_download
    for k in ("raw", "interim", "manifests"):
        P[k].mkdir(parents=True, exist_ok=True)
    dict_info = acquire_dictionaries()
    risview = load_dictionary("risview_properties.yaml")
    manifest_fin, manifest_small = load_json(MANIFEST_FIN), load_json(MANIFEST_SMALL)
    t0 = time.perf_counter()
    actions = {repdte(q): acquire_financial_quarter(q, manifest_fin, risview) for q in FULL_SCOPE}
    for endpoint, name, sort_by in (("failures", "failure_properties.yaml", "FAILDATE"),
                                    ("institutions", "institution_properties.yaml", "CERT")):
        actions[endpoint] = acquire_small_table(endpoint, load_dictionary(name), sort_by, manifest_small, refresh_small)
    if manifest_small.get("dictionaries") != dict_info:
        manifest_small["dictionaries"] = dict_info
        save_json_atomic(manifest_small, MANIFEST_SMALL)
    with ThreadPoolExecutor(max_workers=4) as workers:
        supplement = dict(zip([repdte(q) for q in FULL_SCOPE], workers.map(acquire_supplement, map(repdte, FULL_SCOPE))))
    return {"actions": actions, "supplement": supplement, "seconds": round(time.perf_counter() - t0, 1),
            "completeness": completeness()}
