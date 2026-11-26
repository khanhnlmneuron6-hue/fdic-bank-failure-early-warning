"""Report figures, drawn only from the pipeline outputs (outputs/, data/processed/). No fitting, no new scoring.

Writes report/figures/*.pdf (+ .png previews) and report/evidence/*.csv with the aggregates each figure plots.
Run after the notebook: python report/build_figures.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/fdic-report-mpl")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

import json  # noqa: E402

import cost  # noqa: E402  (validation-only loss curves; the same functions as the notebook)

OUT, EVID = HERE / "figures", HERE / "evidence"
OUT.mkdir(parents=True, exist_ok=True)
EVID.mkdir(exist_ok=True)
B3 = ROOT / "outputs"
DATA = ROOT / "data/processed"
SPEC = json.loads((ROOT / "config/models.json").read_text())["spec"]
c = pl.col
NAVY, TEAL, GRAY, RUST = "#1D3557", "#287D8E", "#7A8188", "#B5523B"
plt.rcParams.update({
    "font.family": "STIX Two Text", "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "savefig.facecolor": "white",
    "pdf.fonttype": 42, "axes.formatter.use_locale": False,
})


def comma_axis(*axes, which="xy"):
    """Decimal comma on linear tick labels."""
    from matplotlib.ticker import FuncFormatter
    for a in axes:
        for axis in [x for k, x in (("x", a.xaxis), ("y", a.yaxis)) if k in which]:
            if axis.get_scale() == "linear":
                axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def vn(x, d):
    """Vietnamese decimal comma for annotations."""
    return f"{x:,.{d}f}"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=.03)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=.03)
    plt.close(fig)


def timeline():
    fig, ax = plt.subplots(figsize=(6.3, 1.75), layout="constrained")
    rows = [
        ("Train", 2002.25, 2010.0, NAVY, "forecasts 2002Q2–2009Q4; labels mature ≤ 31/12/2010"),
        ("Gap", 2010.0, 2011.0, "white", "2010"),
        ("Validation 2011", 2011.0, 2012.0, TEAL, "check configuration, set thresholds"),
        ("Gap", 2012.0, 2013.0, "white", "2012"),
        ("Test OOT", 2013.0, 2025.5, GRAY, "2013Q1–2025Q2; labels to 30/6/2026"),
    ]
    for _, a, b, col, _note in rows:
        ax.barh(2, b - a, left=a, color=col, edgecolor=NAVY if col == "white" else col, height=.55,
                hatch="///" if col == "white" else None, linewidth=.6)
    ax.text(2006.1, 2, "Fit", color="white", ha="center", va="center", fontsize=8.5)
    ax.text(2011.5, 2.47, "Val.", color=TEAL, ha="center", va="bottom", fontsize=8)
    ax.text(2019.25, 2, "Test OOT 2013Q1–2025Q2", color="white", ha="center", va="center", fontsize=8.5)
    folds = [(2008.0, 2008.5, "08H1"), (2008.5, 2009.0, "08H2"), (2009.0, 2009.5, "09H1"), (2009.5, 2010.0, "09H2")]
    for a, b, _ in folds:
        ax.barh(1, b - a, left=a, color="white", edgecolor=NAVY, height=.45, linewidth=.6)
    ax.text(2010.3, 1, "2008H1, 2008H2, 2009H1, 2009H2 (feature sets, tuning, weights)", ha="left", va="center", fontsize=7.5)
    ax.set(yticks=[1, 2], yticklabels=["Internal folds", "Main design"], xlim=(2002, 2026), ylim=(.4, 2.8),
           xlabel="Forecast year")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig1_timeline")


def storage():
    q = pl.read_csv(B3 / "storage/completeness_by_quarter.csv").with_columns(
        d=c("quarter").cast(pl.Utf8).str.strptime(pl.Date, "%Y%m%d"))
    b = pl.read_csv(B3 / "storage/benchmark.csv")
    sizes = b.filter(c("operation") == "write").select("layout", (c("bytes") / 1e6).alias("MB"))
    reads = b.filter(c("operation").str.starts_with("pandas") | c("operation").str.starts_with("polars"))
    sizes.write_csv(EVID / "fig2_sizes.csv")
    reads.write_csv(EVID / "fig2_reads.csv")
    fig, ax = plt.subplots(1, 3, figsize=(6.4, 2.35), layout="constrained", width_ratios=[1.15, 1, 1])
    ax[0].plot(q["d"].to_list(), q["rows"] / 1000, color=NAVY, lw=1.1)
    ax[0].set(title="A. Reports per quarter", ylabel="Thousand rows", xlabel="Report quarter")
    import datetime as dt
    ax[0].set_xticks([dt.date(y, 1, 1) for y in (1985, 2000, 2015)], ["1985", "2000", "2015"])
    comma_axis(ax[0], which="y")
    comma_axis(ax[1], which="x")
    names = {"csv": "CSV", "csv_gzip": "CSV gzip", "parquet_single_snappy": "Parquet\nSnappy",
             "parquet_single_zstd": "Parquet\nZstd", "parquet_by_year_zstd": "Parquet\nby year",
             "parquet_per_quarter_zstd (main)": "Parquet by\nquarter (main)"}
    s = sizes.filter(c("layout").is_in(list(names)))
    ax[1].barh([names[x] for x in s["layout"]], s["MB"], color=[GRAY, GRAY, TEAL, NAVY, NAVY, RUST], height=.6)
    for i, v in enumerate(s["MB"]):
        ax[1].text(v + 15, i, vn(v, 0), va="center", fontsize=7.5)
    ax[1].invert_yaxis()
    ax[1].set(title="B. Size of the full panel", xlabel="MB", xlim=(0, 1450))
    pick = [("csv", "pandas_full_read", "CSV, full read"), ("parquet_single_zstd", "pandas_full_read", "Parquet, full read"),
            ("csv", "pandas_project_6_cols", "CSV, 6 columns"), ("parquet_single_zstd", "pandas_project_6_cols", "Parquet, 6 columns")]
    vals = [reads.filter((c("layout") == a) & (c("operation") == o))["median_s"].item() for a, o, _ in pick]
    ax[2].barh([p[2] for p in pick], vals, color=[GRAY, NAVY, GRAY, NAVY], height=.6)
    for i, v in enumerate(vals):
        ax[2].text(v * 1.15, i, vn(v, 3) + " s", va="center", fontsize=7.5)
    ax[2].set_xscale("log")
    ax[2].invert_yaxis()
    ax[2].set(title="C. Read time (pandas)", xlabel="Seconds, log scale", xlim=(.01, 40))
    save(fig, "fig2_storage")


def processing():
    bm = pl.read_csv(B3 / "processing/benchmark.csv")
    sc = pl.read_csv(B3 / "processing/scaling.csv")
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.3), layout="constrained")
    labels = ["Polars lazy", "pandas", "PySpark local[*]"]
    ax[0].bar(labels, bm["median_s"], color=[NAVY, GRAY, TEAL], width=.55)
    for i, v in enumerate(bm["median_s"]):
        ax[0].text(i, v + .03, vn(v, 3) + " s", ha="center", fontsize=7.5)
    ax[0].set(title="A. Same transformation chain, 1.68 million rows", ylabel="Seconds (median of 3)", ylim=(0, bm["median_s"].max() * 1.2))
    ax[1].plot(sc["rows"] / 1e6, sc["pandas_s"], "s--", color=GRAY, ms=3.5, lw=1, label="pandas")
    ax[1].plot(sc["rows"] / 1e6, sc["polars_s"], "o-", color=NAVY, ms=3.5, lw=1, label="Polars lazy")
    ax[1].set(title="B. Data replicated ×1, ×2, ×4", xlabel="Million rows", ylabel="Seconds")
    ax[1].legend(frameon=False)
    comma_axis(ax[0], which="y")
    comma_axis(ax[1])
    save(fig, "fig3_processing")


def oot_ranking():
    # PR curves, yearly AP and reliability use labelled rows; unlabelled rows only enter the alert budgets.
    s = pl.read_parquet(DATA / "test_scores.parquet", columns=["CERT", "prediction_as_of", "y", "M1", "M1_iRF", "M1_LR", "M1_XGB"]).filter(c("y").is_not_null())
    wf = pl.read_parquet(DATA / "refit_scores.parquet", columns=["CERT", "prediction_as_of", "y", "H1"]).filter(c("y").is_not_null()).rename({"H1": "wf_base"})
    assert s.select("CERT", "prediction_as_of", "y").sort("CERT", "prediction_as_of").equals(
        wf.select("CERT", "prediction_as_of", "y").sort("CERT", "prediction_as_of"))
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6), layout="constrained")
    y = s["y"].to_numpy()
    for col, lab, color, ls in [("M1", "M1", NAVY, "-"), ("M1_iRF", "iRF", TEAL, "--"),
                                ("M1_LR", "LR", GRAY, ":"), ("M1_XGB", "XGB", RUST, "-.")]:
        p, r, _ = precision_recall_curve(y, s[col].to_numpy())
        ax[0].step(r, p, where="post", color=color, ls=ls, lw=1,
                   label=f"{lab} (AP {vn(average_precision_score(y, s[col].to_numpy()), 3)})")
    ax[0].axhline(y.mean(), color="black", lw=.5, ls=":")
    ax[0].set(title="A. PR curves, 2013Q1–2025Q2", xlabel="Row-level recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    ax[0].legend(frameon=False, loc="upper right")
    j = s.join(wf.select("CERT", "prediction_as_of", "wf_base"), on=["CERT", "prediction_as_of"]).with_columns(
        year=c("prediction_as_of").dt.year())
    rows = []
    for yr in range(2013, 2026):
        g = j.filter(c("year") == yr)
        pos = int(g["y"].sum())
        rows.append(dict(year=yr, rows=g.height, positive=pos, events=g.filter(c("y") == 1)["CERT"].n_unique(),
                         ap_m1=average_precision_score(g["y"], g["M1"]) if pos else None,
                         ap_wf=average_precision_score(g["y"], g["wf_base"]) if pos else None))
    a = pl.DataFrame(rows)
    a.write_csv(EVID / "fig5_annual_ap.csv")
    x = a["year"].to_numpy()
    ax[1].plot(x, a["ap_m1"].to_numpy().astype(float), "o-", color=NAVY, ms=3.5, lw=1, label="M1 (single evaluation)")
    for xx, ev in zip(x, a["events"], strict=True):
        ax[1].text(xx, -.09, str(ev), ha="center", fontsize=6.5, color=GRAY)
    ax[1].text(2021, .05, "no\nfailures", ha="center", fontsize=6.5, color=GRAY)
    ax[1].set(title="B. AP by forecast year", xlabel="Year (below axis: failures)", ylabel="AP", ylim=(-.13, 1))
    comma_axis(*ax)
    save(fig, "fig5_oot")
    return j


def calibration(j):
    """Observed failure rate within fixed probability bins (equal-count deciles collapse on tied low scores)."""
    edges = np.array([0, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, .1, 1.0001])
    fig, ax = plt.subplots(figsize=(3.4, 2.75), layout="constrained")
    rows = []
    yv = j["y"].to_numpy()
    for col, lab, color, mk in [("M1", "M1", NAVY, "o")]:
        p = j[col].to_numpy()
        k = np.searchsorted(edges, p, side="right") - 1
        for i in range(len(edges) - 1):
            m = k == i
            if m.sum():
                rows.append(dict(model=lab, bin_low=edges[i], bin_high=edges[i + 1], n=int(m.sum()),
                                 positives=int(yv[m].sum()), mean_p=float(p[m].mean()), observed=float(yv[m].mean())))
        d = [r for r in rows if r["model"] == lab]
        x = np.array([r["mean_p"] for r in d]) * 100
        obs = np.array([r["observed"] for r in d]) * 100
        ax.plot(x, np.maximum(obs, 1e-3), marker=mk, color=color, ms=3.5, lw=1, label=lab)
    pl.DataFrame(rows).write_csv(EVID / "fig6_reliability.csv")
    ax.plot((1e-3, 50), (1e-3, 50), color="black", lw=.5, ls=":")
    ax.set(xscale="log", yscale="log", xlim=(1e-3, 50), ylim=(8e-4, 50), xlabel="Mean forecast probability in band (%)",
           ylabel="Observed failure rate (%)", title="Reliability, OOT 2013–2025Q2")
    ax.text(1.2e-3, 1.05e-3, "band with no failures", fontsize=6.5, color=GRAY)
    save(fig, "fig6_calibration")


def cost_curves():
    dev = pl.read_parquet(DATA / "validation_predictions.parquet")
    test = pl.read_parquet(DATA / "test_scores.parquet")
    _, fd, fo, cv = cost.main_model(dev, test)
    facts = cost.data_facts(fd, fo).filter(c("split") != "Validation 2011").row(0, named=True)
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5), layout="constrained")
    rows = []
    for alpha, color, ls in [(1e-4, GRAY, ":"), (1e-3, NAVY, "-"), (1e-2, TEAL, "--")]:
        val, _ = cost.loss(cv, 4.0, .5, alpha)
        t = cost.choose(cv, 4.0, .5, alpha)
        rows += [dict(alpha=alpha, threshold=float(g), dev_loss_usd=float(v)) for g, v in zip(cost.GRID, val, strict=True)]
        ax[0].plot(cost.GRID[:-1], val[:-1] / 1e6, color=color, ls=ls, lw=1, label=f"α = {alpha:g}".replace(".", ","))
        ax[0].plot([t], [val[np.searchsorted(cost.GRID, t)] / 1e6], "o", color=color, ms=4)
    pl.DataFrame(rows).write_csv(EVID / "fig7_dev_loss.csv")
    ax[0].set(xscale="log", yscale="log", xlabel="Probability threshold t", ylabel="L(t), USD million",
              title="A. Loss on Validation 2011 (h = 4, repeat share 0.5)")
    ax[0].legend(frameon=False, loc="upper left")
    sc = pl.read_csv(B3 / "cost/m1_cost_scenarios.csv").filter(
        (c("branch") == "main") & (c("h_new") == 4) & (c("ratio") == .5) & (c("oot_alerts") > 0))
    ax[1].plot(sc["oot_alerts"], sc["oot_caught_in_time"], "o-", color=NAVY, ms=4, lw=1)
    for r, (dx, dy) in zip(sc.iter_rows(named=True), [(6, -4), (-70, 6), (-10, -16)], strict=True):
        ax[1].annotate(f"α = {r['alpha']:g}; t = {vn(r['oot_threshold'], 3)}".replace("0.0", "0,0"),
                       (r["oot_alerts"], r["oot_caught_in_time"]), textcoords="offset points", xytext=(dx, dy), fontsize=7)
    ax[1].axhline(facts["events_catchable_90d"], color=GRAY, lw=.6, ls=":")
    ax[1].text(60, facts["events_catchable_90d"] + 1.5, f"{facts['events_catchable_90d']} failures catchable $\\geq$ 90 days ahead", fontsize=7, color=GRAY)
    ax[1].set(xscale="log", xlim=(50, 5000), xlabel="Test alerts (rows, log scale)",
              ylabel=f"Caught in time (/{facts['events']})", title="B. Thresholds chosen on 2011, applied to test", ylim=(0, facts["events"] - 3))
    save(fig, "fig7_cost")


def drift():
    d = pl.read_csv(B3 / "drift.csv")
    top = d.group_by("feature").agg(c("PSI").max()).sort("PSI", descending=True).head(10)["feature"].to_list()
    d = d.filter(c("feature").is_in(top))
    d.write_csv(EVID / "figA1_drift.csv")
    fig, ax = plt.subplots(figsize=(6.0, 2.6), layout="constrained")
    yy = np.arange(len(top))
    for off, per, color in [(-.18, "2013–2019", NAVY), (.18, "2020–2025Q2", RUST)]:
        v = [d.filter((c("feature") == f) & (c("period") == per))["PSI"].item() for f in top]
        ax.barh(yy + off, v, height=.34, color=color, label=per)
    ax.axvline(.25, color=GRAY, lw=.6, ls=":")
    ax.set(yticks=yy, yticklabels=top, xscale="log", xlabel="PSI vs train 2002Q2–2009 (log scale)")
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower right")
    save(fig, "figA1_drift")


XAI = B3 / "xai"
LABEL = {
    "leverage_ratio": "Tier 1 capital/avg assets", "eq_assets": "Equity/total assets", "npa_assets": "Problem assets/assets",
    "npa_assets_chg4": "Δ4q problem assets", "eq_assets_ewma": "Equity/assets (EWMA)",
    "funding_cost_ttm_assets": "Funding cost TTM/assets", "noncurrent_loans": "Noncurrent/loans",
    "noi_ttm_assets": "Operating income TTM/assets", "roa_ttm": "ROA 4q", "log_assets": "log total assets",
    "noncurrent_loans_ewma": "Noncurrent/loans (EWMA)", "eq_assets_peerpct": "Equity/assets, peer percentile",
    "roa_ttm_ewma": "ROA (EWMA)", "multifam_assets": "Multifamily loans/assets", "eq_assets_chg4": "Δ4q equity/assets",
    "provision_loans_ttm": "Provisions TTM/loans",
}
W1 = SPEC["M1"]["weights"]
COMP = [(m, f"{name} ({vn(W1[m], 2)})", color) for m, name, color in
        (("iRF", "iRF", NAVY), ("LR", "Logistic", TEAL), ("XGB", "XGBoost", GRAY)) if W1[m] > 0]


def shap_global():
    g = pl.read_csv(XAI / "m1_shap_global.csv").head(10)
    g.write_csv(EVID / "fig8_shap_global.csv")
    fig, ax = plt.subplots(figsize=(6.3, 2.6), layout="constrained")
    y = np.arange(g.height)
    left = np.zeros(g.height)
    for col, lab, color in COMP:
        v = g[col].to_numpy() * 100
        ax.barh(y, v, left=left, color=color, height=.62, label=lab)
        left += v
    for i, (tot, rho) in enumerate(zip(g["mean_abs_total"].to_numpy() * 100, g["spearman"].to_numpy(), strict=True)):
        ax.text(tot + .05, i, ("rises" if rho > 0 else "falls") + " as value rises", va="center", fontsize=7, color=GRAY)
    ax.set(yticks=y, yticklabels=[LABEL.get(f, f) for f in g["feature"]], xlabel="Mean |SHAP| (percentage points)",
           xlim=(0, left.max() * 1.45))
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower right")
    comma_axis(ax, which="x")
    save(fig, "fig8_shap_global")


def shap_cases():
    d = pl.read_csv(XAI / "m1_shap_cases.csv")
    order = [(15426, "Almena State Bank, forecast 30/6/2020"), (8758, "Citizens Bank, forecast 31/12/2022"),
             (24735, "Silicon Valley Bank, forecast 31/12/2022")]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.95), layout="constrained")
    rows = []
    for ax, (cert, title) in zip(axes, order, strict=True):
        f = d.filter(c("CERT") == cert).sort(c("phi").abs(), descending=True)
        top, rest = f.head(5), f.slice(5)
        labels = [f"{LABEL.get(r['feature'], r['feature'])} = {(vn(r['raw_value'], 2) if abs(r['raw_value']) < 1 else vn(r['raw_value'], 1)) if r['raw_value'] is not None else '–'}"
                  for r in top.iter_rows(named=True)] + ["Other features"]
        vals = np.r_[top["phi"].to_numpy(), rest["phi"].sum()] * 100
        rows += [dict(CERT=cert, label=lb, phi_pp=v) for lb, v in zip(labels, vals, strict=True)]
        yy = np.arange(len(vals))
        ax.barh(yy, vals, color=[RUST if v > 0 else TEAL for v in vals], height=.6)
        ax.axvline(0, color="black", lw=.5)
        ax.set_yticks(yy, labels, fontsize=7.6)
        ax.invert_yaxis()
        score, base = f["M1"][0] * 100, f["base"][0] * 100
        ax.set_title(f"{title}\nscore {vn(score, 2)}% (baseline {vn(base, 2)}%)", fontsize=8.5)
        ax.set_xlabel("Contribution (pp)", fontsize=8.5)
        ax.tick_params(axis="x", labelsize=8)
        comma_axis(ax, which="x")
    pl.DataFrame(rows).write_csv(EVID / "fig9_shap_cases.csv")
    save(fig, "fig9_shap_cases")


def pdp_plot():
    d = pl.read_csv(XAI / "m1_pdp.csv")
    sample = pl.read_csv(XAI / "m1_pdp_sample_values.csv")
    names = [("leverage_ratio", "Tier 1 capital/avg assets (%)"), ("noncurrent_loans", "Noncurrent/loans (%)"),
             ("roa_ttm", "ROA 4q (%)"), ("funding_cost_ttm_assets", "Funding cost TTM/assets (%)")]
    fig, axes = plt.subplots(1, 4, figsize=(6.6, 2.35), layout="constrained")
    for ax, (f, lab) in zip(axes, names, strict=True):
        g = d.filter(c("feature") == f)
        ax.plot(g["value"], g["mean_score"] * 100, color=NAVY, lw=1.2)
        q = np.quantile(sample[f].drop_nulls().to_numpy(), np.linspace(.1, .9, 9))
        ax.plot(q, np.full(len(q), ax.get_ylim()[0]), "|", color=GRAY, ms=6)
        ax.set_xlabel(lab, fontsize=8.5)
        ax.tick_params(labelsize=8)
        comma_axis(ax)
    axes[0].set_ylabel("Mean M1 score (%)", fontsize=8.5)
    d.write_csv(EVID / "fig10_pdp.csv")
    save(fig, "fig10_pdp")


def wf_xai():
    w = pl.read_csv(XAI / "h1_2025_shap_global.csv").head(8)
    pe, pw = pl.read_csv(XAI / "m1_pdp.csv"), pl.read_csv(XAI / "h1_2025_pdp.csv")
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.5), layout="constrained", width_ratios=[1.5, 1, 1])
    y = np.arange(w.height)
    left = np.zeros(w.height)
    for col, lab, color in [(m, n, k) for m, n, k in (("iRF", "iRF", NAVY), ("LR", "Logistic", TEAL), ("XGB", "XGBoost", GRAY)) if m in w.columns]:
        v = w[col].to_numpy() * 100
        ax[0].barh(y, v, left=left, color=color, height=.6, label=lab)
        left += v
    ax[0].set_yticks(y, [LABEL.get(f, f) for f in w["feature"]], fontsize=6.8)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("Mean |SHAP| (pp)", fontsize=7.5)
    ax[0].legend(frameon=False, fontsize=6.5, loc="lower right")
    ax[0].set_title("A. H1 (annual refit), fit 2025", fontsize=8)
    for a, (f, lab) in zip(ax[1:], [("leverage_ratio", "Tier 1 capital/assets (%)"), ("roa_ttm", "ROA 4q (%)")], strict=True):
        for t, name, color, ls in [(pe, "M1", NAVY, "-"), (pw, "H1", RUST, "--")]:
            g = t.filter(c("feature") == f)
            v, m = g["value"].to_numpy(), g["mean_score"].to_numpy()
            a.plot(v, m / np.interp(np.median(v), v, m), color=color, ls=ls, lw=1.1, label=name)
        a.axhline(1, color=GRAY, lw=.5, ls=":")
        a.set_xlabel(lab, fontsize=7.5)
        a.tick_params(labelsize=7)
        comma_axis(a)
    ax[1].set_ylabel("Mean score / score at median", fontsize=7.5)
    comma_axis(ax[0], which="x")
    ax[1].set_title("B. PDP comparison", fontsize=8)
    ax[2].legend(frameon=False, fontsize=6.5)
    w.write_csv(EVID / "figA2_wf_shap.csv")
    save(fig, "figA2_wf_xai")


def caught_missed():
    """Mean probability-scale attribution for test positives inside vs outside the quarterly top-1% list."""
    t = pl.read_csv(XAI / "m1_shap_caught_missed.csv")
    w = (t.pivot(on="top1", index="feature", values="mean_phi").rename({"true": "caught", "false": "missed"})
         .sort(pl.col("caught").abs(), descending=True).head(8))
    w.write_csv(EVID / "fig11_caught_missed.csv")
    n = {r["top1"]: (r["rows"], r["banks"]) for r in t.select("top1", "rows", "banks").unique().iter_rows(named=True)}
    fig, ax = plt.subplots(figsize=(6.3, 2.7), layout="constrained")
    y = np.arange(w.height)
    ax.barh(y - .19, w["caught"] * 100, height=.36, color=RUST, label=f"Caught ({n[True][0]} obs., {n[True][1]} banks)")
    ax.barh(y + .19, w["missed"] * 100, height=.36, color=TEAL, label=f"Missed ({n[False][0]} obs., {n[False][1]} banks)")
    ax.axvline(0, color="black", lw=.5)
    ax.set(yticks=y, yticklabels=[LABEL.get(f, f) for f in w["feature"]], xlabel="Mean contribution to M1 score (pp)")
    ax.invert_yaxis(); ax.legend(frameon=False, loc="lower right", fontsize=8)
    comma_axis(ax, which="x")
    save(fig, "fig11_caught_missed")


def architecture():
    """Pipeline overview: layers, artefacts and where each group of gates runs."""
    from matplotlib.patches import FancyBboxPatch
    boxes = [("API FDIC", "3 tables", GRAY), ("Raw", "JSON gzip\nSHA-256", GRAY), ("Typed", "Parquet Zstd\nby quarter", NAVY),
             ("Quality", "EDA, field\nrules", NAVY), ("Panel", "1-quarter lag\n4-quarter label", NAVY),
             ("Features", "63: levels,\ndynamics, peers", TEAL), ("Models", "forward folds, lock,\nsingle test", RUST)]
    gates = {1: "complete,\nresumable", 4: "no look-ahead,\nengine parity", 6: "train-only preprocessing,\nlock, reproduction"}
    fig, ax = plt.subplots(figsize=(7.2, 1.55))
    ax.set(xlim=(0, len(boxes) * 1.42), ylim=(-.95, 1.05)); ax.axis("off")
    for k, (head, body, color) in enumerate(boxes):
        x = k * 1.42
        ax.add_patch(FancyBboxPatch((x + .05, 0), 1.2, .95, boxstyle="round,pad=0.02,rounding_size=0.06", fc=color, ec="none"))
        ax.text(x + .65, .74, head, ha="center", va="center", color="white", fontsize=8.5)
        ax.text(x + .65, .33, body, ha="center", va="center", color="white", fontsize=7, linespacing=1.15)
        if k < len(boxes) - 1:
            ax.annotate("", xy=(x + 1.46, .48), xytext=(x + 1.26, .48), arrowprops=dict(arrowstyle="-|>", color="#333", lw=.8))
        if k in gates:
            ax.text(x + .65, -.52, "gate: " + gates[k], ha="center", va="center", fontsize=6.6, color=RUST, linespacing=1.1)
            ax.plot([x + .65, x + .65], [-.18, -.02], color=RUST, lw=.8)
    save(fig, "fig0_architecture")


def eda_figures():
    """Initial EDA in the report style (src/eda.py, the same functions as the notebook)."""
    import eda
    for name, fn in (("eda_events", eda.events), ("eda_quality", eda.quality)):
        fig, table = fn()
        table.write_csv(EVID / f"{name}.csv")
        save(fig, name)


def model_grid():
    """Mean fold AP (2008H1–2009H2) of every learner × candidate feature set; M1's three component choices boxed."""
    from matplotlib.patches import Rectangle
    t = pl.read_csv(B3 / "model_grid.csv")
    g = t.group_by("feature_set", "learner").agg(pl.col("AP").mean(), pl.col("AP").std().alias("sd"), pl.col("constant").sum())
    g.write_csv(EVID / "fig12_model_grid.csv")
    sets = ["CAMELS 7", "Lớp mức (30)", "Mức + động thái", "Toàn bộ 63", "Lọc đơn biến top 20", "L1 (C = 0,1)", "RF top 15", "RF top 25", "RF top 40"]
    learners = ["LR", "LinearSVC", "iRF", "RF", "XGB", "HGB"]
    M = np.array([[g.filter((pl.col("feature_set") == s) & (pl.col("learner") == m))["AP"].item() for m in learners] for s in sets])
    fig, ax = plt.subplots(figsize=(6.3, 3.3), layout="constrained")
    im = ax.imshow(M, cmap="Blues", vmin=M.min() - .05, vmax=M.max() + .02, aspect="auto")
    for i in range(len(sets)):
        for j in range(len(learners)):
            ax.text(j, i, vn(M[i, j], 3), ha="center", va="center", fontsize=7.5, color="white" if M[i, j] > M.max() - .12 else "#222")
    for s, m in (("RF top 15", "iRF"), ("L1 (C = 0,1)", "LR"), ("RF top 40", "XGB")):
        ax.add_patch(Rectangle((learners.index(m) - .5, sets.index(s) - .5), 1, 1, fill=False, ec=RUST, lw=1.6))
    ax.set(xticks=range(len(learners)), yticks=range(len(sets)))
    ax.set_xticklabels(["Logistic", "LinearSVC", "iRF", "RF", "XGBoost", "HGB"])
    ax.set_yticklabels(["CAMELS 7", "Levels (30)", "Levels + dynamics", "All 63", "Univariate filter top 20", "L1 (C = 0.1)", "RF top 15", "RF top 25", "RF top 40"])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=.8, label="Mean AP over 4 folds")
    comma_axis(cb.ax, which="y")
    save(fig, "fig12_model_grid")


if __name__ == "__main__":
    timeline()
    storage()
    processing()
    calibration(oot_ranking())
    cost_curves()
    drift()
    shap_global()
    shap_cases()
    pdp_plot()
    wf_xai()
    caught_missed()
    eda_figures()
    architecture()
    model_grid()
    print(sorted(p.name for p in OUT.glob("*.pdf")))
