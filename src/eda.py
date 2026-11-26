"""Part 2 · Initial EDA figures in the report style (shared by the notebook and report/build_figures.py).

events():  failures per year coloured by their role in the split design, and why banks leave the panel.
quality(): how many Financials fields have each problem per period, and which report forms banks file each year.
Each function returns (figure, table of the plotted numbers). Read-only.
"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

import common
import panel

c = pl.col
NAVY, TEAL, GRAY, RUST, LIGHT = "#1D3557", "#287D8E", "#7A8188", "#B5523B", "#C9CDD2"
STYLE = {"font.family": "STIX Two Text", "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5,
         "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "savefig.facecolor": "white",
         "pdf.fonttype": 42}
# Balances that cannot be negative by definition (same list as the quality report, plus the fields cleaned in Part 2)
NONNEG = ["ASSET", "DEP", "DEPDOM", "LNLSGR", "LNLSNET", "SC", "CHBAL", "LIAB", "LIABEQ", "ERNAST", "DDT", "NTRTIME",
          "OTHBOR", "FREPP", "LNRE", "LNCI", "LNCON", "SCHA", "SCAF", "ORE", "INTAN", "NCLNLS", "LNATRES", "DEPUNINS"]
ROLE = [("History only", 1984, 2001, LIGHT), ("Train", 2002, 2009, NAVY), ("Gap", 2010, 2010, "#E6E8EB"),
        ("Validation", 2011, 2011, TEAL), ("Gap", 2012, 2012, "#E6E8EB"), ("Test", 2013, 2025, RUST)]
EXIT = {"merger_or_acquisition": ("Merger, acquisition", GRAY), "failure": ("Failure", RUST),
        "assistance_exit": ("Assistance", "#D9A441"), "closure_unverified": ("Closure, unverified", LIGHT),
        "exit_unknown": ("Unknown", "#E6E8EB")}
FORMS = [("032–034 (old forms)", [32, 33, 34], LIGHT), ("031/041", [31, 41], NAVY), ("051", [51], TEAL),
         ("TFR (savings institutions)", [100], RUST)]


def comma(ax, which="y"):
    from matplotlib.ticker import FuncFormatter
    for k, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
        if k in which:
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))


def financials():
    files = sorted((common.ROOT / "data/interim/financials").glob("REPDTE=*.parquet"))
    return pl.scan_parquet(files, hive_partitioning=False).with_columns(year=c("REPDTE").str.slice(0, 4).cast(pl.Int32))


def events():
    fail = pl.read_parquet(common.ROOT / "data/interim/failures.parquet").filter(c("RESTYPE") == "FAILURE")
    per_year = (fail.with_columns(year=c("FAILDATE").str.strptime(pl.Date, "%m/%d/%Y").dt.year())
                .group_by("year").len("failures").filter(c("year").is_between(1984, 2025)).sort("year"))
    exits = (panel.exit_table().filter(c("exit_class") != "none_observed")
             .with_columns(year=c("last_rd").dt.year()).filter(c("year").is_between(1984, 2025))
             .group_by("year", "exit_class").len("banks").sort("year"))
    with plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), layout="constrained")
        years = per_year["year"].to_numpy()
        for label, lo, hi, color in ROLE:
            ix = (years >= lo) & (years <= hi)
            total = int(per_year["failures"].to_numpy()[ix].sum())
            a.bar(years[ix], per_year["failures"].to_numpy()[ix], color=color, width=.8,
                  label=f"{label}" if label != "Gap" or lo == 2010 else None)
            if label != "Gap":
                top = per_year["failures"].to_numpy()[ix].max()
                a.text((lo + hi) / 2, top + 12, f"{total:,}", ha="center", fontsize=7.5, color="#333")
        a.set(title="A. Failures by year and role in the split", ylabel="Failures", xlim=(1983, 2026))
        a.legend(frameon=False, loc="upper right")
        comma(a)
        bottom = np.zeros(2025 - 1984 + 1)
        grid = np.arange(1984, 2026)
        for cls, (label, color) in EXIT.items():
            v = exits.filter(c("exit_class") == cls)
            h = np.zeros_like(bottom)
            h[v["year"].to_numpy() - 1984] = v["banks"].to_numpy()
            b.bar(grid, h, bottom=bottom, color=color, width=.8, label=label)
            bottom += h
        b.set(title="B. Banks leaving the panel by reason", ylabel="Banks", xlim=(1983, 2026))
        b.legend(frameon=False, loc="upper right")
        comma(b)
    table = exits.pivot(on="exit_class", index="year", values="banks").join(per_year, on="year", how="full", coalesce=True).sort("year")
    return fig, table


def quality():
    fin = financials()
    numeric = [k for k, v in fin.collect_schema().items() if v.is_numeric() and k not in ("CERT", "CALLFORM", "year")]
    period = (pl.when(c("year") <= 1993).then(pl.lit("1984–1993")).when(c("year") <= 2001).then(pl.lit("1994–2001"))
              .when(c("year") <= 2009).then(pl.lit("2002–2009")).when(c("year") <= 2012).then(pl.lit("2010–2012"))
              .otherwise(pl.lit("2013–2026")))
    share = (fin.with_columns(period=period).group_by("period")
             .agg(*[c(f).is_null().mean().alias(f"null|{f}") for f in numeric],
                  *[(c(f) < 0).sum().alias(f"neg|{f}") for f in NONNEG if f in numeric]).collect().sort("period"))
    rows = []
    for r in share.iter_rows(named=True):
        nulls = np.array([r[f"null|{f}"] for f in numeric])
        rows.append(dict(period=r["period"], absent=int((nulls > .5).sum()), partial=int(((nulls > .005) & (nulls <= .5)).sum()),
                         negative=int(sum(r[k] > 0 for k in r if k.startswith("neg|")))))
    counts = pl.DataFrame(rows)
    forms = (fin.with_columns(c("CALLFORM").cast(pl.Int64)).group_by("year", "CALLFORM").len("rows").collect()
             .with_columns(share=c("rows") / c("rows").sum().over("year")).sort("year"))
    with plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained", gridspec_kw={"width_ratios": [1, 1.15]})
        x = np.arange(counts.height)
        for k, (col, label, color) in enumerate((("absent", "Missing > 50% (not reported)", GRAY), ("partial", "Missing 0.5–50%", TEAL),
                                                 ("negative", "Negatives in non-negative items", RUST))):
            bars = a.bar(x + (k - 1) * .27, counts[col], width=.27, color=color, label=label)
            a.bar_label(bars, fontsize=7, padding=1)
        a.set(xticks=x, title=f"A. Fields (of {len(numeric)} numeric) with each problem", ylabel="Fields")
        a.set_xticklabels(counts["period"], fontsize=7.5)
        a.set_ylim(0, counts.select(pl.max_horizontal("absent", "partial", "negative")).max().item() * 1.3)
        a.legend(frameon=False, loc="upper right", fontsize=7.5)
        years = np.arange(1984, 2027)
        bottom = np.zeros(len(years))
        for label, codes, color in FORMS:
            v = forms.filter(c("CALLFORM").is_in(codes)).group_by("year").agg(c("share").sum())
            h = np.zeros(len(years))
            h[v["year"].to_numpy() - 1984] = v["share"].to_numpy() * 100
            b.fill_between(years, bottom, bottom + h, step="mid", color=color, label=label, linewidth=0)
            bottom += h
        b.axvline(2002, color="#333", lw=.8, ls="--")
        b.text(2002.4, 103, "train from 2002", fontsize=7.5, va="bottom")
        b.set(title="B. Reports by form", ylabel="% of reports in year", xlim=(1984, 2026), ylim=(0, 112))
        b.tick_params(axis="x", pad=1)
        b.legend(frameon=False, loc="upper center", fontsize=7.5, ncol=2, bbox_to_anchor=(.5, -.12))
    return fig, counts
