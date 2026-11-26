"""Part 2 · Automated data-quality report on the full Financials panel (1984Q1–2026Q2), Failures and Institutions.

Coverage by field and quarter (missing, zero, negative, extremes), accounting consistency, panel continuity, matching
of failure events to reports, a record-level YTD-versus-quarterly check, and a summary table issue → evidence →
affected rows/banks → cause → handling. Read-only: nothing here changes the data. Figures go to
outputs/quality/figures; the full text report to outputs/quality/report.txt.
"""
from contextlib import redirect_stdout
from datetime import date
import sys

import numpy as np
import polars as pl

import common
from acquire import CFG, FIN_FIELDS, FULL_SCOPE, MANIFEST_SMALL, P, completeness, load_json

OUT = common.OUTPUTS / "quality"


def run(show=False):
    """Run every check; returns the main tables. With show=True the figures are also displayed."""
    comp = completeness()
    man_small = load_json(MANIFEST_SMALL)
    assert comp["complete"].all() and comp["raw_sha_ok"].all() and comp["typed_sha_ok"].all(), "verified download first"
    assert all(man_small.get(t, {}).get("complete") for t in ("failures", "institutions"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    # The full text report goes to outputs/quality/report.txt; the notebook shows the summary tables.
    with open(OUT / "report.txt", "w") as log, redirect_stdout(sys.stdout if show else log):
        # setup: tables, plotting style, safe ratio
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mtick
        from matplotlib.colors import LinearSegmentedColormap
        import seaborn as sns

        FIG_DIR = OUT / "figures"
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        COL = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "red": "#e34948",
               "text": "#0b0b0b", "text2": "#52514e", "muted": "#8a8984", "grid": "#e6e5e1",
               "surface": "#fcfcfb", "band": "#efeeea", "nodata": "#d6d5d0"}
        SEQ_CMAP = LinearSegmentedColormap.from_list(
            "seq_blue", ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
        DIV_CMAP = LinearSegmentedColormap.from_list("div_blue_red", ["#184f95", "#6da7ec", "#f0efec", "#ec835a", "#b52f2f"])
        CRISES = [(1984, 1993.99, "1984–1993"), (2008, 2014.99, "2008–2014"), (2023, 2023.99, "2023")]
        sns.set_theme(style="whitegrid", context="notebook")
        plt.rcParams.update({
            "figure.facecolor": COL["surface"], "axes.facecolor": COL["surface"], "savefig.facecolor": COL["surface"],
            "axes.edgecolor": COL["grid"], "axes.labelcolor": COL["text2"], "axes.titlecolor": COL["text"],
            "axes.titlesize": 12, "axes.titlepad": 16, "axes.titleweight": "semibold", "axes.titlelocation": "left",
            "axes.labelsize": 10, "xtick.color": COL["text2"], "ytick.color": COL["text2"], "xtick.labelsize": 9,
            "ytick.labelsize": 9, "grid.color": COL["grid"], "grid.linewidth": 0.6, "axes.spines.top": False,
            "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 9,
            "savefig.dpi": 150, "savefig.bbox": "tight", "figure.dpi": 100})

        def shade_crises(ax, label: bool = True) -> None:
            for a, b, name in CRISES:
                ax.axvspan(a, b + 0.01, color=COL["band"], zorder=0, lw=0)
                if label:
                    ax.text((a + b) / 2, 1.0, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                            fontsize=8, color=COL["muted"])

        def finish(fig, name: str, source: str, y: float = -0.02) -> None:
            fig.text(0.0, y, f"Source: {source}. Figure: {name}.png", fontsize=8, color=COL["muted"], ha="left")
            fig.savefig(FIG_DIR / f"{name}.png")
            plt.show() if show else plt.close(fig)

        def safe_ratio(num: pl.Expr, den: pl.Expr) -> pl.Expr:
            # temporary descriptive ratio: undefined (null) when the denominator is not positive
            return pl.when(den > 0).then(num / den).otherwise(None)

        FIN = (pl.read_parquet(P["interim"] / "financials" / "*.parquet")
                 .with_columns(rd=pl.col("REPDTE").str.strptime(pl.Date, "%Y%m%d"))
                 .with_columns(year=pl.col("rd").dt.year(), qtr=pl.col("rd").dt.quarter(),
                               qi=pl.col("rd").dt.year() * 4 + pl.col("rd").dt.quarter() - 1)
                 .with_columns(t=pl.col("year") + (pl.col("qtr") - 1) / 4))
        FAIL = (pl.read_parquet(P["interim"] / "failures.parquet")
                  .with_columns(fd=pl.col("FAILDATE").str.strptime(pl.Date, "%m/%d/%Y")))
        INST = pl.read_parquet(P["interim"] / "institutions.parquet")
        FIELDS_EDA = [f for f in FIN_FIELDS if f not in ("CERT", "REPDTE")]
        NUM_EDA = [f for f in FIELDS_EDA if FIN.schema[f] == pl.Float64]
        D0, D1 = FULL_SCOPE[0], FULL_SCOPE[-1]
        SRC = "FDIC BankFind API (Financials, Failures, Institutions), own calculations"
        print(f"FIN: {FIN.height:,} rows x {len(FIELDS_EDA)} fields, {FIN['CERT'].n_unique():,} CERTs, {D0} … {D1}")

        # banks reporting per quarter
        banks = FIN.group_by("t").agg(pl.len().alias("banks")).sort("t")
        fig, ax = plt.subplots(figsize=(10, 3.8))
        shade_crises(ax)
        ax.plot(banks["t"], banks["banks"], color=COL["blue"])
        for row in (banks.row(0, named=True), banks.row(-1, named=True)):
            ax.annotate(f"{row['banks']:,}", (row["t"], row["banks"]), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=9, color=COL["text"])
        ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
        ax.set(title="Number of banks filing a Call Report per quarter", ylabel="banks")
        ax.set_ylim(0, banks["banks"].max() * 1.12)
        finish(fig, "eda_01_banks_per_quarter", SRC)
        jumps = banks.with_columns(chg=pl.col("banks").pct_change()).filter(pl.col("chg").abs() > 0.03)
        print("quarter-on-quarter changes > 3 %:", jumps.rows() or "none",
              "| largest absolute change:", banks.with_columns(chg=pl.col("banks").pct_change()).select(pl.col("chg").abs().max().round(4)).item())

        # failure and assistance events per year
        FAIL_W = FAIL.filter((pl.col("fd") >= date(1984, 1, 1)) & (pl.col("fd") <= D1))
        out_w = FAIL.filter(pl.col("fd") > D1)
        ev = (FAIL_W.group_by(pl.col("fd").dt.year().alias("year"))
                    .agg((pl.col("RESTYPE") == "FAILURE").sum().alias("FAILURE"), (pl.col("RESTYPE") == "ASSISTANCE").sum().alias("ASSISTANCE")))
        bank_y = FIN.group_by("year").agg(pl.col("CERT").n_unique().alias("banks"))
        ev = (bank_y.join(ev, on="year", how="left").fill_null(0).sort("year")
                    .with_columns(rate=pl.col("FAILURE") / pl.col("banks")))
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
        shade_crises(ax1)
        ax1.bar(ev["year"], ev["FAILURE"], width=0.8, color=COL["blue"], label="Failure", edgecolor=COL["surface"], linewidth=1)
        ax1.bar(ev["year"], ev["ASSISTANCE"], bottom=ev["FAILURE"], width=0.8, color=COL["orange"], label="Assistance",
                edgecolor=COL["surface"], linewidth=1)
        peak = ev.with_columns(tot=pl.col("FAILURE") + pl.col("ASSISTANCE")).sort("tot", descending=True).row(0, named=True)
        ax1.annotate(f"{peak['year']}: {peak['tot']}", (peak["year"], peak["tot"]), xytext=(8, 0), textcoords="offset points",
                     va="center", fontsize=9, color=COL["text"])
        ax1.set_ylim(0, peak["tot"] * 1.12)
        ax1.set(title="FDIC failure and assistance events per year (1984 – 2026Q2)", ylabel="events")
        ax1.legend(loc="upper right", ncols=2)
        shade_crises(ax2, label=False)
        ax2.plot(ev["year"], ev["rate"], color=COL["blue"], marker="o", markersize=4)
        ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=1))
        ax2.set(title="Failure events / banks reporting that year", ylabel="rate")
        ax2.annotate("2026: two quarters only", (2026, ev.filter(pl.col("year") == 2026)["rate"].item()), xytext=(-10, 14),
                     textcoords="offset points", ha="right", fontsize=8, color=COL["muted"])
        fig.tight_layout()
        finish(fig, "eda_02_failures_per_year", "FDIC BankFind API (Failures, Financials), own calculations")
        print(f"events in window: FAILURE {ev['FAILURE'].sum():,}, ASSISTANCE {ev['ASSISTANCE'].sum():,}; "
              f"events after {D1} excluded: {out_w.height} ({out_w['FAILDATE'].to_list()})")
        print("pooled failure rate (events / bank-years):", round(ev["FAILURE"].sum() / ev["banks"].sum(), 5))

        # entries and exits
        life = FIN.group_by("CERT").agg(pl.col("rd").min().alias("first"), pl.col("rd").max().alias("last"), pl.len().alias("n_reports"))
        ent = life.filter(pl.col("first") > D0).group_by(pl.col("first").dt.year().alias("year")).agg(pl.len().alias("entries"))
        ex = life.filter(pl.col("last") < D1).group_by(pl.col("last").dt.year().alias("year")).agg(pl.len().alias("exits"))
        flow = (pl.DataFrame({"year": list(range(D0.year, D1.year + 1))}).join(ent, on="year", how="left")
                  .join(ex, on="year", how="left").fill_null(0))
        fig, ax = plt.subplots(figsize=(10, 4))
        shade_crises(ax)
        ax.bar(flow["year"], flow["entries"], width=0.8, color=COL["aqua"], label="entries (first report)")
        ax.bar(flow["year"], -flow["exits"].cast(pl.Int64), width=0.8, color=COL["orange"], label="exits (last report)")
        ax.axhline(0, color=COL["text2"], lw=0.8)
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{abs(v):,.0f}"))
        ax.set(title="Banks entering and leaving the panel per year (1984: Q2–Q4 only; 2026: Q1 only)", ylabel="banks")
        ax.legend(loc="upper right", ncols=2)
        finish(fig, "eda_03_entries_exits", SRC)
        print(f"CERTs {life.height:,}: left-censored (first = {D0}) {life.filter(pl.col('first') == D0).height:,}; "
              f"right-censored (last = {D1}) {life.filter(pl.col('last') == D1).height:,}; exits {flow['exits'].sum():,}; "
              f"FAILURE events in window {ev['FAILURE'].sum():,}")

        # asset-size distribution
        qs = (FIN.filter(pl.col("ASSET") > 0).group_by("t")
                 .agg([(pl.col("ASSET") * 1000).quantile(p).alias(f"p{int(p*100)}") for p in (0.1, 0.25, 0.5, 0.75, 0.9)]).sort("t"))
        fig, ax = plt.subplots(figsize=(10, 4))
        shade_crises(ax)
        ax.fill_between(qs["t"], qs["p10"], qs["p90"], color="#cde2fb", lw=0, label="10th–90th percentile")
        ax.fill_between(qs["t"], qs["p25"], qs["p75"], color="#86b6ef", lw=0, label="25th–75th percentile")
        ax.plot(qs["t"], qs["p50"], color=COL["blue"], label="median")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v/1e6:,.0f}M" if v < 1e9 else f"${v/1e9:,.0f}B"))
        ax.set(title="Distribution of total assets across banks (nominal USD, log scale)", ylabel="total assets")
        ax.legend(loc="upper left", ncols=3)
        finish(fig, "eda_04_asset_size", SRC)
        last = qs.row(-1, named=True)
        print(f"{D1}: median ${last['p50']/1e6:,.0f}M, p90/p50 = {last['p90']/last['p50']:.1f}; "
              f"max ASSET = ${FIN.filter(pl.col('rd') == D1)['ASSET'].max()*1000/1e9:,.0f}B")

        # bank age and de novo share
        age = (FIN.select("CERT", "rd", "year", est=pl.col("ESTYMD").cast(pl.Int64).cast(pl.String).str.strptime(pl.Date, "%Y%m%d", strict=False))
                  .with_columns(age_y=(pl.col("rd") - pl.col("est")).dt.total_days() / 365.25))
        print(f"ESTYMD null/unparseable: {age['est'].null_count():,}; established after REPDTE: {(age['age_y'] < 0).sum():,}; "
              f"earliest ESTYMD: {age['est'].min()}")
        denovo = (age.with_columns(period=(pl.col("year") // 5 * 5)).group_by("period")
                     .agg(pl.len().alias("rows"), (pl.col("age_y") < 3).mean().round(4).alias("share_age_lt_3y")).sort("period"))
        print(denovo)

        # missing share by field and year
        null_y = FIN.group_by("year").agg([pl.col(f).is_null().mean().alias(f) for f in FIELDS_EDA]).sort("year")
        fig, ax = plt.subplots(figsize=(11, 13))
        sns.heatmap(null_y.select(FIELDS_EDA).to_numpy().T, ax=ax, cmap=SEQ_CMAP, vmin=0, vmax=1, linewidths=0.4,
                    linecolor=COL["surface"], xticklabels=null_y["year"].to_list(), yticklabels=FIELDS_EDA,
                    cbar_kws={"label": "share of all rows that are null", "shrink": 0.4, "format": mtick.PercentFormatter(1.0)})
        ax.grid(False); ax.tick_params(axis="y", labelsize=7); ax.tick_params(axis="x", labelsize=7, rotation=90)
        ax.set(title=f"Missing values by field and year ({len(FIELDS_EDA)} Financials fields, keys excluded)")
        finish(fig, "eda_05_missing_heatmap", SRC)

        # missing share by quarter (jumps between adjacent quarters)
        null_q = FIN.group_by("REPDTE").agg([pl.col(f).is_null().mean().alias(f) for f in FIELDS_EDA]).sort("REPDTE")
        long_q = null_q.unpivot(index="REPDTE", variable_name="field", value_name="null_share").sort("field", "REPDTE")
        jumps_q = (long_q.with_columns(prev=pl.col("null_share").shift(1).over("field"))
                         .with_columns(delta=pl.col("null_share") - pl.col("prev"))
                         .filter(pl.col("delta").abs() >= 0.10)
                         .with_columns(pl.col("prev", "null_share", "delta").round(3)))
        print(f"quarter-to-quarter jumps in null share >= 10 pp: {jumps_q.height} (field, quarter)")
        print(jumps_q.group_by("REPDTE").agg(pl.col("field").sort().str.join(", ").alias("fields"), pl.len().alias("n")).sort("REPDTE"))
        jf = jumps_q["field"].unique().sort().to_list()
        zoom = null_q.filter(pl.col("REPDTE") <= "19951231")
        fig, ax = plt.subplots(figsize=(12, 0.32 * len(jf) + 1.8))
        sns.heatmap(zoom.select(jf).to_numpy().T, ax=ax, cmap=SEQ_CMAP, vmin=0, vmax=1, linewidths=0.3, linecolor=COL["surface"],
                    xticklabels=[f"{s[:4]}Q{(int(s[4:6]) - 1) // 3 + 1}" for s in zoom["REPDTE"]], yticklabels=jf,
                    cbar_kws={"label": "share null", "shrink": 0.7, "format": mtick.PercentFormatter(1.0)})
        ax.grid(False); ax.tick_params(axis="x", labelsize=6.5, rotation=90); ax.tick_params(axis="y", labelsize=8)
        ax.set(title="Null share by quarter, 1984Q1–1995Q4, fields with a >= 10 pp quarter-to-quarter jump")
        finish(fig, "eda_05b_missing_by_quarter_zoom", SRC)
        dep84 = (FIN.filter(pl.col("year") == 1984).group_by("REPDTE", "BKCLASS")
                    .agg(pl.len().alias("rows"), pl.col("DEPUNINS").is_null().mean().round(3).alias("DEPUNINS_null"),
                         pl.col("DEPINS").is_null().mean().round(3).alias("DEPINS_null"))
                    .pivot(on="REPDTE", index="BKCLASS", values="DEPUNINS_null").sort("BKCLASS"))
        print("DEPUNINS null share in 1984 by BKCLASS (columns = REPDTE):"); print(dep84)

        # zero share among observed values
        zero_y = (FIN.group_by("year").agg([((pl.col(f) == 0).sum() / pl.col(f).is_not_null().sum()).alias(f) for f in NUM_EDA])
                     .sort("year"))
        z_fields = [f for f in NUM_EDA if (zero_y[f].fill_nan(None).max() or 0) > 0.2]
        zmat = zero_y.select(z_fields).to_numpy().T.astype(float)
        fig, ax = plt.subplots(figsize=(11, 0.33 * len(z_fields) + 1.6))
        ax.patch.set_facecolor(COL["nodata"]); ax.patch.set_hatch("///"); ax.patch.set_edgecolor("#bdbcb6")
        sns.heatmap(zmat, mask=np.isnan(zmat), ax=ax, cmap=SEQ_CMAP, vmin=0, vmax=1, linewidths=0.4, linecolor=COL["surface"],
                    xticklabels=zero_y["year"].to_list(), yticklabels=z_fields,
                    cbar_kws={"label": "zeros / non-null values", "shrink": 0.6, "format": mtick.PercentFormatter(1.0)})
        ax.grid(False); ax.tick_params(axis="y", labelsize=8); ax.tick_params(axis="x", labelsize=7, rotation=90)
        ax.set(title="Share of exact zeros among observed values (hatched grey = field 100 % null that year)")
        finish(fig, "eda_06_zero_heatmap", SRC)

        # coverage profile per field
        nonnull_q = FIN.group_by("REPDTE").agg([pl.col(f).is_not_null().mean().alias(f) for f in FIELDS_EDA]).sort("REPDTE")
        prof = []
        for f in FIELDS_EDA:
            s, nn = FIN[f], nonnull_q[f]
            rec = {"field": f, "first_q_any": nonnull_q.filter(nn > 0)["REPDTE"].min(),
                   "first_q_50pct": nonnull_q.filter(nn >= 0.5)["REPDTE"].min(), "last_q_any": nonnull_q.filter(nn > 0)["REPDTE"].max(),
                   "null_%": round(100 * s.null_count() / FIN.height, 2)}
            if f in NUM_EDA:
                obs = s.drop_nulls()
                rec.update({"zero_%obs": round(100 * float((obs == 0).mean()), 2), "neg_%obs": round(100 * float((obs < 0).mean()), 3),
                            "neg_rows": int((obs < 0).sum()), "min": float(obs.min()), "max": float(obs.max())})
            prof.append(rec)
        PROFILE = pl.DataFrame(prof)
        with pl.Config(tbl_rows=100, tbl_cols=12):
            print(PROFILE)

        # accounting anomalies and structural extremes
        STOCKS = ["ASSET", "DEP", "DEPDOM", "LNLSGR", "LNLSNET", "SC", "CHBAL", "LIAB", "LIABEQ", "ERNAST", "DDT", "NTRTIME",
                  "OTHBOR", "FREPP", "LNRE", "LNCI", "LNCON", "SCHA", "SCAF"]
        COMPONENTS = ["DEP", "DEPDOM", "LNLSGR", "LNLSNET", "SC", "CHBAL", "LIAB", "ERNAST", "DDT", "NTRTIME", "OTHBOR", "EQ"]
        BOUNDED_PCT = ["EQV", "NCLNLSR", "NPERFV", "LNATRESR"]          # shares of a total: |x| > 100 % is impossible by definition
        UNBOUNDED_PCT = ["ROA", "ROAQ", "ROAPTX", "ROE", "ROEQ", "NIMY", "NIMYQ", "RBC1AAJ", "RBC1RWAJ", "RBCRWAJ", "IDT1RWAJR",
                         "IDT1CER", "LNLSDEPR", "INTEXPYQ", "ELNATRY"]     # can exceed 100 % legitimately (small denominators)
        rows, masks = [], []
        def add(name, expr, kind):
            n = FIN.filter(expr); rows.append({"check": name, "kind": kind, "rows": n.height, "CERTs": n["CERT"].n_unique()}); masks.append(expr)
        for f in STOCKS:
            add(f"{f} < 0", pl.col(f) < 0, "negative stock")
        for f in COMPONENTS:
            add(f"{f} > ASSET (+1)", (pl.col("ASSET") > 0) & (pl.col(f) > pl.col("ASSET") + 1), "component > total")
        add("ASSET <= 0", pl.col("ASSET") <= 0, "negative stock")
        for f in BOUNDED_PCT:
            add(f"|{f}| > 100 %", pl.col(f).abs() > 100, "bounded ratio out of range")
        STRUCT = pl.DataFrame(rows).filter(pl.col("rows") > 0).sort("rows", descending=True)
        with pl.Config(tbl_rows=60):
            print(STRUCT)
        print("checks with zero violations:", [r["check"] for r in rows if r["rows"] == 0])
        ANY_STRUCT = pl.any_horizontal(*[m.fill_null(False) for m in masks])
        u = FIN.filter(ANY_STRUCT)
        print(f"rows failing at least one structural check: {u.height:,} in {u['CERT'].n_unique():,} CERTs")
        print("LIAB > ASSET rows that also have EQ < 0:", FIN.filter((pl.col("LIAB") > pl.col("ASSET") + 1)).select((pl.col("EQ") < 0).mean().round(4)).item(),
              "| DEP > ASSET rows with EQ < 0:", FIN.filter((pl.col("DEP") > pl.col("ASSET") + 1)).select((pl.col("EQ") < 0).mean().round(4)).item())
        print("Unbounded FDIC ratios (can exceed 100 %): p99.9 and max of |x|")
        print(pl.DataFrame([{"field": f, "p99.9_abs": round(float(FIN[f].abs().quantile(0.999)), 2), "max_abs": round(float(FIN[f].abs().max()), 2),
                             "rows_abs_gt_100": int((FIN[f].abs() > 100).sum())} for f in UNBOUNDED_PCT]))

        # missingness by report form and bank class
        NOTABLE = PROFILE.filter(pl.col("null_%") > 0.5)["field"].to_list()
        cf = (FIN.group_by("CALLFORM").agg(pl.len().alias("rows"), pl.col("REPDTE").min().alias("first"), pl.col("REPDTE").max().alias("last"),
                                            *[pl.col(f).is_null().mean().alias(f) for f in NOTABLE]).sort("CALLFORM"))
        labels = [f"{int(c)} ({r:,}; {a[:4]}–{b[:4]})" for c, r, a, b in cf.select("CALLFORM", "rows", "first", "last").rows()]
        fig, ax = plt.subplots(figsize=(12, 0.45 * len(labels) + 3))
        sns.heatmap(cf.select(NOTABLE).to_numpy(), ax=ax, cmap=SEQ_CMAP, vmin=0, vmax=1, linewidths=0.4, linecolor=COL["surface"],
                    xticklabels=NOTABLE, yticklabels=labels, cbar_kws={"label": "share null", "shrink": 0.7, "format": mtick.PercentFormatter(1.0)})
        ax.grid(False); ax.tick_params(axis="x", labelsize=7.5, rotation=90); ax.tick_params(axis="y", labelsize=8)
        ax.set(title="Null share by CALLFORM code (rows; first–last year) for fields with > 0.5 % nulls", ylabel="CALLFORM")
        finish(fig, "eda_11_missing_by_callform", SRC)
        bk = FIN.group_by("BKCLASS").agg(pl.len().alias("rows"), *[pl.col(f).is_null().mean().round(3).alias(f) for f in NOTABLE[:12]]).sort("BKCLASS")
        with pl.Config(tbl_cols=16):
            print(bk)

        # fields missing together
        pat = (FIN.select([pl.col(f).is_null().alias(f) for f in NOTABLE]).group_by(NOTABLE).agg(pl.len().alias("rows"))
                  .sort("rows", descending=True))
        pat = pat.with_columns(null_fields=pl.concat_list([pl.when(pl.col(f)).then(pl.lit(f)).otherwise(None) for f in NOTABLE])
                                          .list.drop_nulls().list.join(", "))
        top = pat.filter(pl.col("null_fields") != "").select("rows", (pl.col("rows") / FIN.height * 100).round(2).alias("%rows"), "null_fields").head(12)
        with pl.Config(fmt_str_lengths=160, tbl_width_chars=200):
            print(f"rows with no null among these fields: {pat.filter(pl.col('null_fields') == '')['rows'].sum():,}"); print(top)

        # gaps between two reports of the same bank
        seq = (FIN.select("CERT", "qi", "rd").sort("CERT", "qi")
                  .with_columns(prev_qi=pl.col("qi").shift(1).over("CERT"), prev_rd=pl.col("rd").shift(1).over("CERT")))
        GAPS = seq.with_columns(gap_q=pl.col("qi") - pl.col("prev_qi") - 1).filter(pl.col("gap_q") > 0)
        print(f"internal gaps: {GAPS.height:,} in {GAPS['CERT'].n_unique():,} CERTs "
              f"({GAPS['CERT'].n_unique() / FIN['CERT'].n_unique():.2%} of CERTs); missing bank-quarters inside gaps: {GAPS['gap_q'].sum():,}")
        print(GAPS.group_by("gap_q").len().sort("gap_q").head(12))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.8))
        gl = GAPS.group_by("gap_q").len().sort("gap_q")
        ax1.bar(gl["gap_q"], gl["len"], color=COL["blue"], width=0.8)
        ax1.set(title="Gap length (missing quarters)", xlabel="quarters missing", ylabel="gaps (log)")
        gy = GAPS.group_by(pl.col("prev_rd").dt.year().alias("year")).len().sort("year")
        shade_crises(ax2)
        ax2.bar(gy["year"], gy["len"], color=COL["blue"], width=0.8)
        ax2.set(title="Gaps by year of the report before the gap", ylabel="gaps")
        fig.tight_layout()
        finish(fig, "eda_12_panel_gaps", SRC)
        print(GAPS.sort("gap_q", descending=True).select("CERT", "prev_rd", "rd", "gap_q").head(8))

        # last report versus the Institutions snapshot
        inst = INST.select("CERT", "ACTIVE", "CHANGEC1", end=pl.col("ENDEFYMD").str.strptime(pl.Date, "%m/%d/%Y", strict=False))
        lj = life.join(inst, on="CERT", how="left")
        print(f"CERTs in Financials without an Institutions record: {lj['ACTIVE'].null_count()}")
        print(f"ACTIVE = 1 but no {D1} report: {lj.filter((pl.col('ACTIVE') == 1) & (pl.col('last') < D1)).height}; "
              f"ACTIVE = 0 but has a {D1} report: {lj.filter((pl.col('ACTIVE') == 0) & (pl.col('last') == D1)).height}")
        exits = lj.filter(pl.col("last") < D1).with_columns(days_to_end=(pl.col("end") - pl.col("last")).dt.total_days())
        print(exits.select(pl.col("days_to_end").quantile(q).alias(f"q{int(q*100)}") for q in (0.01, 0.1, 0.5, 0.9, 0.99)))
        print("exits without a parseable ENDEFYMD:", exits["end"].null_count(), "| end date year > 2100:", exits.filter(pl.col("end").dt.year() > 2100).height)
        print("exits with end date before last report:", exits.filter(pl.col("days_to_end") < 0).height,
              "| > 92 days after last report:", exits.filter(pl.col("days_to_end") > 92).height)
        print(exits.group_by("CHANGEC1").agg(pl.len().alias("exits"), pl.col("days_to_end").median().alias("median_days"))
                   .sort("exits", descending=True).head(8))

        # balance-sheet reconciliation
        CHECKS = {
            "ASSET = LIABEQ": (pl.col("ASSET"), pl.col("LIABEQ"), 1.0),
            "ASSET = LIAB + EQ": (pl.col("ASSET"), pl.col("LIAB") + pl.col("EQ"), 1.0),
            "OTHBOR = OTHBRF": (pl.col("OTHBOR"), pl.col("OTHBRF"), 1.0),
            "DEPUNINS = DEPDOM - DEPINS": (pl.col("DEPUNINS"), pl.col("DEPDOM") - pl.col("DEPINS"), 1.0),
            "EQV = 100*EQ/ASSET": (pl.col("EQV"), safe_ratio(100 * pl.col("EQ"), pl.col("ASSET")), 0.01),
        }
        cons = FIN.select("CERT", "REPDTE", "t", "year", "ASSET", "BKCLASS", "CALLFORM",
                          *[(a - b).alias(k) for k, (a, b, _) in CHECKS.items()])
        summ, by_q = [], []
        for k, (_, _, tol) in CHECKS.items():
            x = cons.filter(pl.col(k).is_not_null())
            bad = x.filter(pl.col(k).abs() > tol)
            rel = x.filter(pl.col("ASSET") > 0).select((pl.col(k).abs() / pl.col("ASSET")))
            summ.append({"check": k, "tolerance": tol, "rows_compared": x.height, "match_share": round(1 - bad.height / x.height, 4),
                         "mismatch_rows": bad.height, "mismatch_CERTs": bad["CERT"].n_unique(),
                         "match_share_rel_0.1pct": round(float((rel.to_series() <= 0.001).mean()), 4),
                         "median_abs_diff_mismatch": float(bad[k].abs().median()) if bad.height else 0.0})
            by_q.append(x.group_by("t").agg((pl.col(k).abs() <= tol).mean().alias("match")).sort("t").with_columns(check=pl.lit(k)))
        CONS_SUMMARY = pl.DataFrame(summ)
        with pl.Config(tbl_cols=10, tbl_width_chars=200):
            print(CONS_SUMMARY)
        bq = pl.concat(by_q)
        fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True, sharey=True)
        for ax, k in zip(axes.flat, CHECKS):
            d = bq.filter(pl.col("check") == k)
            shade_crises(ax, label=False)
            ax.plot(d["t"], d["match"], color=COL["blue"])
            ax.set_title(k, fontsize=10); ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0)); ax.set_ylim(-0.02, 1.05)
        axes.flat[-1].axis("off")
        fig.suptitle("Share of rows that reconcile within tolerance, by quarter", x=0.0, ha="left", fontsize=12,
                     fontweight="semibold", color=COL["text"])
        fig.tight_layout()
        finish(fig, "eda_13_reconciliation", SRC)

        # largest balance-sheet exceptions
        # largest relative balance-sheet exceptions (kept for investigation, not removed)
        exc = (cons.filter(pl.col("ASSET") > 0).with_columns(rel=(pl.col("ASSET = LIAB + EQ").abs() / pl.col("ASSET")))
                   .filter(pl.col("rel") > 0.001).sort("rel", descending=True))
        print(f"ASSET vs LIAB + EQ: rows beyond 0.1 % of assets: {exc.height:,} in {exc['CERT'].n_unique():,} CERTs")
        print(exc.group_by((pl.col("year") // 5 * 5).alias("period")).len().sort("period"))
        print(exc.select("CERT", "REPDTE", "BKCLASS", "CALLFORM", "ASSET", pl.col("ASSET = LIAB + EQ").alias("ASSET-(LIAB+EQ)"), pl.col("rel").round(4)).head(10))
        dd = cons.filter(pl.col("DEPUNINS = DEPDOM - DEPINS").abs() > 1)
        print("DEPUNINS vs DEPDOM - DEPINS mismatches by period:",
              dd.group_by((pl.col("year") // 5 * 5).alias("period")).len().sort("period").rows())

        # failure events matched to reports
        keys = FIN.select("CERT", "rd", "ASSET")
        evw = FAIL_W.with_row_index("event_id").select("event_id", "CERT", "NAME", "fd", "RESTYPE", "RESTYPE1", "QBFASSET")
        j = evw.join(keys, on="CERT", how="left")
        agg = (j.group_by("event_id").agg(
                 pl.col("rd").is_not_null().any().alias("cert_in_fin"),
                 pl.col("rd").filter(pl.col("rd") < pl.col("fd")).max().alias("last_before"),
                 pl.col("ASSET").filter(pl.col("rd") == pl.col("rd").filter(pl.col("rd") < pl.col("fd")).max()).first().alias("asset_last"),
                 (pl.col("rd") >= pl.col("fd")).sum().alias("reports_on_after"),
                 pl.col("rd").filter(pl.col("rd") >= pl.col("fd")).max().alias("last_report_after")))
        EVM = (evw.join(agg, on="event_id").with_columns(
                  gap_days=(pl.col("fd") - pl.col("last_before")).dt.total_days(),
                  qbf_rel_diff=safe_ratio((pl.col("QBFASSET") - pl.col("asset_last")).abs(), pl.col("asset_last"))))
        multi_cert = EVM.filter(pl.col("CERT").is_duplicated())["CERT"].n_unique()
        tbl = (EVM.group_by("RESTYPE").agg(pl.len().alias("events"), pl.col("CERT").n_unique().alias("distinct_CERTs"),
                                           pl.col("cert_in_fin").sum().alias("CERT_in_Financials"),
                                           pl.col("last_before").is_not_null().sum().alias("with_report_before"),
                                           (pl.col("reports_on_after") > 0).sum().alias("with_report_on_or_after"))
                  .sort("RESTYPE"))
        print(tbl); print(f"CERTs with more than one event in window: {multi_cert}")
        print("days from last report before the event to the event:",
              EVM.filter(pl.col("RESTYPE") == "FAILURE").select([pl.col("gap_days").quantile(q).alias(f"q{int(q*100)}") for q in (0.05, 0.25, 0.5, 0.75, 0.95)]).row(0))
        print("FAILURE events: last report <= 30 days before:", EVM.filter((pl.col("RESTYPE") == "FAILURE") & (pl.col("gap_days") <= 30)).height,
              "| > 184 days before (>= 2 quarter-ends missing):", EVM.filter((pl.col("RESTYPE") == "FAILURE") & (pl.col("gap_days") > 184)).height)
        print("QBFASSET vs ASSET of last report: share within 5 %:",
              round(float((EVM.filter(pl.col("qbf_rel_diff").is_not_null())["qbf_rel_diff"] <= 0.05).mean()), 4))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.8))
        ey = (EVM.with_columns(year=pl.col("fd").dt.year(), has=pl.col("last_before").is_not_null())
                 .group_by("year").agg(pl.col("has").sum().alias("with prior report"), (~pl.col("has")).sum().alias("no prior report")).sort("year"))
        shade_crises(ax1)
        ax1.bar(ey["year"], ey["with prior report"], width=0.8, color=COL["blue"], label="with a prior report")
        ax1.bar(ey["year"], ey["no prior report"], bottom=ey["with prior report"], width=0.8, color=COL["orange"], label="no prior report")
        ax1.set(title="Failure + assistance events by match status", ylabel="events"); ax1.legend(loc="upper right")
        g = EVM.filter((pl.col("RESTYPE") == "FAILURE") & pl.col("gap_days").is_not_null())["gap_days"].clip(upper_bound=400)
        ax2.hist(g, bins=40, color=COL["blue"], edgecolor=COL["surface"])
        ax2.axvline(30, color=COL["red"], ls="--", lw=1); ax2.text(32, ax2.get_ylim()[1] * 0.9, "30 days", fontsize=8, color=COL["text2"])
        ax2.set(title="FAILURE: days from last report to failure (clipped at 400)", xlabel="days", ylabel="events")
        fig.tight_layout()
        finish(fig, "eda_14_failure_matching", SRC)

        # failure events without a prior report
        print("Events without a prior report (by RESTYPE and decade):")
        print(EVM.filter(pl.col("last_before").is_null()).group_by("RESTYPE", (pl.col("fd").dt.year() // 10 * 10).alias("decade"))
                 .len().sort("RESTYPE", "decade"))
        print("Events with reports on/after the event date (first 12, for investigation):")
        print(EVM.filter(pl.col("reports_on_after") > 0).sort("fd")
                 .select("CERT", "NAME", "fd", "RESTYPE", "RESTYPE1", "last_before", "reports_on_after", "last_report_after").head(12))
        print(EVM.filter(pl.col("reports_on_after") > 0).group_by("RESTYPE", "RESTYPE1").len().sort("len", descending=True))
        unm = EVM.filter(pl.col("last_before").is_null())
        print(f"events without a prior report: {unm.height}; of which event date <= first panel quarter-end ({D0}): "
              f"{unm.filter(pl.col('fd') <= D0).height}; CERT absent from Financials: {unm.filter(~pl.col('cert_in_fin')).height}")
        print(unm.select("CERT", "NAME", "fd", "RESTYPE", "RESTYPE1", "cert_in_fin").sort("fd").head(25))
        post = EVM.filter((pl.col("RESTYPE") == "FAILURE") & (pl.col("reports_on_after") > 0)).with_columns(
            days_after=(pl.col("last_report_after") - pl.col("fd")).dt.total_days())
        print(f"FAILURE events with reports on/after the event: {post.height}; exactly one such report: {post.filter(pl.col('reports_on_after') == 1).height}; "
              f"last such report <= 92 days after the event: {post.filter(pl.col('days_after') <= 92).height}; max reports after: {post['reports_on_after'].max()}")
        print(post.group_by("RESTYPE1").agg(pl.len().alias("events"), pl.col("reports_on_after").median().alias("median_reports_after"),
                                            pl.col("days_after").median().alias("median_days_after")).sort("events", descending=True))
        post2 = post.join(FAIL_W.select("CERT", "fd", "SAVR", "FUND"), on=["CERT", "fd"], how="left")
        print("FAILURE events with reports on/after the event, by insurance fund (SAVR) and decade:")
        print(post2.group_by("SAVR", (pl.col("fd").dt.year() // 5 * 5).alias("period")).agg(pl.len().alias("events"),
              pl.col("reports_on_after").median().alias("median_reports_after")).sort("events", descending=True).head(10))
        print("same, all FAILURE events in window (denominator):", FAIL_W.filter(pl.col("RESTYPE") == "FAILURE").group_by("SAVR").len().sort("len", descending=True).rows())

        # year-to-date pattern
        ytd = (FIN.select("qtr", safe_ratio(pl.col("NETINC"), pl.col("ASSET")).alias("NETINC (YTD)"),
                          safe_ratio(pl.col("NETINCQ"), pl.col("ASSET")).alias("NETINCQ (quarterly)"),
                          safe_ratio(pl.col("INTINC"), pl.col("ASSET")).alias("INTINC (YTD, no twin)"))
                  .group_by("qtr").agg(pl.all().median()).sort("qtr"))
        fig, ax = plt.subplots(figsize=(7.5, 4))
        for name, color in (("NETINC (YTD)", COL["blue"]), ("NETINCQ (quarterly)", COL["orange"]), ("INTINC (YTD, no twin)", COL["aqua"])):
            ax.plot(ytd["qtr"], ytd[name], marker="o", markersize=8, color=color, markeredgecolor=COL["surface"], markeredgewidth=2)
            ax.annotate(name, (4, ytd[name][-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=COL["text"])
        ax.set_xticks([1, 2, 3, 4], ["Q1", "Q2", "Q3", "Q4"]); ax.set_xlim(0.8, 5.6)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=1))
        ax.set(title="Median income / assets by quarter of the year (1984–2026)", ylabel="share of total assets")
        finish(fig, "eda_09_ytd_pattern", SRC)

        # year-to-date versus quarterly figures, record by record
        def ytd_records(ytd_col: str, q_col: str, tol: float = 1.0) -> pl.DataFrame:
            prev = FIN.select("CERT", (pl.col("qi") + 1).alias("qi"), pl.col(ytd_col).alias("ytd_prev"),
                              pl.col("year").alias("year_prev"), pl.col("ASSET").alias("asset_prev"))
            x = FIN.select("CERT", "REPDTE", "qi", "year", "qtr", "CALLFORM", "ASSET", ytd_col, q_col).join(prev, on=["CERT", "qi"], how="left")
            same_year_prev = pl.col("ytd_prev").is_not_null() & (pl.col("year_prev") == pl.col("year"))
            implied = pl.when(pl.col("qtr") == 1).then(pl.col(ytd_col)).when(same_year_prev).then(pl.col(ytd_col) - pl.col("ytd_prev"))
            cat = (pl.when(pl.col(ytd_col).is_null() | pl.col(q_col).is_null()).then(pl.lit("value missing"))
                     .when((pl.col("qtr") > 1) & ~same_year_prev).then(pl.lit("not testable (no previous quarter)"))
                     .when((pl.col("implied") - pl.col(q_col)).abs() <= tol).then(pl.lit("match"))
                     .when((pl.col("qtr") > 1) & ((pl.col(ytd_col) - pl.col(q_col)).abs() <= tol)).then(pl.lit("mismatch: YTD equals quarter (restart?)"))
                     .otherwise(pl.lit("mismatch")))
            return (x.with_columns(implied=implied).with_columns(category=cat, pair=pl.lit(f"{ytd_col}/{q_col}"),
                     asset_jump=(pl.col("ASSET") / pl.col("asset_prev") - 1).abs() > 0.25))

        YTD = pl.concat([ytd_records(a, b).select("pair", "CERT", "REPDTE", "year", "qtr", "CALLFORM", "category", "asset_jump", "ASSET")
                         for a, b in (("NETINC", "NETINCQ"), ("NTLNLS", "NTLNLSQ"), ("NONII", "NONIIQ"))])
        print(YTD.group_by("pair", "category").len().with_columns(share=(pl.col("len") / pl.col("len").sum().over("pair")).round(4))
                 .sort("pair", "len", descending=[False, True]))
        tested = YTD.filter(pl.col("category").str.starts_with("match") | pl.col("category").str.starts_with("mismatch"))
        rate_y = tested.group_by("pair", "year").agg((pl.col("category") == "match").mean().alias("match")).sort("pair", "year")
        fig, ax = plt.subplots(figsize=(10, 3.8))
        shade_crises(ax)
        for (name, color, ls) in zip(["NETINC/NETINCQ", "NTLNLS/NTLNLSQ", "NONII/NONIIQ"], [COL["blue"], COL["orange"], COL["aqua"]], ["-", "-", "--"]):
            d = rate_y.filter(pl.col("pair") == name)
            ax.plot(d["year"], d["match"], color=color, label=name, ls=ls)   # NONII dashed: it overlaps NETINC
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=1))
        ax.set(title="Record-level YTD check: share of testable rows that match (tolerance 1 thousand USD)", ylabel="match rate")
        ax.legend(loc="lower right", ncols=3)
        finish(fig, "eda_15_ytd_record_check", SRC)

        # year-to-date exceptions
        mm = tested.filter(pl.col("pair") == "NETINC/NETINCQ")
        print("NETINC/NETINCQ mismatch share by quarter of year:", mm.group_by("qtr").agg((pl.col("category") != "match").mean().round(4)).sort("qtr").rows())
        print("by CALLFORM:"); print(mm.group_by("CALLFORM").agg(pl.len().alias("tested"), (pl.col("category") != "match").mean().round(4).alias("mismatch_share")).sort("CALLFORM"))
        aj = mm.group_by(pl.when(pl.col("category") == "match").then(pl.lit("match")).otherwise(pl.lit("mismatch")).alias("status")).agg(pl.col("asset_jump").mean().round(4).alias("share_with_asset_jump_gt_25pct"))
        print(aj.sort("status"))
        print("NETINC/NETINCQ mismatches by year x quarter (top 8):", mm.filter(pl.col("category") != "match").group_by("year", "qtr").len().sort("len", descending=True).head(8).rows())
        m85 = mm.filter(pl.col("year") == 1985)
        print("1985 mismatch share by quarter:", m85.group_by("qtr").agg((pl.col("category") != "match").mean().round(4)).sort("qtr").rows())
        print("1985 mismatch share by CALLFORM:", m85.group_by("CALLFORM").agg(pl.len(), (pl.col("category") != "match").mean().round(4)).sort("CALLFORM").rows())
        print("mismatch share excluding 1985 by quarter:", mm.filter(pl.col("year") != 1985).group_by("qtr").agg((pl.col("category") != "match").mean().round(4)).sort("qtr").rows())
        print("largest-year mismatch counts:", mm.filter(pl.col("category") != "match").group_by("year").len().sort("len", descending=True).head(6).rows())
        # fields without a quarterly twin: within-year monotonicity of non-negative YTD flows
        mono = []
        for f in ("INTINC", "EINTEXP", "NONIX", "ELNATR"):
            prev = FIN.select("CERT", (pl.col("qi") + 1).alias("qi"), pl.col(f).alias("p"), pl.col("year").alias("yp"))
            x = FIN.select("CERT", "qi", "year", "qtr", f).join(prev, on=["CERT", "qi"], how="inner").filter((pl.col("yp") == pl.col("year")) & (pl.col("qtr") > 1)).drop_nulls()
            mono.append({"field": f, "pairs": x.height, "share_YTD_t >= YTD_t-1": round(float((x[f] >= x["p"] - 1).mean()), 4)})
        print(pl.DataFrame(mono))

        # 1985Q2–Q3 diagnosis
        w = FIN.select("CERT", "qi", "year", "qtr", "NETINC", "NETINCQ")
        for k in (1, 2):
            w = w.join(FIN.select("CERT", (pl.col("qi") + k).alias("qi"), pl.col("NETINC").alias(f"ni_l{k}"), pl.col("NETINCQ").alias(f"niq_l{k}")),
                       on=["CERT", "qi"], how="left")
        tests = {"(a) NETINC_t - NETINC_t-1": pl.col("NETINC") - pl.col("ni_l1"), "(b) NETINC_t": pl.col("NETINC"),
                 "(c) NETINC_t - NETINC_t-2": pl.col("NETINC") - pl.col("ni_l2"), "(d) NETINCQ_t-1": pl.col("niq_l1")}
        out = []
        for (yr, q) in [(1984, 2), (1984, 3), (1985, 2), (1985, 3), (1986, 2), (1986, 3)]:
            x = w.filter((pl.col("year") == yr) & (pl.col("qtr") == q))
            rec = {"quarter": f"{yr}Q{q}", "rows": x.height}
            for name, e in tests.items():
                y = x.select(((e - pl.col("NETINCQ")).abs() <= 1).alias("m")).drop_nulls()
                rec[name] = round(float(y["m"].mean()), 4) if y.height else None
            out.append(rec)
        YTD85 = pl.DataFrame(out)
        with pl.Config(tbl_width_chars=200):
            print("share of rows where NETINCQ equals each candidate:"); print(YTD85)

        # rows where a descriptive ratio cannot be computed
        RATIOS = {
            "Equity / assets": (pl.col("EQ"), pl.col("ASSET")),
            "Noncurrent loans / loans": (pl.col("NCLNLS"), pl.col("LNLSGR")),
            "Noncore funding / assets": (pl.col("NTRTIME") + pl.col("OTHBOR"), pl.col("ASSET")),
            "Cash + securities / assets": (pl.col("CHBAL") + pl.col("SC"), pl.col("ASSET")),
            "Real-estate loans / loans": (pl.col("LNRE"), pl.col("LNLSGR")),
            "Demand deposits / assets": (pl.col("DDT"), pl.col("ASSET")),
        }
        PERIOD = (pl.when(pl.col("year") <= 1993).then(pl.lit("1984–93")).when(pl.col("year") <= 2007).then(pl.lit("1994–2007"))
                    .when(pl.col("year") <= 2014).then(pl.lit("2008–14")).otherwise(pl.lit("2015–26")))
        elig = (FIN.select(PERIOD.alias("period"), *[(num.is_null() | den.is_null() | (den <= 0)).alias(k) for k, (num, den) in RATIOS.items()])
                   .group_by("period").agg(pl.len().alias("rows"), *[(pl.col(k).mean() * 100).round(2).alias(k) for k in RATIOS]).sort("period"))
        with pl.Config(tbl_cols=10, tbl_width_chars=220):
            print("% of rows where the ratio is undefined:"); print(elig)
        print("rows with LNLSGR <= 0 (loans denominator):", FIN.filter(pl.col("LNLSGR") <= 0).height,
              "| ASSET <= 0:", FIN.filter(pl.col("ASSET") <= 0).height)

        # descriptive ratios over time
        RQ = {**{k: safe_ratio(n, d) for k, (n, d) in RATIOS.items() if k != "Demand deposits / assets"}, "ROA, quarterly (annualized)": pl.col("ROAQ") / 100}
        order7 = ["Equity / assets", "Noncurrent loans / loans", "ROA, quarterly (annualized)", "Noncore funding / assets",
                  "Cash + securities / assets", "Real-estate loans / loans"]
        rq = (FIN.select("t", *[RQ[k].alias(k) for k in order7])
                 .group_by("t").agg([pl.col(k).quantile(p).alias(f"{k}|{p}") for k in order7 for p in (0.25, 0.5, 0.75)]).sort("t"))
        fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
        for ax, k in zip(axes.flat, order7):
            shade_crises(ax, label=False)
            ax.fill_between(rq["t"], rq[f"{k}|0.25"], rq[f"{k}|0.75"], color="#cde2fb", lw=0)
            ax.plot(rq["t"], rq[f"{k}|0.5"], color=COL["blue"])
            ax.set_title(k, fontsize=10)
            ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0 if rq[f"{k}|0.75"].max() > 0.05 else 1))
        fig.suptitle("Descriptive ratios across banks: median (line) and interquartile range (band)", x=0.0, ha="left",
                     fontsize=12, fontweight="semibold", color=COL["text"])
        fig.tight_layout()
        finish(fig, "eda_07_ratio_trends", SRC)

        # equity-to-assets by period
        eqa = FIN.select(PERIOD.alias("period"), safe_ratio(pl.col("EQ"), pl.col("ASSET")).alias("eq_assets")).drop_nulls()
        order = ["1984–93", "1994–2007", "2008–14", "2015–26"]
        fig, ax = plt.subplots(figsize=(10, 4.2))
        sns.boxenplot(data=eqa.to_pandas(), x="period", y="eq_assets", order=order, ax=ax, color=COL["blue"],
                      k_depth="trustworthy", showfliers=False, linewidth=0.6, line_kws={"color": COL["surface"], "linewidth": 1.5})
        ax.set_ylim(-0.10, 0.50); ax.axhline(0, color=COL["red"], lw=1, ls="--")
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        ax.set(title="Equity / assets by period (axis clipped to −10 % … 50 %)", xlabel=None, ylabel="equity / assets")
        finish(fig, "eda_08_equity_ratio_distribution", SRC)
        print(eqa.group_by("period").agg(pl.len().alias("rows"), (pl.col("eq_assets") < 0).sum().alias("negative_equity"),
                                         ((pl.col("eq_assets") < -0.10) | (pl.col("eq_assets") > 0.50)).sum().alias("outside_axis")).sort("period"))

        # rank correlation of descriptive ratios
        CORR = {
            "log assets": pl.col("ASSET").log(), "equity/assets": safe_ratio(pl.col("EQ"), pl.col("ASSET")),
            "leverage ratio": pl.col("RBC1AAJ") / 100, "noncurrent/loans": safe_ratio(pl.col("NCLNLS"), pl.col("LNLSGR")),
            "OREO/assets": safe_ratio(pl.col("ORE"), pl.col("ASSET")), "net charge-offs/loans": safe_ratio(pl.col("NTLNLSQ"), pl.col("LNLSGR")),
            "ROA quarterly": pl.col("ROAQ") / 100, "NIM quarterly": pl.col("NIMYQ") / 100, "cost of funds (INTEXPYQ)": pl.col("INTEXPYQ") / 100,
            "noncore/assets": safe_ratio(pl.col("NTRTIME") + pl.col("OTHBOR"), pl.col("ASSET")),
            "brokered/assets": safe_ratio(pl.col("BRO"), pl.col("ASSET")), "demand dep./assets": safe_ratio(pl.col("DDT"), pl.col("ASSET")),
            "liquid/assets": safe_ratio(pl.col("CHBAL") + pl.col("SC"), pl.col("ASSET")), "RE loans/loans": safe_ratio(pl.col("LNRE"), pl.col("LNLSGR")),
            "construction/loans": safe_ratio(pl.col("LNRECONS"), pl.col("LNLSGR")),
        }
        smp = FIN.filter(pl.col("ASSET") > 0).select(*[e.alias(k) for k, e in CORR.items()]).sample(n=300_000, seed=CFG["seed"])
        rho = smp.to_pandas().corr(method="spearman")
        low = rho.iloc[1:, :-1]
        fig, ax = plt.subplots(figsize=(10, 8.5))
        sns.heatmap(low, mask=np.triu(np.ones_like(low, dtype=bool), k=1), ax=ax, cmap=DIV_CMAP, vmin=-1, vmax=1, center=0,
                    annot=True, fmt=".2f", annot_kws={"fontsize": 7.5, "color": COL["text"]}, linewidths=1, linecolor=COL["surface"],
                    cbar_kws={"label": "Spearman ρ", "shrink": 0.6})
        ax.grid(False); ax.tick_params(labelsize=8)
        ax.set(title="Rank correlation between descriptive ratios (pooled sample, n = 300,000)")
        finish(fig, "eda_10_spearman_correlation", SRC, y=-0.10)
        print("pairs with |rho| > 0.8:", [(a, b, round(rho.loc[a, b], 2)) for i, a in enumerate(rho.index) for b in rho.columns[i + 1:] if abs(rho.loc[a, b]) > 0.8] or "none")

        # issue summary: issue, evidence, affected rows and banks, cause, handling
        def affected(expr: pl.Expr) -> tuple[int, int]:
            x = FIN.filter(expr); return x.height, x["CERT"].n_unique()

        ISSUES = [
            ("Thiếu có cấu trúc theo thời kỳ (field chưa tồn tại)", "thiếu theo năm và quý; hồ sơ độ phủ; field thiếu cùng nhau",
             affected(pl.col("SCHA").is_null() | pl.col("P3ASSET").is_null() | pl.col("RWAJT").is_null()),
             "xác nhận: mỗi field có quý bắt đầu được báo cáo", "giữ null + chỉ báo 'chưa có'; chọn field theo thời kỳ ở bước feature"),
            ("Thrift / một số CALLFORM thiếu nhiều field", "thiếu theo biểu mẫu và loại ngân hàng; field thiếu cùng nhau",
             affected(pl.col("NALNLS").is_null() & pl.col("BKCLASS").is_in(["SL", "SB", "SI", "OI"])),
             "quan sát; ý nghĩa mã CALLFORM chưa có tài liệu", "không điền; chỉ báo thiếu; tìm tài liệu mã CALLFORM"),
            ("DEPINS/DEPUNINS/DEPLGAMT null ở 1984Q1 (ngân hàng thương mại)", "thiếu theo quý",
             affected((pl.col("REPDTE") == "19840331") & pl.col("DEPUNINS").is_null()),
             "quan sát theo BKCLASS; nguyên nhân chưa xác nhận", "giữ null; không nội suy từ quý sau"),
            ("Số 0 = 'không báo cáo' ở tỷ lệ vốn theo rủi ro (1984–89; CBLR từ 2020; CET1 trước 2015)", "tỷ lệ bằng 0 trên giá trị quan sát",
             affected(((pl.col("RBCRWAJ") == 0) & (pl.col("RBC1AAJ") > 0)) | ((pl.col("IDT1CER") == 0) & (pl.col("year") < 2015))),
             "xác nhận một phần theo quy định vốn (12 CFR 324.12)", "quy tắc theo field + thời kỳ, cờ 'không báo cáo'; không đổi 0 hàng loạt"),
            ("Giá trị phi lý về kế toán (âm ở field tồn kho, thành phần > ASSET, tỷ lệ-phần > 100 %)", "giá trị bất thường về kế toán và cực trị",
             affected(ANY_STRUCT), "quan sát; LIAB/DEP > ASSET ≈ 100 % đi cùng vốn âm; phần còn lại chưa rõ",
             "liệt kê vào DQ report; không xóa; quyết định khi làm sạch"),
            ("Tỷ lệ FDIC không bị chặn có cực trị cực lớn (mẫu số ≈ 0)", "giá trị bất thường về kế toán và cực trị",
             affected((pl.col("ROE").abs() > 100) | (pl.col("LNLSDEPR").abs() > 1000) | (pl.col("RBCRWAJ") > 100)),
             "xác nhận (đếm); nguyên nhân: mẫu số nhỏ", "ưu tiên tự tính tỷ lệ với quy tắc mẫu số; winsorize (nếu có) fit trên development"),
            ("Khoảng trống trong chuỗi quý của cùng CERT", "khoảng trống giữa hai lần báo cáo", (int(GAPS["gap_q"].sum()), GAPS["CERT"].n_unique()),
             "quan sát; nguyên nhân chưa xác nhận", "lag/rolling theo quý lịch; không nội suy qua khoảng trống"),
            ("ASSET ≠ LIAB + EQ vượt 0,1 % tài sản", "đối soát bảng cân đối", (exc.height, exc["CERT"].n_unique()),
             "chưa xác nhận: có thể do lợi ích thiểu số không nằm trong EQ (từ khoảng 2009) và thrift 1984–89", "giữ; cờ kiểm soát; xem xét tải field giải thích"),
            ("OTHBOR ≠ OTHBRF (trước ~2001)", "đối soát bảng cân đối", affected((pl.col("OTHBOR") - pl.col("OTHBRF")).abs() > 1),
             "quan sát; định nghĩa chưa kiểm chứng", "dùng OTHBOR (định nghĩa Correia et al.); OTHBRF chỉ đối chiếu"),
            ("DEPUNINS ≠ DEPDOM − DEPINS (đặc biệt từ 2008Q3)", "đối soát bảng cân đối",
             affected((pl.col("DEPUNINS") - (pl.col("DEPDOM") - pl.col("DEPINS"))).abs() > 1),
             "quan sát; trùng thời điểm nâng hạn mức bảo hiểm năm 2008", "không suy DEPUNINS từ field khác; dùng trực tiếp, ghi giới hạn"),
            ("Bản quý FDIC (NETINCQ, NONIIQ, NTLNLSQ) không khớp YTD ở 1985Q2–Q3", "đối chiếu YTD với số quý theo bản ghi; chẩn đoán 1985Q2–Q3",
             (tested.filter((pl.col("pair") == "NETINC/NETINCQ") & (pl.col("year") == 1985) & (pl.col("category") != "match")).height,
              tested.filter((pl.col("pair") == "NETINC/NETINCQ") & (pl.col("year") == 1985) & (pl.col("category") != "match"))["CERT"].n_unique()),
             "quan sát theo bản ghi; vế sai chưa xác định", "không dùng thẳng bản quý 1985Q2–Q3; so sánh với YTD de-cumulate và cờ"),
            ("Ngoại lệ YTD ngoài 1985 (≈ 0,5 %/quý), gắn với tài sản nhảy > 25 %", "đối chiếu YTD với số quý theo bản ghi",
             (tested.filter((pl.col("pair") == "NETINC/NETINCQ") & (pl.col("year") != 1985) & (pl.col("category") != "match")).height,
              tested.filter((pl.col("pair") == "NETINC/NETINCQ") & (pl.col("year") != 1985) & (pl.col("category") != "match"))["CERT"].n_unique()),
             "chưa xác nhận: thường đi cùng tài sản tăng mạnh, có thể do sáp nhập", "de-cumulate trong cùng năm, không qua khoảng trống; cờ sáp nhập"),
            ("Sự kiện không có báo cáo trước sự kiện", "ghép sự kiện phá sản với báo cáo",
             (EVM.filter(pl.col("last_before").is_null()).height, EVM.filter(pl.col("last_before").is_null())["CERT"].n_unique()),
             "xác nhận: 16/22 trước quý đầu panel (phạm vi tải); 6 chưa rõ", "ghi nhận ở Part 2; không thể tạo nhãn cho các sự kiện này"),
            ("Báo cáo trên/sau ngày sự kiện (chủ yếu RTC conservatorship, assistance)", "ghép sự kiện phá sản với báo cáo",
             (int(EVM["reports_on_after"].sum()), EVM.filter(pl.col("reports_on_after") > 0)["CERT"].n_unique()),
             "xác nhận theo từ điển FDIC (FAILDATE = ngày vào sở hữu nhà nước)", "dùng ngày sự kiện làm mốc; quý sau sự kiện không vào mẫu mô hình"),
            ("Failure ≤ 30 ngày sau ngày báo cáo (độ trễ công bố)", "ghép sự kiện phá sản với báo cáo",
             (EVM.filter((pl.col("RESTYPE") == "FAILURE") & (pl.col("gap_days") <= 30)).height, None),
             "chưa xác nhận: báo cáo có thể chưa công bố khi ngân hàng phá sản", "độ trễ một quý giữa báo cáo và ngày dự báo xử lý trường hợp này"),
            ("Tỷ lệ không tính được (mẫu số ≤ 0 hoặc null)", "tỷ lệ không tính được",
             affected(pl.col("LNLSGR").is_null() | (pl.col("LNLSGR") <= 0) | pl.col("NTRTIME").is_null() | pl.col("DDT").is_null()),
             "xác nhận (đếm trực tiếp)", "để null + cờ; không thay bằng 0"),
            ("Ngân hàng de novo (< 3 năm); ESTYMD sau REPDTE", "tuổi ngân hàng và tỷ trọng de novo",
             affected(pl.col("ESTYMD").cast(pl.Int64).cast(pl.String).str.strptime(pl.Date, "%Y%m%d", strict=False) > (pl.col("rd") - pl.duration(days=3 * 365))),
             "xác nhận (đếm theo ESTYMD); 98 dòng ESTYMD > REPDTE chưa rõ", "quyết định giữ/loại/cờ ở bước feature"),
            ("Institutions không khớp Financials (235 CERT thiếu; 51 ACTIVE = 0 có báo cáo 2026Q2)", "báo cáo cuối so với Institutions",
             (None, 235 + 51), "quan sát; snapshot Institutions tải sau 30/6/2026", "chỉ dùng Institutions để audit; không làm feature"),
        ]
        # YTD rows are counted on the NETINC/NETINCQ pair only (the three pairs share the same rows)
        SUMMARY = pl.DataFrame([{"issue": a, "evidence": b, "rows": c[0], "CERTs": c[1], "cause": d, "proposal": e} for a, b, c, d, e in ISSUES])
        with pl.Config(tbl_rows=30, fmt_str_lengths=120, tbl_width_chars=260):
            print(SUMMARY)

    SUMMARY.write_csv(OUT / "issue_summary.csv")
    PROFILE.write_csv(OUT / "field_profile.csv")
    return dict(summary=SUMMARY, profile=PROFILE, gaps=GAPS, events=EVM, ytd=tested)


# ---------------------------------------------------------------- EDA and before/after profiles (report Appendix)
EDA_PERIODS = (("1984–1993", 1984, 1993), ("1994–2001", 1994, 2001), ("2002–2009", 2002, 2009), ("2010", 2010, 2010),
               ("2011", 2011, 2011), ("2012", 2012, 2012), ("2013–2019", 2013, 2019), ("2020–2025", 2020, 2025))
MISSING_PERIODS = (("1984–1993", 1984, 1993), ("1994–2001", 1994, 2001), ("2002–2009", 2002, 2009), ("2010–2012", 2010, 2012), ("2013–2026", 2013, 2026))
USED_FIELDS = ("ASSET", "EQ", "LIAB", "DEP", "LNLSGR", "LNLSNET", "NCLNLS", "LNATRES", "ORE", "CHBAL", "SC", "OTHBOR", "BRO", "FREPP", "INTAN",
               "RBC1AAJ", "NETINC", "INTINC", "EINTEXP", "NONII", "NONIX", "ELNATR", "ERNAST", "NOIJQ", "EQUPGR", "LNRECONS", "LNRENRES", "LNCI", "LNCON", "DEPUNINS")
BA_PAIRS = (("ASSET", "ASSET"), ("EQ", "EQ"), ("LNLSGR", "LNLSGR"), ("NCLNLS", "NCLNLS"), ("LNATRES", "LNATRES"), ("ORE", "ORE"),
            ("CHBAL", "CHBAL"), ("SC", "SC"), ("INTAN", "INTAN"), ("OTHBOR", "OTHBOR"), ("RBC1AAJ", "RBC1AAJ"),
            ("NETINC", "flow"), ("INTINC", "flow_INTINC"), ("EINTEXP", "flow_EINTEXP"), ("NONIX", "flow_NONIX"))


def failures_by_period():
    """Failures (RESTYPE FAILURE) per period of the failure date: the counts behind the window and split choice."""
    f = pl.read_parquet(common.ROOT / "data/interim/failures.parquet").filter(pl.col("RESTYPE") == "FAILURE")
    year = f["FAILDATE"].str.strptime(pl.Date, "%m/%d/%Y").dt.year()
    return pl.DataFrame([dict(period=n, failures=int(year.is_between(a, b).sum())) for n, a, b in EDA_PERIODS])


def missing_by_period():
    """Share (%) of reports with the field missing, per period, over the whole 1984–2026 Financials panel."""
    import panel
    raw = panel.read_reports(date(1984, 3, 31), date(2026, 6, 30))
    y = raw["report_period_end"].dt.year()
    out = pl.DataFrame([{"field": f, **{n: round(raw.filter(y.is_between(a, b))[f].null_count() / int(y.is_between(a, b).sum()) * 100, 2)
                                         for n, a, b in MISSING_PERIODS}} for f in USED_FIELDS])
    out.write_csv(OUT / "missing_by_period.csv")
    return out


def _profile(s):
    v = s.drop_nulls()
    return dict(missing=float(s.null_count() / len(s) * 100), negative=int((v < 0).sum()), median=float(v.median()),
                p99=float(v.quantile(.99)), max=float(v.max()))


def field_before_after():
    """Main fields on the 2001Q1–2025Q1 reports the panel reads: as reported, then after the field rules and YTD → quarter."""
    import accounting, panel
    raw = panel.read_reports(date(2001, 3, 31), date(2025, 3, 31))
    q = accounting.quarterly_reports(raw).with_columns(INTAN=pl.when(pl.col("INTAN").is_finite()).then(pl.col("INTAN").clip(lower_bound=0)))
    out = pl.DataFrame([dict(field=a, after_col=b, **{f"before_{k}": v for k, v in _profile(raw[a]).items()},
                             **{f"after_{k}": v for k, v in _profile(q[b]).items()}) for a, b in BA_PAIRS])
    out.write_csv(OUT / "field_before_after.csv", float_precision=4)
    return out


def feature_before_after(train, limits, features):
    """Training-row distribution of `features` before and after the train-learned winsor `limits` (name → (low, high))."""
    rows = []
    for n in features:
        s = train[n].cast(pl.Float64).fill_nan(None)
        v = s.drop_nulls().to_numpy()
        lo, hi = limits.get(n, (None, None))
        lo, hi = -np.inf if lo is None else lo, np.inf if hi is None else hi
        w = np.clip(v, lo, hi)
        rows.append(dict(feature=n, missing_before=float(s.null_count() / len(s) * 100), p1_before=float(np.quantile(v, .01)),
                         median=float(np.median(v)), p99_before=float(np.quantile(v, .99)), min_before=float(v.min()), max_before=float(v.max()),
                         winsor_low=None if lo == -np.inf else lo, winsor_high=None if hi == np.inf else hi,
                         min_after=float(w.min()), max_after=float(w.max()), clipped_share=float(((v < lo) | (v > hi)).mean() * 100)))
    out = pl.DataFrame(rows)
    out.write_csv(common.OUTPUTS / "feature_before_after.csv", float_precision=4)
    return out
