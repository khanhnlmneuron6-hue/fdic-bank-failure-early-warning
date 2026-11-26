"""Observed calendar lags, peer features, deposit growth and EWMA."""
import polars as pl
from accounting import c, cohort_keys

base_ewma = ["eq_assets","noncurrent_loans","roa_ttm","efficiency_ttm","funding_cost_ttm_assets"]
ewma_cols = [n+"_ewma" for n in base_ewma]
deposit_cols = ["deposit_growth_qoq","deposit_growth_yoy","uninsured_deposit_share_pctile"]
new_cols = [*ewma_cols,*deposit_cols]

def weighted_quarters(values):
    numerator = pl.sum_horizontal([pl.when(v.is_finite()).then(v*0.5**i).otherwise(0.) for i,v in enumerate(values)])
    denominator = pl.sum_horizontal([pl.when(v.is_finite()).then(0.5**i).otherwise(0.) for i,v in enumerate(values)])
    return pl.when(denominator>0).then(numerator/denominator)

def eff_quarter(lag, cap):
    raw = c(f"_eff_uncapped_{lag}")
    return pl.when(c(f"_bad_revenue_{lag}").fill_null(False) | (raw<0).fill_null(False)).then(cap).when(
        raw.is_finite()).then(raw.clip(0,cap))

def smoothed_eff(frame, cap):
    return frame.select(*cohort_keys,weighted_quarters(
        [eff_quarter(j,cap) for j in range(8)]).alias("efficiency_ttm_ewma"))


def wide_panel(rows,reports):
    expand_keys = ["CERT", "report_period_end"]
    change_cols = ["asset_growth_yoy", "eq_assets_chg4", "noncurrent_loans_chg4", "roa_ttm_chg4"]
    expand_cols = [*change_cols, "div_assets"]

    history = reports
    flows = history.select("CERT","qi","flow","k3")
    for lag in range(1,4):
        history = history.join(flows.select("CERT",(c("qi")+lag).alias("qi"),
            c("flow").alias(f"flow_lag_{lag}"),c("k3").alias(f"y1_lag_{lag}")),
            on=["CERT","qi"],how="left",validate="1:1")
    flow_columns = [c("flow"),*[c(f"flow_lag_{lag}") for lag in range(1,4)]]
    clean_window = ~pl.any_horizontal([c("k3"),*[c(f"y1_lag_{lag}").fill_null(True) for lag in range(1,4)]])
    assets_ok = c("ASSET").is_finite() & (c("ASSET")>0)
    loan_values_ok = c("NCLNLS").is_finite() & c("LNLSGR").is_finite() & (c("NCLNLS")>=0) & (c("LNLSGR")>=0)
    snapshots = history.select("CERT","report_period_end","qi","ASSET","LNLSNET","CHBAL","SC",
        eq_observed=pl.when(assets_ok & c("EQ").is_finite()).then(100*c("EQ")/c("ASSET")),
        ncl_observed=pl.when(loan_values_ok & (c("LNLSGR")>0)).then(100*c("NCLNLS")/c("LNLSGR"))
            .when(loan_values_ok & (c("LNLSGR")==0) & (c("NCLNLS")==0)).then(0.0),
        roa_observed=pl.when(assets_ok & clean_window & pl.all_horizontal([v.is_finite() for v in flow_columns]))
            .then(100*pl.sum_horizontal(flow_columns,ignore_nulls=False)/c("ASSET")))
    current = rows.select(*expand_keys,"eq_assets","noncurrent_loans","roa_ttm").join(
        snapshots, on=expand_keys, how="left", validate="1:1")
    assert current.height==rows.height
    lagged = snapshots.select("CERT",(c("qi")+4).alias("qi"), c("report_period_end").alias("lag_report"),
        *[c(n).alias(n+"_lag4") for n in ("ASSET","eq_observed","ncl_observed","roa_observed")])
    current = current.join(lagged,on=["CERT","qi"],how="left",validate="1:1")
    assert current.filter(c("lag_report").is_not_null()).select(
        (c("lag_report").dt.offset_by("1y").dt.month_end()==c("report_period_end")).all()).item()
    components = [c("CHBAL"),c("SC"),c("LNLSNET").clip(lower_bound=0)]
    remaining = c("ASSET")-pl.sum_horizontal(components,ignore_nulls=False)
    all_asset_parts = [*components,remaining]
    parts_ok = assets_ok & pl.all_horizontal([v.is_finite() & (v>=0) for v in all_asset_parts])
    expanded = current.select(*expand_keys,
        asset_growth_yoy=pl.when(assets_ok & c("ASSET_lag4").is_finite() & (c("ASSET_lag4")>0))
             .then(100*(c("ASSET")/c("ASSET_lag4") - 1)),
        eq_assets_chg4=c("eq_observed")-c("eq_observed_lag4"),
        noncurrent_loans_chg4=c("ncl_observed")-c("ncl_observed_lag4"),
        roa_ttm_chg4=c("roa_observed")-c("roa_observed_lag4"),
        div_assets=pl.when(parts_ok).then(1 - pl.sum_horizontal([(v/c("ASSET"))**2 for v in all_asset_parts],
                                                                ignore_nulls=False)),
    ).sort(expand_keys)
    assert expanded.select(expand_keys).is_unique().all()
    assert all(expanded[col].drop_nulls().is_finite().all() for col in expand_cols)
    assert expanded["div_assets"].drop_nulls().is_between(-1e-12,0.75+1e-12).all()
    # Wider pool with the four blocks from the old notebook, under today's accounting rules.
    annual_fields = ["eq_assets","noncurrent_loans","reserve_loans","roa_ttm","loans_deposits",
                     "borrowed_assets","ore_assets","npa_assets"]
    short_fields = ["eq_assets","noncurrent_loans","npa_assets","loans_deposits"]
    peer_fields = ["eq_assets","noncurrent_loans","npa_assets","roa_ttm","loans_deposits"]
    extra_annual = [name+"_chg4" for name in annual_fields if name+"_chg4" not in change_cols]
    short_cols = [name+suffix for name in short_fields for suffix in ("_chg1","_vol4")] + [
        "eq_assets_d2","noncurrent_loans_d2"]
    peer_cols = [name+"_peerpct" for name in peer_fields]+["peer_fallback"]
    wide_cols = [*expand_cols,*extra_annual,*short_cols,*peer_cols,"state_npl_stress"]
    assert len(set(wide_cols))==27

    def clean_stock(name):
        return pl.when(c(name).is_finite() & (c(name)>=0)).then(c(name))

    def safe_ratio(num, denom):
        return pl.when(num.is_finite() & denom.is_finite() & (denom>0)).then(100*num/denom)

    # Source fields are observed, before learner imputation. ORE is already floored in history.
    den = clean_stock("LNLSGR")
    reserve = clean_stock("LNATRES")
    net_loans_ok = (c("LNLSNET")>=0)|((c("LNLSGR")>=0)&(c("LNATRES")>c("LNLSGR"))&
                                  ((c("LNLSNET")-(c("LNLSGR")-c("LNATRES"))).abs()<=1))
    base_history = snapshots.rename({
        "eq_observed":"eq_assets","ncl_observed":"noncurrent_loans","roa_observed":"roa_ttm"}).join(
        history.select(*expand_keys,"BKCLASS","LNLSGR","LNATRES","DEP","ORE","OTHBOR","NCLNLS"),
        on=expand_keys,how="left",validate="1:1").with_columns(
        reserve_loans=pl.when((den==0)&(reserve==0)).then(0.0).otherwise(safe_ratio(reserve,den)),
        loans_deposits=pl.when(net_loans_ok).then(safe_ratio(c("LNLSNET"),c("DEP"))),
        borrowed_assets=safe_ratio(clean_stock("OTHBOR"),c("ASSET")),
        ore_assets=safe_ratio(clean_stock("ORE"),c("ASSET")),
        npa_assets=safe_ratio(clean_stock("NCLNLS")+clean_stock("ORE"),c("ASSET")),
    ).select(*expand_keys,"qi","BKCLASS",*annual_fields)
    current = rows.select(*expand_keys,*annual_fields).join(
        base_history,on=expand_keys,how="left",validate="1:1",suffix="_raw")
    current = current.with_columns(*[c(n+"_raw").alias(n) for n in annual_fields])
    dynamics = current.select(*expand_keys,"qi",*annual_fields)
    for lag in (1,2,3,4):
        need = short_fields if lag<4 else [name.removesuffix("_chg4") for name in extra_annual]
        dynamics = dynamics.join(base_history.select("CERT",(c("qi")+lag).alias("qi"),
                                 *[c(name).alias(f"{name}_lag{lag}") for name in need]),
                                 on=["CERT","qi"],how="left",validate="1:1")
    def sample_std(name):
        values = [c(name),*[c(f"{name}_lag{lag}") for lag in (1,2,3)]]
        return pl.when(pl.all_horizontal([v.is_finite() for v in values])).then(pl.concat_list(values).list.std(ddof=1))

    dynamics = dynamics.select(*expand_keys,
        *[(c(name)-c(name+"_lag4")).alias(name+"_chg4") for name in [n.removesuffix("_chg4") for n in extra_annual]],
        *[(c(name)-c(name+"_lag1")).alias(name+"_chg1") for name in short_fields],
        *[sample_std(name).alias(name+"_vol4") for name in short_fields],
        *[(c(name)-2*c(name+"_lag1")+c(name+"_lag2")).alias(name+"_d2") for name in ("eq_assets","noncurrent_loans")])

    # Comparisons use only reports in the same quarter, including unlabeled banks.
    commerce = {"N":"commercial","NM":"commercial","SM":"commercial","SB":"thrift","SI":"thrift","SL":"thrift"}
    quarter = "report_period_end"
    peers = (rows.select(*expand_keys,"log_assets")
        .join(base_history.select(*expand_keys,"BKCLASS",*peer_fields),on=expand_keys,how="left",validate="1:1")
        .sort(quarter,"CERT")
        .with_columns(family=c("BKCLASS").replace_strict(commerce,default="other"),
            size_bin=((c("log_assets").rank("ordinal").over(quarter)-1)*5
                                 // c("log_assets").count().over(quarter)).cast(pl.Int8))
        .with_columns(n_group=pl.len().over(quarter,"size_bin","family"),
                      n_size=pl.len().over(quarter,"size_bin"))
        .with_columns(peer_fallback=pl.when(c("size_bin").is_not_null()&(c("n_group")>=30)).then(0)
            .when(c("size_bin").is_not_null()&(c("n_size")>=30)).then(1).otherwise(2).cast(pl.Float64))
        .with_columns(peer_group=pl.when(c("peer_fallback")==0).then(pl.concat_str("size_bin","family",separator="|"))
            .when(c("peer_fallback")==1).then(c("size_bin").cast(pl.String)).otherwise(pl.lit("all")))
        .select(*expand_keys,*[(c(n).rank("average").over(quarter,"peer_group")/
                                c(n).count().over(quarter,"peer_group")).alias(n+"_peerpct") for n in peer_fields],
                "peer_fallback"))

    # State of the peer must agree at both lag endpoints. Keep peers out of their own average.
    state_lookup = reports.select(*expand_keys,
        pl.when(c("STNAME").str.strip_chars().str.len_chars()>0).then(c("STNAME").str.strip_chars()).alias("state"))
    state_current = rows.select(*expand_keys,"qi").join(state_lookup,on=expand_keys,how="left",validate="1:1")
    state_hist = base_history.filter(c("BKCLASS").is_in(list(commerce))).join(
        state_lookup,on=expand_keys,how="left",validate="1:1").filter(c("state").is_not_null())
    def state_lag(k, name):
        return state_hist.select("CERT","state",(c("qi")+k).alias("qi"),c("noncurrent_loans").alias(name))
    state_change = (state_lag(1,"recent").join(state_lag(5,"prior"),on=["CERT","state","qi"],validate="1:1")
        .with_columns(change=c("recent")-c("prior")).filter(c("change").is_finite()))
    state_groups = state_change.group_by("state","qi").agg(c("change").sum().alias("total"),pl.len().alias("number"))
    stress = (state_current.join(state_groups,on=["state","qi"],how="left",validate="m:1")
        .join(state_change.select("CERT","state","qi","change"),on=["CERT","state","qi"],how="left",validate="1:1")
        .with_columns(peer_count=c("number")-c("change").is_not_null().cast(pl.Int64))
        .select(*expand_keys, state_npl_stress=pl.when(c("peer_count")>=20)
                .then((c("total")-c("change").fill_null(0))/c("peer_count"))))
    wide_features = expanded.join(dynamics,on=expand_keys,validate="1:1").join(
        peers,on=expand_keys,validate="1:1").join(stress,on=expand_keys,validate="1:1").select(*expand_keys,*wide_cols).sort(expand_keys)
    assert wide_features.height==rows.height and wide_features.select(expand_keys).equals(expanded.select(expand_keys))
    assert all(wide_features[name].drop_nulls().is_finite().all() for name in wide_cols)
    assert all(wide_features[name].drop_nulls().is_between(0,1,closed="right").all() for name in peer_cols[:-1])
    assert set(wide_features["peer_fallback"].unique()) <= {0,1,2}
    return wide_features, wide_cols, [*expand_cols,*extra_annual]

def deposit_and_ewma_inputs(source,ewma_inputs,target_keys):
    """Deposit growth and EWMA from same-bank history, for the rows in `target_keys`; the only cross-row step is a
    same-quarter percentile (uninsured share, not a model feature)."""
    observed = source.select("CERT","qi","report_period_end","BKCLASS","DEP","DEPDOM","DEPUNINS","ASSET",
        "established_at","k3","flow","flow_EINTEXP","EQ","NCLNLS","LNLSGR")
    for lag in (1,2,3):
        observed = observed.join(source.select("CERT",(c("qi")+lag).alias("qi"),
            *[c(n).alias(f"{n}_{lag}") for n in ("flow","flow_EINTEXP","k3")]),
            on=["CERT","qi"],how="left",validate="1:1")

    def history_values(field):
        return [c(field),*[c(f"{field}_{j}") for j in range(1,4)]]

    age = c("qi")-c("established_at").dt.year()*4-c("established_at").dt.quarter().cast(pl.Int32)+2
    new_bank = (c("established_at")<=c("report_period_end")) & age.is_between(1,3)
    period_count = pl.when(new_bank).then(age).otherwise(4)
    flow_exp = history_values("flow_EINTEXP")
    clean_flags = [~v.fill_null(True) for v in history_values("k3")]
    funding = pl.lit(None,dtype=pl.Float64)
    for k in (1,2,3,4):
        valid = (period_count==k) & pl.all_horizontal(*clean_flags[:k],*[v.is_finite() for v in flow_exp[:k]])
        funding = pl.when(valid).then(pl.sum_horizontal(flow_exp[:k],ignore_nulls=False)*400/k/c("ASSET")).otherwise(funding)
    basics = observed.with_columns(
        eq_assets=pl.when((c("ASSET")>0)&c("EQ").is_finite()).then(100*c("EQ")/c("ASSET")),
        noncurrent_loans=pl.when((c("NCLNLS")==0)&(c("LNLSGR")==0)).then(0.)
          .when((c("LNLSGR")>0)&(c("NCLNLS")>=0)).then(100*c("NCLNLS")/c("LNLSGR")),
        roa_ttm=pl.when((c("ASSET")>0)&pl.all_horizontal(*clean_flags))
          .then(100*pl.sum_horizontal(history_values("flow"),ignore_nulls=False)/c("ASSET")),
        funding_cost_ttm_assets=pl.when(c("ASSET")>0).then(funding),
    ).join(ewma_inputs.select(*cohort_keys,"_bad_revenue","_eff_uncapped"),
          on=cohort_keys,how="left",validate="1:1")
    observed_cols = ["eq_assets","noncurrent_loans","roa_ttm","funding_cost_ttm_assets","_bad_revenue","_eff_uncapped"]
    basics = basics.filter(c("BKCLASS").is_in(["N","NM","SM","SB","SI","SL"]))
    targets = target_keys.join(basics.select(*cohort_keys,"qi","DEP","DEPDOM","DEPUNINS"),on=cohort_keys,
                            how="left",validate="1:1",maintain_order="left")
    assert targets["qi"].null_count()==0
    lookback = targets.select(*cohort_keys,"qi","DEP")
    for lag in range(8):
        extra = ["DEP"] if lag in (1,4) else []
        lagged = basics.select("CERT",(c("qi")+lag).alias("qi"),
            *[c(n).alias(f"{n}_{lag}") for n in [*observed_cols,*extra]])
        lookback = lookback.join(lagged,on=["CERT","qi"],how="left",validate="1:1",maintain_order="left")

    def growth(lag):
        previous = c(f"DEP_{lag}")
        return pl.when((c("DEP")>=0)&c("DEP").is_finite()&(previous>0)&previous.is_finite()).then(
            100*(c("DEP")/previous-1))

    stateless = lookback.select(*cohort_keys,growth(1).alias(deposit_cols[0]),growth(4).alias(deposit_cols[1]),
        *[weighted_quarters([c(f"{n}_{j}") for j in range(8)]).alias(n+"_ewma")
          for n in base_ewma if n!="efficiency_ttm"])
    shares = targets.select(*cohort_keys,pl.when((c("DEPDOM")>0)&c("DEPUNINS").is_between(0,c("DEPDOM"))).then(
        100*c("DEPUNINS")/c("DEPDOM")).alias("uninsured_share"))
    shares = shares.with_columns(
        ((c("uninsured_share").rank("average").over("report_period_end")-0.5)/
          c("uninsured_share").count().over("report_period_end")).alias(deposit_cols[2]))
    stateless = stateless.join(shares.select(*cohort_keys,deposit_cols[2]),on=cohort_keys,how="left",
                              validate="1:1",maintain_order="left")
    eff_lags = lookback.select(*cohort_keys,*[n for n in lookback.columns if n.startswith("_eff_") or n.startswith("_bad_revenue")])
    return stateless, eff_lags

