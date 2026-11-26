"""Point-in-time accounting rules: quarterly flows from year-to-date figures, efficiency ratio, source-field
imputation, ratio features, flow fills, labels and the train-only preprocessing of a model fold."""
from datetime import date
import numpy as np
import polars as pl
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler

c = pl.col
keys = ["CERT", "qi"]
cohort_keys = ["CERT","report_period_end"]
ALLOWED_CLASSES = ["N","NM","SM","SB","SI","SL"]

fields = ["CERT","REPDTE","BKCLASS","CALLFORM","ASSET","LIAB","EQ","NCLNLS","LNLSGR","LNATRES",
          "LNLSNET","DEP","OTHBOR","CHBAL","SC","ORE","INTAN","NETINC","NETINCQ","NTLNLS","NTLNLSQ","NONII","NONIIQ",
          "INTINC","EINTEXP","NONIX","ESTYMD","RBC1AAJ",
          "LNRECONS","LNRENRES","LNREMULT","LNRERES","LNCI","LNCON","BRO","FREPP","OFFDOM",
          "RBCT1J","ELNATR","ERNAST","ROE","ROEQ","INTEXPYQ","NIMY","NIMYQ"]

core = ["eq_assets","noncurrent_loans","reserve_loans","roa_ttm","loans_deposits","borrowed_assets","log_assets"]
flags = ["eq_missing_oi","ncl_neg","lnlsgr_neg","lnatres_neg"]
def ratio(numer, denom):
    return pl.when(denom>0).then(100*numer/denom)
def loan_ratio(numer, denom):
    return pl.when((numer==0)&(denom==0)).then(0.0).when(numer>=0).then(ratio(numer,denom))
earnings_features = ["nim_ttm_earning_assets", "noi_ttm_assets", "efficiency_ttm", "funding_cost_ttm_assets"]
balance_features = ["leverage_ratio", "cash_assets", "securities_assets", "retained_earnings_assets"]
floor_fields = {
    "cd_assets": "LNRECONS", "cre_assets": "LNRENRES", "multifam_assets": "LNREMULT",
    "resid_assets": "LNRERES", "ci_assets": "LNCI", "consumer_assets": "LNCON",
    "brokered_assets": "BRO", "fedfunds_repo_assets": "FREPP",
}
additional_features = [*floor_fields, "intangibles_assets", "ore_assets", "loans_assets",
                       "npa_assets", "provision_loans_ttm", "log_age", "log_offices"]
numeric_features = [*core, *earnings_features, *balance_features, *additional_features]
assert len(numeric_features) == len(set(numeric_features)) == 30


def quarterly_reports(raw):
    twins = {"NETINC": "NETINCQ", "NONII": "NONIIQ", "NTLNLS": "NTLNLSQ"}
    cumulative = ["INTINC", "EINTEXP", "NONIX"]
    # Source values remain in raw; field cleaning precedes all feature calculations.
    past = raw.select("CERT", (c("qi") + 1).alias("qi"),
                      c("INTINC").alias("past_intinc"), c("ASSET").alias("past_asset"))
    reports = raw.join(past, on=keys, how="left", validate="1:1")
    intinc_exception = ((c("CERT") == 58216) & (c("report_period_end") == date(2010, 3, 31))
                       & (c("INTINC") == 0))
    valid_past = ((c("past_intinc") >= 0) & c("past_intinc").is_finite()
                  & (c("past_asset") > 0) & c("past_asset").is_finite()
                  & (c("ASSET") > 0) & c("ASSET").is_finite())
    reports = reports.with_columns(
        c("ORE").alias("ORE_source"), c("INTINC").alias("INTINC_source"),
        c("CHBAL").alias("CHBAL_source"), c("SC").alias("SC_source"),
        c("RBC1AAJ").alias("RBC1AAJ_source"),
        ORE=c("ORE").clip(lower_bound=0),
        CHBAL=c("CHBAL").clip(lower_bound=0),
        SC=c("SC").clip(lower_bound=0),
        RBC1AAJ=c("RBC1AAJ").clip(upper_bound=100),
        INTINC=pl.when(intinc_exception)
                 .then(pl.when(valid_past).then(c("past_intinc") / c("past_asset") * c("ASSET")))
                 .otherwise(c("INTINC")),
    )
    previous = reports.select("CERT", (c("qi")+1).alias("qi"),
                              *[c(f).alias("prev_"+f) for f in [*twins, *cumulative, "ELNATR"]])
    panel = reports.join(previous, on=keys, how="left", validate="1:1")
    q1 = c("report_period_end").dt.quarter() == 1
    def quarterly(field):
        return pl.when(q1).then(c(field)).otherwise(c(field)-c("prev_"+field))
    discrepancy = pl.any_horizontal([((quarterly(f)-c(t)).abs()>1).fill_null(False) for f,t in twins.items()])
    drops = pl.sum_horizontal([(c(f)<c("prev_"+f)).fill_null(False).cast(pl.Int8) for f in cumulative])
    earnings_flows = {
        f"flow_{field}": pl.when(~q1 & discrepancy).then(None).otherwise(quarterly(field))
        for field in cumulative
    }
    # A zero YTD expense following positive same-year YTD cannot create negative quarterly expense.
    expense_zero_reset = ~q1 & (c("EINTEXP") == 0) & (c("prev_EINTEXP") > 0)
    earnings_flows["flow_EINTEXP"] = (
        pl.when(expense_zero_reset).then(None).otherwise(earnings_flows["flow_EINTEXP"])
    )
    earnings_flows["flow_NONII"] = pl.coalesce("NONIIQ", quarterly("NONII"))
    panel = panel.with_columns(**earnings_flows,
                               provision_q=pl.when(q1 | ~discrepancy).then(quarterly("ELNATR")),
                               flow=pl.coalesce("NETINCQ", quarterly("NETINC")),
                               k3=(~q1 & ~discrepancy & (drops>=2)),
                               quarter=c("report_period_end").dt.quarter(),
                               form=c("CALLFORM").cast(pl.Int64))

    panel = panel.with_columns(d12=(discrepancy & ~q1),interest_reset=expense_zero_reset.fill_null(False))
    return panel

def fit_eff_cap(reference_values):
    if len(reference_values) < 30:
        raise ValueError("fewer than 30 clean training observations to learn the efficiency cap")
    return float(reference_values.quantile(0.995, interpolation="linear"))

def eff_with_cap(inputs, cap):
    return inputs.with_columns(efficiency_ttm=
        pl.when(c("_bad_revenue") | (c("_eff_uncapped") < 0)).then(cap)
          .when(c("_eff_uncapped").is_finite()).then(c("_eff_uncapped").clip(0, cap))
          .otherwise(None))


def build_eff_inputs(panel):
    # Clean quarterly expenses first. Learn the EFF cap exclusively on train.
    observed_expense = (c("flow_NONIX") >= 0) & c("flow_NONIX").is_finite() & (c("ASSET") > 0)
    panel = panel.with_columns(
        nonix_q_observed=pl.when(observed_expense).then(c("flow_NONIX")),
        nonix_asset_observed=pl.when(observed_expense).then(c("flow_NONIX") / c("ASSET")),
        revenue_q=c("flow_INTINC") - c("flow_EINTEXP") + c("flow_NONII"),
        established_at=c("ESTYMD").cast(pl.Int64, strict=False).cast(pl.String)
            .str.strptime(pl.Date, "%Y%m%d", strict=False),
    )
    expense_history = panel.select(*keys, "nonix_asset_observed")
    for lag in (1, 2, 3, 4):
        panel = panel.join(expense_history.select(
            "CERT", (c("qi") + lag).alias("qi"),
            c("nonix_asset_observed").alias(f"nonix_past_{lag}")),
            on=keys, how="left", validate="1:1")
    panel = panel.with_columns(
        nonix_q_clean=pl.coalesce(
            "nonix_q_observed",
            pl.mean_horizontal([c(f"nonix_past_{lag}") for lag in (1, 2, 3, 4)]) * c("ASSET"),
        )
    )
    eff = panel.select(*keys, "prediction_as_of", "ASSET", "established_at",
                      "report_period_end", expense_0=c("nonix_q_observed"),
                      filled_0=c("nonix_q_clean"), revenue_0=c("revenue_q"),
                      has_0=pl.lit(True))
    history = eff.select("CERT", "qi", "expense_0", "filled_0", "revenue_0")
    for lag in (1, 2, 3):
        eff = eff.join(history.select(
            "CERT", (c("qi") + lag).alias("qi"),
            c("expense_0").alias(f"expense_{lag}"),
            c("filled_0").alias(f"filled_{lag}"),
            c("revenue_0").alias(f"revenue_{lag}"), **{f"has_{lag}": pl.lit(True)}),
            on=keys, how="left", validate="1:1")
    paired = [(c(f"expense_{lag}").is_not_null() & c(f"revenue_{lag}").is_finite()).fill_null(False)
              for lag in range(4)]
    eff = eff.with_columns(
        bad_expense=4-pl.sum_horizontal([c(f"expense_{lag}").is_not_null().cast(pl.Int8) for lag in range(4)]),
        n_reports=pl.sum_horizontal([c(f"has_{lag}").fill_null(False).cast(pl.Int8) for lag in range(4)]),
        n_pairs=pl.sum_horizontal([ok.cast(pl.Int8) for ok in paired]),
        sum_expense_clean=pl.sum_horizontal([pl.when(ok).then(c(f"expense_{lag}")).otherwise(0)
                                           for lag, ok in enumerate(paired)]),
        sum_revenue_clean=pl.sum_horizontal([pl.when(ok).then(c(f"revenue_{lag}")).otherwise(0)
                                           for lag, ok in enumerate(paired)]),
        sum_expense_filled=pl.sum_horizontal([c(f"filled_{lag}") for lag in range(4)], ignore_nulls=False),
        sum_revenue_full=pl.sum_horizontal([c(f"revenue_{lag}") for lag in range(4)], ignore_nulls=False),
    )
    eff = eff.with_columns(de_novo=(
        c("established_at").is_not_null() & (c("established_at") <= c("report_period_end"))
        & (c("report_period_end") < c("established_at").dt.offset_by("1y"))
        & c("n_reports").is_between(1, 3)).fill_null(False))

    eff = eff.with_columns(
        eff_branch=pl.when(c("de_novo")).then(pl.lit("A_de_novo"))
          .when(c("bad_expense") == 2).then(pl.lit("B_two_observed"))
          .when(c("bad_expense") >= 3).then(pl.lit("C_missing"))
          .otherwise(pl.lit("four_quarters")),
        expense_for_eff=pl.when(c("de_novo") | (c("bad_expense") == 2)).then(c("sum_expense_clean"))
          .when(c("bad_expense") <= 1).then(c("sum_expense_filled")),
        revenue_for_eff=pl.when(c("de_novo") | (c("bad_expense") == 2)).then(c("sum_revenue_clean"))
          .when(c("bad_expense") <= 1).then(c("sum_revenue_full")),
    )
    eff = eff.with_columns(pair_count_ok=pl.when(c("de_novo")).then(c("n_pairs") >= 1)
          .when(c("bad_expense") == 2).then(c("n_pairs") == 2)
          .otherwise(c("n_reports") == 4))

    eff = eff.with_columns(
        _eff_uncapped=pl.when(c("pair_count_ok") & (c("revenue_for_eff") > 0))
            .then(100*c("expense_for_eff")/c("revenue_for_eff")),
        _bad_revenue=((c("pair_count_ok") & (c("revenue_for_eff") <= 0))
                      | (c("sum_revenue_full") <= 0)).fill_null(False),
    )
    eff_inputs = eff.select("CERT", "report_period_end", "_bad_revenue", "_eff_uncapped",
        pl.when((c("bad_expense") == 0) & (c("n_pairs") == 4) & (c("sum_revenue_full") > 0) & (c("ASSET") > 0))
          .then(100 * c("sum_expense_clean") / c("sum_revenue_full")).alias("eff_reference"))
    eff_inputs = eff_inputs.with_columns(pl.when(c("eff_reference").is_finite()).then(c("eff_reference")).alias("eff_reference"))
    return panel, eff_inputs

def clean_features(panel, eff_inputs, cap):
    """Ratio features for every eligible bank-quarter. Missing source fields are estimated from the 5 nearest
    training banks (same report form, earlier quarter); the efficiency cap is learned on training rows."""
    def per_asset(field, signed=False):
        valid = c("ASSET")>0
        if not signed:
            valid = valid & (c(field)>=0)
        return pl.when(valid).then(c(field)/c("ASSET"))
    dist_fields = ["d_size","d_equity","d_deposit","d_cash","d_securities","d_borrow"]
    panel = panel.with_columns(d_size=pl.when(c("ASSET")>0).then(c("ASSET").log()),
        d_equity=per_asset("EQ",True), d_deposit=per_asset("DEP"), d_cash=per_asset("CHBAL"),
        d_securities=per_asset("SC"), d_borrow=per_asset("OTHBOR"))
    train = panel.filter(c("eligible") & (c("window")=="train") & (c("ASSET")>0)).sort(keys)
    assert train.height
    matrix = train.select(dist_fields).to_numpy()
    center = np.nanmedian(matrix, axis=0)
    spread = np.diff(np.nanpercentile(matrix,[25,75],axis=0),axis=0)[0]
    sd = np.nanstd(matrix,axis=0)
    spread = np.where(spread>0,spread,np.where(sd>0,sd,1))
    targets = ["NCLNLS","LNLSGR","LNATRES","LNLSNET","DEP","OTHBOR","flow"]
    cols = [*keys,"form","quarter","ASSET",*dist_fields,*targets,"NETINC","NETINCQ"]
    queries = panel.filter(c("eligible") & (c("window")!="history") & (c("ASSET")>0) &
        (pl.any_horizontal([c(f).is_null() for f in targets[:-1]]) |
         (c("flow").is_null() & c("NETINC").is_null() & c("NETINCQ").is_null()) |
         ((c("NCLNLS")>0) & (c("LNLSGR")==0)))).select(cols)
    ledger = []

    def estimate(row, fields, *, joint_loans=False, gross_positive=False):
        pool = train.filter((c("form")==row["form"]) & (c("qi") < row["qi"])) if row["form"] is not None else train.head(0)
        if joint_loans:
            pool = pool.filter((c("NCLNLS")>=0) & (c("LNLSGR")>=0) & (c("NCLNLS")<=c("LNLSGR")))
            if gross_positive:
                pool = pool.filter(c("LNLSGR")>0)
            if row["LNLSGR"] is not None and row["LNLSGR"]>0 and row["NCLNLS"] is None:
                pool = pool.filter(c("NCLNLS")/c("ASSET")<=row["LNLSGR"]/row["ASSET"])
            if row["NCLNLS"] is not None and row["NCLNLS"]>0:
                pool = pool.filter(c("LNLSGR")/c("ASSET")>=row["NCLNLS"]/row["ASSET"])
        elif fields == ["flow"]:
            pool = pool.filter((c("quarter")==row["quarter"]) & c("flow").is_not_null())
        else:
            pool = pool.filter(pl.all_horizontal([c(f)>=0 for f in fields]))
        x = (np.array([row[f] for f in dist_fields], dtype=float)-center)/spread
        for target, axis in [("DEP",2),("OTHBOR",5)]:
            if target in fields:
                x[axis] = np.nan
        delta = (pool.select(dist_fields).to_numpy()-center)/spread - x
        common = np.isfinite(delta)
        count = common.sum(axis=1)
        idx = np.flatnonzero(count>=4)
        values = {f: None for f in fields}
        selected_keys = []
        if len(idx)>=5:
            distance = np.sqrt(np.nansum(delta[idx]**2,axis=1)/count[idx])
            order = np.argsort(distance,kind="stable")[:5]  # pool sorted by CERT, qi
            donors = pool[idx[order]]
            chosen = distance[order]
            weights = (chosen==0).astype(float) if (chosen==0).any() else 1/chosen
            weights = weights/weights.sum()
            for f in fields:
                values[f] = float(np.dot(weights, donors[f].to_numpy()/donors["ASSET"].to_numpy())*row["ASSET"])
            selected_keys = donors.select(keys).rows()
        ledger.append((row["CERT"],row["qi"],"+".join(fields),selected_keys))
        return values

    updates = []
    for row in queries.iter_rows(named=True):
        fill = dict.fromkeys(targets)
        n, g = row["NCLNLS"], row["LNLSGR"]
        if (n is None and (g is None or g>=0)) or (n is not None and n>=0 and
                (g is None or (g==0 and n>0))):
            estimates = estimate(row, ["NCLNLS","LNLSGR"], joint_loans=True, gross_positive=(n is not None and n>0))
            if n is None:
                fill["NCLNLS"] = estimates["NCLNLS"]
            if g is None or (g==0 and (n or fill["NCLNLS"] or 0)>0):
                fill["LNLSGR"] = estimates["LNLSGR"]
        for f in ("LNATRES","LNLSNET","DEP","OTHBOR"):
            if row[f] is None:
                fill[f] = estimate(row,[f])[f]
        if row["NETINC"] is None and row["NETINCQ"] is None and row["flow"] is None:
            fill["flow"] = estimate(row,["flow"])["flow"]
        updates.append((row["CERT"],row["qi"],*[fill[f] for f in targets]))
    schema = {"CERT":panel.schema["CERT"], "qi":panel.schema["qi"], **{"est_"+f:pl.Float64 for f in targets}}
    updates = pl.DataFrame(updates,schema=schema,orient="row")
    panel = panel.join(updates,on=keys,how="left",validate="1:1").with_columns(
        **{f+"_used":pl.coalesce("est_"+f,f) for f in targets})

    def observed_nonnegative(field):
        return pl.when(c(field).is_finite() & (c(field) >= 0)).then(c(field))

    office = c("OFFDOM")
    panel = panel.with_columns(
        intan_nonnegative=pl.when(c("INTAN").is_finite()).then(c("INTAN").clip(lower_bound=0)),
        offices_reported=pl.when(office.is_finite() & (office >= 0) & (office == office.floor())).then(office),
    )
    office_history = panel.select(*keys, "offices_reported")
    for lag in range(1, 5):
        panel = panel.join(office_history.select(
            "CERT", (c("qi")+lag).alias("qi"), c("offices_reported").alias(f"offices_lag_{lag}")),
            on=keys, how="left", validate="1:1")
    panel = panel.with_columns(offices_used=pl.coalesce("offices_reported", *[f"offices_lag_{lag}" for lag in range(1,5)]))
    earnings_fields = ["INTINC","EINTEXP","NONIX","NONII"]
    flow_columns = ["flow_used", *[f"flow_{field}" for field in earnings_fields]]
    timeline = panel.select(*keys, *flow_columns, "k3", "ERNAST", "NOIJQ", "provision_q")
    for lag in (1,2,3):
        prior = timeline.select("CERT",(c("qi")+lag).alias("qi"),
                                c("ERNAST").alias(f"earning_assets_{lag}"), c("NOIJQ").alias(f"noi_{lag}"),
                                c("flow_used").alias(f"flow_{lag}"), c("k3").alias(f"k3_{lag}"),
                                c("provision_q").alias(f"provision_q_{lag}"),
                                *[c(f"flow_{field}").alias(f"flow_{field}_{lag}")
                                  for field in earnings_fields])
        panel = panel.join(prior,on=keys,how="left",validate="1:1")
    ttm = c("flow_used")+c("flow_1")+c("flow_2")+c("flow_3")
    quarantine = pl.any_horizontal([c("k3"),c("k3_1"),c("k3_2"),c("k3_3")])
    noi = [c("NOIJQ"), *[c(f"noi_{lag}") for lag in (1,2,3)]]
    ea = [c("ERNAST"), *[c(f"earning_assets_{lag}") for lag in (1,2,3)]]
    interest = [c("flow_INTINC"), *[c(f"flow_INTINC_{lag}") for lag in (1,2,3)]]
    expense = [c("flow_EINTEXP"), *[c(f"flow_EINTEXP_{lag}") for lag in (1,2,3)]]
    provision = [c("provision_q"), *[c(f"provision_q_{lag}") for lag in (1,2,3)]]
    dirty = [c("k3"), *[c(f"k3_{lag}") for lag in (1,2,3)]]
    opening_quarter = c("established_at").dt.year()*4 + c("established_at").dt.quarter().cast(pl.Int32)-1
    age_quarters = c("qi") - opening_quarter + 1

    def annualized_window(flows, *extra_required):
        periods = pl.lit(None, dtype=pl.Int8)
        for k in (1, 2, 3, 4):
            age_ok = ((age_quarters == k) & (c("established_at") <= c("report_period_end"))
                      if k < 4 else ~age_quarters.is_between(1, 3).fill_null(False))
            required = [v.is_finite() for series in (flows, *extra_required) for v in series[:k]]
            clean = ~pl.any_horizontal([flag.fill_null(True) for flag in dirty[:k]])
            periods = pl.when(age_ok & clean & pl.all_horizontal(required)).then(pl.lit(k, dtype=pl.Int8)).otherwise(periods)
        return periods

    def sum_for_window(values, quarters_used):
        result = pl.lit(None, dtype=pl.Float64)
        for k in (1, 2, 3, 4):
            result = pl.when(quarters_used == k).then(
                pl.sum_horizontal(values[:k], ignore_nulls=False)).otherwise(result)
        return result

    net_interest = [inc - cost for inc, cost in zip(interest, expense, strict=True)]
    panel = panel.with_columns(noi_quarters=annualized_window(noi),
                               funding_quarters=annualized_window(expense),
                               nim_quarters=annualized_window(net_interest, ea),
                               provision_quarters=annualized_window(provision))
    noi_amount = sum_for_window(noi, c("noi_quarters")) * (4 / c("noi_quarters"))
    funding_amount = sum_for_window(expense, c("funding_quarters")) * (4 / c("funding_quarters"))
    net_interest_amount = sum_for_window(net_interest, c("nim_quarters")) * (4 / c("nim_quarters"))
    provision_amount = sum_for_window(provision, c("provision_quarters")) * (4 / c("provision_quarters"))
    ea_mean = sum_for_window(ea, c("nim_quarters")) / c("nim_quarters")
    panel = panel.with_columns(nim_zero_den=(ea_mean == 0).fill_null(False),
                               nim_zero_num=(net_interest_amount == 0).fill_null(False),
                               provision_amount=provision_amount)
    eq_code = ((c("form")==2) & (c("BKCLASS")=="OI") & c("EQ").is_null() &
               (c("ASSET")>0) & (c("ASSET")==c("LIAB"))).fill_null(False)
    signed_net = ((c("LNLSNET")<0) & (c("LNLSGR")>=0) & (c("LNATRES")>c("LNLSGR")) &
                  ((c("LNLSNET")-(c("LNLSGR")-c("LNATRES"))).abs()<=1))
    gross = c("LNLSGR_used")
    reserve = c("LNATRES_used")
    panel = panel.with_columns(
        eq_assets=pl.when(eq_code).then(0.0).otherwise(ratio(c("EQ"),c("ASSET"))),
        noncurrent_loans=loan_ratio(c("NCLNLS_used"),gross),
        reserve_loans=pl.when((reserve>0)&(c("LNLSGR")==0)).then(None).otherwise(loan_ratio(reserve,gross)),
        roa_ttm=pl.when(~quarantine).then(ratio(ttm,c("ASSET"))),
        nim_ttm_earning_assets=pl.when(c("nim_zero_den") & c("nim_zero_num")).then(0.0)
          .otherwise(ratio(net_interest_amount, ea_mean)),
        noi_ttm_assets=ratio(noi_amount, c("ASSET")),
        funding_cost_ttm_assets=ratio(funding_amount, c("ASSET")),
        retained_earnings_assets=ratio(c("EQUPGR"), c("ASSET")),
        loans_deposits=pl.when((c("LNLSNET_used")>=0)|signed_net).then(ratio(c("LNLSNET_used"),c("DEP_used"))),
        borrowed_assets=pl.when(c("OTHBOR_used")>=0).then(ratio(c("OTHBOR_used"),c("ASSET"))),
        leverage_ratio=c("RBC1AAJ"),
        cash_assets=ratio(c("CHBAL"), c("ASSET")),
        securities_assets=ratio(c("SC"), c("ASSET")),
        log_assets=c("d_size"),eq_missing_oi=eq_code.cast(pl.UInt8),
        ncl_neg=(c("NCLNLS")<0).fill_null(False).cast(pl.UInt8),
        lnlsgr_neg=(c("LNLSGR")<0).fill_null(False).cast(pl.UInt8),
        lnatres_neg=(c("LNATRES")<0).fill_null(False).cast(pl.UInt8),
        **{feature: pl.when(c(field).is_finite()).then(ratio(c(field).clip(lower_bound=0), c("ASSET")))
           for feature, field in floor_fields.items()},
        intangibles_assets=ratio(c("intan_nonnegative"), c("ASSET")),
        ore_assets=ratio(c("ORE"), c("ASSET")),
        loans_assets=ratio(observed_nonnegative("LNLSGR"), c("ASSET")),
        npa_assets=ratio(observed_nonnegative("NCLNLS") + c("ORE"), c("ASSET")),
        provision_loans_ttm=pl.when((c("LNLSGR")==0) & (c("provision_amount")==0)).then(0.0)
            .otherwise(ratio(c("provision_amount"), observed_nonnegative("LNLSGR"))),
        log_age=((c("report_period_end") - c("established_at")).dt.total_days() / 365.25).clip(lower_bound=0).log1p(),
        log_offices=c("offices_used").log1p(),
    )

    panel = panel.join(eff_with_cap(eff_inputs, cap).select(*cohort_keys,"efficiency_ttm"),
                       on=cohort_keys, how="left", validate="1:1")
    panel = panel.filter(c("eligible") & (c("window")!="history"))
    assert all(panel[name].drop_nulls().is_finite().all() for name in numeric_features)
    used = {key for *_, members in ledger for key in members}
    assert used <= set(train.select(keys).rows()) and all(q < qi for _, qi, _, m in ledger for _, q in m)
    return panel.select(*cohort_keys,"prediction_as_of","window",*numeric_features,*flags).sort("prediction_as_of","CERT"), len(ledger)

def flow_fill_inputs(cleaned, reports, eff_inputs):
    report_history = reports.select("CERT", "qi", "d12", "interest_reset", "k3", "flow", "flow_INTINC",
                                     "flow_EINTEXP", "flow_NONII", "flow_NONIX", "provision_q", "NOIJQ", "ERNAST")
    rows = cleaned.join(reports.select("CERT", "report_period_end", "qi", "form", "ASSET", "LNLSGR", "established_at"),
                          on=["CERT","report_period_end"], how="left", validate="1:1", maintain_order="left")
    assert rows["qi"].null_count()==0
    flow_inputs = {
        "roa_ttm": ["flow"],
        "noi_ttm_assets": ["NOIJQ"],
        "nim_ttm_earning_assets": ["flow_INTINC", "flow_EINTEXP", "ERNAST"],
        "funding_cost_ttm_assets": ["flow_EINTEXP"],
        "provision_loans_ttm": ["provision_q"],
        "efficiency_ttm": ["flow_INTINC", "flow_EINTEXP", "flow_NONII", "flow_NONIX"],
    }
    window_data = rows.select("CERT", "report_period_end", "qi", "ASSET", "LNLSGR", "established_at", *flow_inputs)
    for lag in range(4):
        window_data = window_data.join(report_history.select("CERT", (c("qi")+lag).alias("qi"),
            **{f"{name}_{lag}":c(name) for name in report_history.columns if name not in {"CERT","qi"}}),
            on=["CERT","qi"], how="left", validate="1:1", maintain_order="left")
    window_data = window_data.join(eff_inputs, on=["CERT","report_period_end"], how="left", validate="1:1")
    age = (c("report_period_end").dt.year()-c("established_at").dt.year())*4 + \
          c("report_period_end").dt.quarter().cast(pl.Int32)-c("established_at").dt.quarter().cast(pl.Int32)+1
    k = pl.when((c("established_at")<=c("report_period_end"))&age.is_between(1,3)).then(age).otherwise(4)
    def actual_gap(required, name):
        count = pl.lit(4) if name == "roa_ttm" else k
        gap = pl.any_horizontal([(count>j) & ~pl.all_horizontal(
            [c(f"{field}_{j}").is_finite().fill_null(False) for field in required]) for j in range(4)])
        dirty = pl.any_horizontal([(count>j) & pl.any_horizontal(
            [c(f"{field}_{j}").fill_null(False) for field in ("k3","d12","interest_reset")]) for j in range(4)])
        return c(name).is_null() & gap & ~dirty

    def safe_denominator(name):
        if name=="provision_loans_ttm":
            return c("LNLSGR") > 0
        if name=="nim_ttm_earning_assets":
            earning_observed = [pl.when(k>j).then(c(f"ERNAST_{j}")).otherwise(None) for j in range(4)]
            return pl.sum_horizontal(earning_observed) > 0
        if name=="efficiency_ttm":
            # At least one observed positive revenue and no known nonpositive aggregate.
            revenue = [c(f"flow_INTINC_{j}")-c(f"flow_EINTEXP_{j}")+c(f"flow_NONII_{j}") for j in range(4)]
            return ~c("_bad_revenue").fill_null(True) & (pl.sum_horizontal(revenue)>0)
        return c("ASSET") > 0

    # The donor is an original observed ratio of the same institution from an earlier quarter.
    donor_history = window_data.select("CERT","qi", *[
        (pl.when(~c("_bad_revenue") & (c("_eff_uncapped")>=0)).then(c("_eff_uncapped"))
          if name=="efficiency_ttm" else c(name)).alias(name) for name in flow_inputs])
    fills = window_data.select("CERT","report_period_end","qi", *[
        (actual_gap(req,name)&safe_denominator(name)).fill_null(False).alias("fill_"+name)
        for name,req in flow_inputs.items()])
    for lag in range(1,5):
        fills = fills.join(donor_history.select("CERT",(c("qi")+lag).alias("qi"), *[
            c(name).alias(f"past_{name}_{lag}") for name in flow_inputs]),
            on=["CERT","qi"], how="left", validate="1:1")
    flow_fills = fills.select("CERT","report_period_end", *[
        pl.when(c("fill_"+name)).then(pl.coalesce(*[f"past_{name}_{j}" for j in range(1,5)]))
          .alias("locf_"+name) for name in flow_inputs])
    rows = rows.join(eff_inputs.select("CERT","report_period_end","eff_reference"),
                     on=["CERT","report_period_end"], how="left", validate="1:1", maintain_order="left")
    return rows, flow_fills

def label_rows(rows, horizon_reports, failure, assistance, selection_cutoff):
    labeled = (rows.join(failure,on="CERT",how="left",validate="m:1")
        .with_columns(maturity=c("prediction_as_of").dt.offset_by("1y").dt.month_end())
        .join(horizon_reports, on=["CERT","maturity"], how="left", validate="m:1")
        .sort("prediction_as_of").join_asof(assistance.sort("assistance_exit"),
            left_on="prediction_as_of", right_on="assistance_exit", by="CERT",
            strategy="forward", allow_exact_matches=False, check_sortedness=False))
    positive = (c("failure_date")>c("prediction_as_of")) & (c("failure_date")<=c("maturity"))
    known_at_score = c("failure_date").is_null() | (c("failure_date")>c("prediction_as_of"))
    observed_negative = c("observed_horizon").fill_null(False)
    failure_precedes_assistance = c("assistance_exit").is_null() | (c("failure_date")<=c("assistance_exit"))
    labeled = labeled.with_columns(y=pl.when((c("maturity")<=selection_cutoff)&known_at_score)
        .then(pl.when(positive & failure_precedes_assistance).then(1)
              .when(~positive.fill_null(False) & observed_negative).then(0)).cast(pl.Int8))
    assert labeled.filter(c("y").is_not_null() & (c("maturity")>selection_cutoff)).is_empty()
    return labeled


key_cols = ["CERT", "report_period_end"]
features = numeric_features
distance_features = ["log_assets", "eq_assets", "cash_assets", "securities_assets", "borrowed_assets"]

def fill_feature_knn(rows, fit_rows, *, standardized=False, feature_cols=None):
    # Select observed donors from the input fold, without feeding estimates back into the pool.
    assert fit_rows.height and fit_rows.select(key_cols).is_unique().all()
    feature_cols = features if feature_cols is None else feature_cols
    model_values = rows.select(feature_cols).to_numpy().copy()
    fitted_values = fit_rows.select(feature_cols).to_numpy()
    row_form, fit_form = rows["form"].to_numpy(), fit_rows["form"].to_numpy()
    row_date, fit_date = rows["prediction_as_of"].to_numpy(), fit_rows["prediction_as_of"].to_numpy()
    for j, target in enumerate(feature_cols):
        missing = ~np.isfinite(model_values[:, j])
        if not missing.any():
            continue
        anchors = [feature_cols.index(f) for f in distance_features if f != target]
        population = fitted_values[:, anchors]
        scale = np.ones(len(anchors))
        if not standardized:
            scale = np.diff(np.nanpercentile(population, [25, 75], axis=0), axis=0)[0]
            scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1)
        fit_x = population / scale
        # Use observed anchors only, regardless of the order of targets.
        row_x = rows.select([feature_cols[i] for i in anchors]).to_numpy() / scale
        available = np.isfinite(fit_x).all(axis=1) & np.isfinite(fitted_values[:, j])
        queries = np.flatnonzero(missing & np.isfinite(row_x).all(axis=1) & np.isfinite(row_form))
        batches = {}
        for idx in queries:
            batches.setdefault((row_date[idx], row_form[idx]), []).append(idx)
        for (quarter_end, report_form), indices in batches.items():
            donors = np.flatnonzero(available & (fit_form == report_form) & (fit_date < quarter_end))
            if donors.size < 5:
                continue
            assert (fit_date[donors] < quarter_end).all()
            distances, matches = cKDTree(fit_x[donors]).query(row_x[indices], k=5)
            at_zero = distances == 0
            weights = 1 / np.where(at_zero, 1, distances)
            weights = np.where(at_zero.any(axis=1, keepdims=True), at_zero, weights)
            model_values[indices, j] = (weights * fitted_values[donors[matches], j]).sum(axis=1) / weights.sum(axis=1)
    return rows.drop("form").with_columns(*[
        pl.Series(f, model_values[:, i], nan_to_null=True) for i, f in enumerate(feature_cols)
    ])

MODEL_FEATURES = tuple(numeric_features)
assert len(MODEL_FEATURES) == 30 and not set(MODEL_FEATURES).intersection(flags)
TWO_TAIL = {"roa_ttm", "noi_ttm_assets", "nim_ttm_earning_assets",
            "provision_loans_ttm", "retained_earnings_assets"}
UPPER_TAIL = {"loans_deposits", "reserve_loans", "funding_cost_ttm_assets",
              "brokered_assets", "fedfunds_repo_assets", "intangibles_assets", "ore_assets"}

def apply_flow_fills(rows, flow_fills, model_features, cap):
    aligned = rows.join(flow_fills, on=key_cols, how="left", validate="1:1", maintain_order="left")
    return aligned.with_columns(*[
        pl.coalesce(name, c("locf_" + name).clip(0, cap) if name == "efficiency_ttm" else c("locf_" + name)).alias(name)
        for name in model_features if "locf_" + name in flow_fills.columns
    ]).select(rows.columns)

def prepare_model_fold(fold_train, fold_eval, eff_inputs, *, needs_complete, flow_fills=None,
                       model_features=MODEL_FEATURES, two_tail=TWO_TAIL, upper_tail=UPPER_TAIL):
    train_keys = fold_train.select(key_cols)
    eval_keys = fold_eval.select(key_cols)
    assert train_keys.is_unique().all() and eval_keys.is_unique().all()
    assert train_keys.join(eval_keys, on=key_cols, how="inner").is_empty()
    train_eff = train_keys.join(eff_inputs, on=key_cols, how="left", validate="1:1")
    cap = fit_eff_cap(train_eff["eff_reference"].drop_nulls())

    def recap(rows):
        inputs = rows.select(key_cols).join(eff_inputs, on=key_cols, how="left", validate="1:1")
        assert inputs["_bad_revenue"].null_count() == 0
        recapped = eff_with_cap(inputs, cap).select(*key_cols, "efficiency_ttm")
        return rows.drop("efficiency_ttm").join(
            recapped, on=key_cols, how="left", validate="1:1", maintain_order="left")

    tx, vx = recap(fold_train), recap(fold_eval)
    if not needs_complete:
        return {"X_train": tx.select(model_features), "X_eval": vx.select(model_features), "eff_cap": cap}

    if flow_fills is not None:
        tx, vx = (apply_flow_fills(rows, flow_fills, model_features, cap) for rows in (tx, vx))

    clip_exprs = []
    winsor_limits = {}
    for name in model_features:
        if name in two_tail | upper_tail:
            low = tx[name].quantile(0.005, interpolation="linear") if name in two_tail else None
            high = tx[name].quantile(0.995, interpolation="linear")
            assert high is not None and np.isfinite(high)
            winsor_limits[name] = (low, high)
            clip_exprs.append(c(name).clip(low, high))
    tx, vx = tx.with_columns(*clip_exprs), vx.with_columns(*clip_exprs)
    # StandardScaler fits observed values per column and preserves NaN at transform.
    scaler = StandardScaler().fit(tx.select(model_features).to_numpy())
    assert np.isfinite(scaler.mean_).all(), "a feature is empty in the fold training rows"

    def standardize(rows):
        if rows.is_empty():
            return rows
        values = scaler.transform(rows.select(model_features).to_numpy())
        return rows.with_columns(*[pl.Series(name, values[:, j], nan_to_null=True)
                                   for j, name in enumerate(model_features)])

    donors = standardize(tx)
    tx = fill_feature_knn(donors, donors, standardized=True, feature_cols=model_features).select(model_features)
    vx = fill_feature_knn(standardize(vx), donors, standardized=True, feature_cols=model_features).select(model_features)
    return {
        "X_train": tx, "X_eval": vx,
        "train_scorable": np.isfinite(tx.to_numpy()).all(axis=1),
        "eval_scorable": np.isfinite(vx.to_numpy()).all(axis=1),
        "eff_cap": cap, "winsor_limits": winsor_limits, "scaler": scaler,
    }
