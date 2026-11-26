"""Part 5 · Benchmark M0 (logistic regression on seven CAMELS ratios) and a short Spark MLlib demo.

Fixed configuration, written before the first run and never tuned:
- features: Core7 (eq_assets, noncurrent_loans, reserve_loans, roa_ttm, loans_deposits, borrowed_assets, log_assets);
- train: forecast quarters 2002Q2-2009Q4, Validation 2011, test 2013Q1-2025Q2 (the same labelled rows as the
  main models), scored once;
- preprocessing fitted on train rows only: p0.5/p99.5 caps, median imputation, standardisation;
- models: MLlib LogisticRegression (regParam 0.01, no class weights) and GBTClassifier (50 trees, depth 4, seed 42);
  sklearn LogisticRegression with the same preprocessing is the benchmark M0 and the parity reference.
The demo is not used to select or tune any model.
"""

import os
import time

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression as SkLogit
from sklearn.metrics import average_precision_score, roc_auc_score

import common
from processing import JAVA

c = pl.col
CORE7 = ["eq_assets", "noncurrent_loans", "reserve_loans", "roa_ttm", "loans_deposits", "borrowed_assets", "log_assets"]
OUT = common.OUTPUTS / "benchmark"
KEYS = ["CERT", "prediction_as_of"]


def frames(train, validation, test):
    """Core7 columns of the same labelled rows the main models use (train 2002Q2–2009Q4, Validation 2011, test)."""
    pick = lambda f: f.select(*KEYS, "y", *CORE7)
    return pick(train), pick(validation), pick(test)


def caps(train):
    return {f: (train[f].quantile(0.005), train[f].quantile(0.995), train[f].median()) for f in CORE7}


def clean(frame, bounds):
    return frame.with_columns(
        [c(f).clip(lo, hi).fill_null(med).fill_nan(med).alias(f) for f, (lo, hi, med) in bounds.items()]
    )


def sklearn_reference(train, rows, bounds):
    a, b = (clean(f, bounds).select(CORE7).to_numpy() for f in (train, rows))
    mu, sd = a.mean(axis=0), a.std(axis=0)
    model = SkLogit(C=1 / (0.01 * len(a)), max_iter=5000).fit((a - mu) / sd, train["y"])
    return model.predict_proba((b - mu) / sd)[:, 1], model.coef_[0] / sd


def spark_models(train, scored, bounds):
    os.environ.setdefault("JAVA_HOME", JAVA)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import GBTClassifier, LogisticRegression
    from pyspark.ml.feature import StandardScaler, VectorAssembler
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.master("local[*]")
        .appName("bft65b-part5")
        .config("spark.driver.memory", "6g")
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    out, timing = {}, {}
    try:
        def to_spark(f):
            return spark.createDataFrame(
                    clean(f, bounds)
                    .with_columns(
                        c("y").cast(pl.Float64).alias("label")
                    )
                    .drop("y")
                    .to_pandas()
                )
        tr = to_spark(train).cache()
        assemble = VectorAssembler(inputCols=CORE7, outputCol="raw")
        scale = StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True)
        models = {
            "mllib_logit": LogisticRegression(regParam=0.01, elasticNetParam=0.0, maxIter=100),
            "mllib_gbt": GBTClassifier(maxIter=50, maxDepth=4, seed=42),
        }
        for name, model in models.items():
            start = time.perf_counter()
            fitted = Pipeline(stages=[assemble, scale, model]).fit(tr)  # every stage learns from train rows only
            timing[name] = time.perf_counter() - start
            for split, frame in scored.items():
                pred = fitted.transform(to_spark(frame)).select(vector_to_array("probability")[1].alias("p"))
                out[(name, split)] = pred.toPandas()["p"].to_numpy()
            if name == "mllib_logit":
                out["coef"] = np.array(fitted.stages[-1].coefficients.toArray()) / np.array(
                    fitted.stages[1].std.toArray()
                )
        timing["spark_version"] = spark.version
    finally:
        spark.stop()
    return out, timing


def run(train, validation, test_rows=None):
    """Fit M0 (scikit-learn and MLlib) on train; score Validation 2011 and, once the test is open, the test rows.
    The configuration is fixed, so the call before the test and the call after it fit the same models."""
    OUT.mkdir(parents=True, exist_ok=True)
    train, val, test = frames(train, validation, test_rows if test_rows is not None else validation.head(0))
    bounds = caps(train)
    scored = {"validation_2011": val} | ({"test_2013_2025": test} if test_rows is not None else {})
    spark_out, timing = spark_models(train, scored, bounds)
    rows = []
    sk_coef = None
    for split, frame in scored.items():
        y = frame["y"].to_numpy()
        sk_p, sk_coef = sklearn_reference(train, frame, bounds)
        for name, p in (
            ("sklearn_logit", sk_p),
            ("mllib_logit", spark_out[("mllib_logit", split)]),
            ("mllib_gbt", spark_out[("mllib_gbt", split)]),
        ):
            rows.append(
                dict(
                    split=split,
                    model=name,
                    rows=len(y),
                    positive_rows=int(y.sum()),
                    AP=average_precision_score(y, p),
                    ROC_AUC=roc_auc_score(y, p),
                    mean_p=float(p.mean()),
                )
            )
    table = pl.DataFrame(rows)
    coef = pl.DataFrame({"feature": CORE7, "sklearn": sk_coef, "mllib": spark_out["coef"]})
    table.write_csv(OUT / "metrics.csv", float_precision=6)
    coef.write_csv(OUT / "logit_coefficients.csv", float_precision=8)
    common.write_json(
        OUT / "receipt.json",
        dict(
            train_rows=train.height,
            train_positive=int(train["y"].sum()),
            validation_rows=val.height,
            test_rows=test.height if test_rows is not None else None,
            fit_seconds={k: v for k, v in timing.items() if k != "spark_version"},
            spark=timing["spark_version"],
            caps_learned_on="train rows only",
            note="fixed configuration, not tuned; test scored once; demo only",
        ),
    )
    return table, coef


def operational(train, rows, scores):
    """M0 on the common test scoring set (labelled and unlabelled rows), next to M1, with the same quarterly alert
    budgets: alerts, precision and banks caught at 1% / 5%. Same fixed configuration as run(), so AP matches."""
    import evaluate
    rows = rows.join(scores.select(KEYS), on=KEYS, how="semi", maintain_order="left")
    tr = train.select(*KEYS, "y", *CORE7)
    p, _ = sklearn_reference(tr, rows.select(*KEYS, *CORE7), caps(tr))
    both = scores.join(rows.select(KEYS).with_columns(M0=pl.Series(p)), on=KEYS, validate="1:1")
    table = evaluate.table(both, ["M0", "M1"])
    table.write_csv(OUT / "m0_operational.csv", float_precision=6)
    return table
