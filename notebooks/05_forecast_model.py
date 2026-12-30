# Databricks notebook source
# MAGIC %md
# MAGIC # 05 Forecast model: baselines vs gradient boosting
# MAGIC
# MAGIC `gold.forecast_features` padichi, **time-based split** panni, 3 simple baselines-oda gradient boosting-ai compare pannuvom.
# MAGIC Last 92 naal (Oct to Dec 2025: Navratri, Diwali, Christmas, New Year) test set.
# MAGIC
# MAGIC | Metric | Artham |
# MAGIC | --- | --- |
# MAGIC | MAE | Average error (units) |
# MAGIC | RMSE | Periya errors-ku adhigam penalty |
# MAGIC | WAPE | Total absolute error / total actual. Demand 0-kitta irukkum bodhu MAPE-ai vida safe |

# COMMAND ----------

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

FEAT = "workspace.gold.forecast_features"
PRED = "workspace.gold.demand_forecast"
REF  = "/Volumes/workspace/raw/reference"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Gold features-ai pandas-ku load pannu
# MAGIC 116,960 rows chinna data, so `toPandas()` safe. Periya data-na Spark ML use pannuvom.

# COMMAND ----------

df = spark.table(FEAT).toPandas()
df["order_date"] = pd.to_datetime(df["order_date"])
df = df.sort_values(["outlet_id", "dish_id", "order_date"]).reset_index(drop=True)
print(df.shape, df["order_date"].min().date(), "to", df["order_date"].max().date())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Time-based split
# MAGIC **Random split panna koodaadhu:** future naal-oda row train-la irundhu past naal-ai predict panna model-ku "cheat" aagum (data leakage).
# MAGIC Past-la train, future-la test.

# COMMAND ----------

TEST_DAYS = 92
cutoff = df["order_date"].max() - pd.Timedelta(days=TEST_DAYS - 1)

train = df[(df["order_date"] < cutoff) & df["lag_14"].notna()].copy()
test  = df[df["order_date"] >= cutoff].copy()

print("train:", len(train), f"({train.order_date.min().date()} to {train.order_date.max().date()})")
print("test :", len(test),  f"({test.order_date.min().date()} to {test.order_date.max().date()})")
assert train["order_date"].max() < test["order_date"].min(), "train and test overlap!"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Baselines (model illaama enna accuracy kidaikkum)
# MAGIC Complex model simple baseline-ai jeyikkalana, adhu veen.

# COMMAND ----------

def report(name, actual, pred):
    err  = np.abs(actual - pred)
    mae  = err.mean()
    rmse = np.sqrt(((actual - pred) ** 2).mean())
    wape = err.sum() / actual.sum() * 100
    print(f"{name:<34} MAE {mae:6.2f} | RMSE {rmse:6.2f} | WAPE {wape:5.1f}%")
    return {"model": name, "MAE": round(mae, 2), "RMSE": round(rmse, 2), "WAPE_pct": round(wape, 1)}

y = test["target_units"].values
results = []
results.append(report("Baseline: same day last week", y, test["lag_7"].values))
results.append(report("Baseline: last 7-day average", y, test["rolling_7_avg"].values))
results.append(report("Baseline: last 28-day average", y, test["rolling_28_avg"].values))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Gradient boosting
# MAGIC * `loss="poisson"`: demand oru **count**, adhukku Poisson loss sari (negative predictions varaadhu).
# MAGIC * Categorical columns-ai integer codes-ah maathi `categorical_features` nu solrom.

# COMMAND ----------

cat_cols = ["city", "cuisine", "category", "event_name"]
for c in cat_cols:
    df[c + "_code"] = df[c].astype("category").cat.codes
    train[c + "_code"] = df.loc[train.index, c + "_code"]
    test[c + "_code"]  = df.loc[test.index,  c + "_code"]

num_cols = ["outlet_id", "dish_id", "is_veg", "base_price",
            "day_of_week", "is_weekend", "month", "is_salary_week",
            "is_festival", "is_ipl_day", "rain_flag", "temp_c",
            "lag_1", "lag_7", "lag_14", "rolling_7_avg", "rolling_28_avg"]
features = num_cols + [c + "_code" for c in cat_cols]
is_cat = [f.endswith("_code") for f in features]

model = HistGradientBoostingRegressor(
    loss="poisson", learning_rate=0.05, max_iter=300,
    max_leaf_nodes=31, min_samples_leaf=40,
    categorical_features=is_cat, early_stopping=False, random_state=42)
model.fit(train[features], train["target_units"])

test["pred_gbm"] = model.predict(test[features])
results.append(report("Gradient boosting (Poisson)", y, test["pred_gbm"].values))
display(pd.DataFrame(results))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Model enna kathukkitchu (permutation importance)
# MAGIC Oru feature-oda values-ai shuffle panna error evvalavu yerum? Adhigam yerina, andha feature mukkiyam.

# COMMAND ----------

sample = test.sample(6000, random_state=42)
imp = permutation_importance(model, sample[features], sample["target_units"],
                             n_repeats=3, random_state=42,
                             scoring="neg_mean_absolute_error")
imp_df = (pd.DataFrame({"feature": features, "importance": imp.importances_mean})
            .sort_values("importance", ascending=False).reset_index(drop=True))
display(imp_df.head(12))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: "Answer key" check (truth file)
# MAGIC Generator hidden-ah vacha expected demand-oda nammoda predictions evvalavu kitta irukku?
# MAGIC `expected_orders` = order **lines**. Units-ku maathura: ore line-la average quantity = 0.75x1 + 0.20x2 + 0.05x3 = 1.3.
# MAGIC Actual demand-la **random noise** irukku, adhaan oru model-aal 0% error-ku pogave mudiyaadhu.

# COMMAND ----------

truth = pd.read_csv(f"{REF}/truth/expected_demand_truth.csv", parse_dates=["date"])
truth["truth_units"] = truth["expected_orders"] * 1.3
t = test.merge(truth.rename(columns={"date": "order_date"})[["order_date", "outlet_id", "dish_id", "truth_units"]],
               on=["order_date", "outlet_id", "dish_id"], how="left")
assert t["truth_units"].notna().all(), "truth file did not cover the test period"

report("Noise floor (truth vs actual)", t["target_units"].values, t["truth_units"].values)
report("Gradient boosting vs actual",   t["target_units"].values, t["pred_gbm"].values)
report("Gradient boosting vs TRUTH",    t["truth_units"].values,  t["pred_gbm"].values)
report("Last-week baseline vs TRUTH",   t["truth_units"].values,  t["lag_7"].values)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: Predictions-ai Gold table-ah save pannu
# MAGIC Wastage simulation next step-la idhai use pannum.

# COMMAND ----------

out = test[["order_date", "outlet_id", "dish_id", "dish_name", "target_units", "lag_7", "pred_gbm"]].copy()
out = out.rename(columns={"target_units": "actual_units", "lag_7": "pred_last_week"})
out["pred_gbm"] = out["pred_gbm"].round(2)
out["order_date"] = out["order_date"].dt.date

(spark.createDataFrame(out).write.mode("overwrite")
      .option("overwriteSchema", "true").saveAsTable(PRED))

chk = spark.table(PRED)
print("saved rows:", chk.count(), "| expected:", len(test))
assert chk.count() == len(test)
