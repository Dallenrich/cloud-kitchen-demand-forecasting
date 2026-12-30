# Databricks notebook source
# MAGIC %md
# MAGIC # 06 Wastage simulation: "last week's demand" vs forecast model
# MAGIC
# MAGIC **Question:** oru kitchen ovvoru naalum evvalavu prep pannanum? Kammiya prep panna sales poidum, adhigama prep panna food waste.
# MAGIC
# MAGIC Test period (last 92 naal) actual demand-ai vechu rendu prep rules compare pannuvom:
# MAGIC
# MAGIC | Policy | Prep quantity |
# MAGIC | --- | --- |
# MAGIC | Last week's demand | Adhe naal, kadandha vaaram eththana sold aachu (weak baseline) |
# MAGIC | 28-day average | Kadandha 28 naal average (stronger baseline, real kitchens-la idhu maadhiri dhaan pannuvaanga) |
# MAGIC | Forecast model | `pred_gbm` (gradient boosting) |
# MAGIC
# MAGIC Rendu policy-kum oru **safety buffer** (ex: 10 percent extra) serthu, `ceil()` panni prep quantity decide pannum.
# MAGIC
# MAGIC **Assumptions (README-la solla vendiyadhu):**
# MAGIC * Ingredient cost = 35 percent of selling price (assumption, real data illa).
# MAGIC * Prep pannina unit andha naalae vikkalana **waste** (carry-over illa).
# MAGIC * Prep kammiya irundhaa, miss aana unit-oda **gross margin** lost sale.
# MAGIC * Demand = actual units ordered (simulated data).

# COMMAND ----------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PRED        = "workspace.gold.demand_forecast"
FEAT        = "workspace.gold.forecast_features"
OUT_SUMMARY = "workspace.gold.wastage_simulation"
OUT_DISH    = "workspace.gold.wastage_by_dish"
REF         = "/Volumes/workspace/raw/reference"

FOOD_COST_RATIO = 0.35
BUFFERS  = [round(b, 2) for b in np.arange(0.0, 0.61, 0.05)]
POLICIES = {"Last week's demand": "pred_last_week",
            "28-day average":     "pred_avg_28d",
            "Forecast model":     "pred_gbm"}
BASELINES = ["Last week's demand", "28-day average"]
SERVICE_TARGET = 95.0   # fill rate percent

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Predictions and prices load pannu

# COMMAND ----------

pred   = spark.table(PRED).toPandas()
prices = pd.read_csv(f"{REF}/dishes.csv")[["dish_id", "base_price"]]
avg28  = (spark.table(FEAT).select("order_date", "outlet_id", "dish_id", "rolling_28_avg")
                .toPandas().rename(columns={"rolling_28_avg": "pred_avg_28d"}))

sim = (pred.merge(prices, on="dish_id", how="left")
           .merge(avg28, on=["order_date", "outlet_id", "dish_id"], how="left"))
assert len(sim) == len(pred), "join duplicated rows"
assert sim["base_price"].notna().all(), "price missing for some dishes"
assert sim["pred_avg_28d"].notna().all(), "28-day average missing for some rows"
sim["unit_cost"]   = sim["base_price"] * FOOD_COST_RATIO
sim["unit_margin"] = sim["base_price"] - sim["unit_cost"]

n_days = sim["order_date"].nunique()
print("rows:", len(sim), "| days:", n_days, "| total demand (units):", int(sim["actual_units"].sum()))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Simulation function
# MAGIC Ovvoru **outlet x dish x naal**-kum:
# MAGIC * `prep = ceil(prediction x (1 + buffer))`
# MAGIC * `sold = min(prep, demand)`
# MAGIC * `waste = prep - sold`, `lost = demand - sold`
# MAGIC
# MAGIC Reconciliation check: `sold + waste = prep` and `sold + lost = demand`.

# COMMAND ----------

def simulate(frame, pred_col, buffer):
    prep   = np.ceil(frame[pred_col].clip(lower=0) * (1 + buffer))
    demand = frame["actual_units"]
    sold   = np.minimum(prep, demand)
    waste  = prep - sold
    lost   = demand - sold
    assert np.allclose(sold + waste, prep) and np.allclose(sold + lost, demand)
    return pd.DataFrame({
        "prep": prep, "sold": sold, "waste": waste, "lost": lost,
        "waste_cost":  waste * frame["unit_cost"],
        "lost_margin": lost  * frame["unit_margin"]})

def summarize(policy, pred_col, buffer):
    r = simulate(sim, pred_col, buffer)
    return {"policy": policy, "buffer_pct": int(round(buffer * 100)),
            "units_prepared": int(r.prep.sum()), "units_sold": int(r.sold.sum()),
            "units_wasted": int(r.waste.sum()), "units_lost": int(r.lost.sum()),
            "fill_rate_pct": round(r.sold.sum() / sim["actual_units"].sum() * 100, 1),
            "waste_pct": round(r.waste.sum() / r.prep.sum() * 100, 1),
            "waste_cost": int(round(r.waste_cost.sum())),
            "lost_margin": int(round(r.lost_margin.sum())),
            "total_cost": int(round(r.waste_cost.sum() + r.lost_margin.sum()))}

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Buffers-ai maathi maathi try pannu (3 policies x 13 buffers)

# COMMAND ----------

results = pd.DataFrame([summarize(p, c, b) for p, c in POLICIES.items() for b in BUFFERS])
display(results)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Rendu vidhamaana comparison
# MAGIC **A. Cost-optimal buffer:** total cost (waste + lost margin) kammiya irukkura buffer, ovvoru policy-kum.
# MAGIC **B. Same service level:** fill rate 95 percent-ku kuraiyaama irukka thevaiyaana kuraindha buffer. Andha neram evvalavu waste?

# COMMAND ----------

best = results.loc[results.groupby("policy")["total_cost"].idxmin()].set_index("policy")
display(best.reset_index())

model = best.loc["Forecast model"]
for base in BASELINES:
    b = best.loc[base]
    saving = int(b["total_cost"] - model["total_cost"])
    print(f"A. Cost-optimal vs {base}: Rs {int(b['total_cost']):,} -> Rs {int(model['total_cost']):,} "
          f"| saving Rs {saving:,} ({saving / b['total_cost'] * 100:.1f}%) in {n_days} days")

ok = results[results["fill_rate_pct"] >= SERVICE_TARGET]
at_target = ok.loc[ok.groupby("policy")["waste_cost"].idxmin()].set_index("policy")
display(at_target.reset_index())

m_waste = at_target.loc["Forecast model", "waste_cost"]
for base in BASELINES:
    w = at_target.loc[base, "waste_cost"]
    print(f"B. At >= {SERVICE_TARGET:.0f}% fill rate vs {base}: waste Rs {int(w):,} -> Rs {int(m_waste):,} "
          f"| {(w - m_waste) / w * 100:.1f}% less waste")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Trade-off curve
# MAGIC X-axis: fill rate (evvalavu demand-ai serve panrom). Y-axis: waste cost. **Kuraindha-idathu, valadhu-pakkam** nalladhu.

# COMMAND ----------

fig, ax = plt.subplots(figsize=(8, 5))
for policy, g in results.groupby("policy"):
    g = g.sort_values("buffer_pct")
    ax.plot(g["fill_rate_pct"], g["waste_cost"], marker="o", label=policy)
ax.axvline(SERVICE_TARGET, linestyle="--", linewidth=1)
ax.set_xlabel("Fill rate (% of demand served)")
ax.set_ylabel(f"Waste cost over {n_days} days (Rs)")
ax.set_title("Waste vs service level: forecast model vs last week's demand")
ax.legend()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Dish-wise breakdown (dashboard-ku)
# MAGIC Ovvoru policy-oda cost-optimal buffer-la, evvalavu waste and lost margin ovvoru dish-kum.

# COMMAND ----------

rows = []
for policy, pred_col in POLICIES.items():
    b = best.loc[policy, "buffer_pct"] / 100
    r = simulate(sim, pred_col, b)
    d = pd.concat([sim[["dish_id", "dish_name"]], r], axis=1)
    agg = (d.groupby(["dish_id", "dish_name"])
             .agg(units_wasted=("waste", "sum"), units_lost=("lost", "sum"),
                  waste_cost=("waste_cost", "sum"), lost_margin=("lost_margin", "sum"))
             .reset_index())
    agg["policy"], agg["buffer_pct"] = policy, int(round(b * 100))
    rows.append(agg)
by_dish = pd.concat(rows, ignore_index=True).round(0)
display(by_dish[by_dish["policy"] == "28-day average"].sort_values("waste_cost", ascending=False).head(8))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: Results-ai Gold tables-ah save pannu

# COMMAND ----------

results["food_cost_ratio"] = FOOD_COST_RATIO
(spark.createDataFrame(results).write.mode("overwrite")
      .option("overwriteSchema", "true").saveAsTable(OUT_SUMMARY))
(spark.createDataFrame(by_dish).write.mode("overwrite")
      .option("overwriteSchema", "true").saveAsTable(OUT_DISH))

print("wastage_simulation rows:", spark.table(OUT_SUMMARY).count(), "| expected:", len(results))
print("wastage_by_dish rows:", spark.table(OUT_DISH).count(), "| expected:", len(by_dish))
assert spark.table(OUT_SUMMARY).count() == len(results)
assert spark.table(OUT_DISH).count() == len(by_dish)
