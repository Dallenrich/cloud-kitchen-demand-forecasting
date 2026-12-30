# Databricks notebook source
# MAGIC %md
# MAGIC # 04 Gold: daily demand, date spine and forecast features
# MAGIC
# MAGIC Silver table-ai mattum padikkum (cleaning thirumba run aagaadhu). Moonu Gold tables create aagum:
# MAGIC
# MAGIC | Table | Enna |
# MAGIC | --- | --- |
# MAGIC | `gold.daily_demand` | Per date, outlet, dish: orders, units, revenue |
# MAGIC | `gold.demand_full` | Same, but zero-demand days-um irukkum (date spine) |
# MAGIC | `gold.forecast_features` | `demand_full` plus calendar, weather, lags, rolling averages |

# COMMAND ----------

from pyspark.sql import functions as F, Window

SILVER      = "workspace.silver.orders"
GOLD_DEMAND = "workspace.gold.daily_demand"
GOLD_FULL   = "workspace.gold.demand_full"
GOLD_FEAT   = "workspace.gold.forecast_features"
REF         = "/Volumes/workspace/raw/reference"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Daily demand
# MAGIC Order rows-ai **naal x outlet x dish** level-ku aggregate pannuvom. `groupBy` oru shuffle.
# MAGIC `order_date` event date (file date illa), so late rows correct naal-ku serum.

# COMMAND ----------

silver = spark.table(SILVER)

daily = (silver
    .groupBy("order_date", "outlet_id", "city", "dish_id")
    .agg(
        F.count("*").alias("order_lines"),
        F.sum("quantity").alias("units_ordered"),
        F.sum(F.when(F.col("status") == "cancelled", F.col("quantity"))
               .otherwise(0)).alias("units_cancelled"),
        F.sum(F.when(F.col("status") != "cancelled", F.col("quantity"))
               .otherwise(0)).alias("units_fulfilled"),
        F.sum(F.when(F.col("status") == "delivered", F.col("net_amount"))
               .otherwise(0)).alias("revenue")))

(daily.write.mode("overwrite")
      .option("overwriteSchema", "true")
      .saveAsTable(GOLD_DEMAND))

# COMMAND ----------

# Verify: Gold units must equal Silver units (reconciliation)
d = spark.table(GOLD_DEMAND)
gold_units   = d.agg(F.sum("units_ordered")).first()[0]
silver_units = silver.agg(F.sum("quantity")).first()[0]
print("daily_demand rows:", d.count())
print("units match Silver:", gold_units == silver_units)
assert gold_units == silver_units, "units lost between Silver and Gold!"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Date spine (missing zeros)
# MAGIC Oru naal-la oru dish-ku order illaina `daily_demand`-la row-ae irukkaadhu. Forecast model-ku
# MAGIC "0 demand" oru real value. Ellaa **date x outlet x dish** combinations-ayum create panni
# MAGIC left join pannuvom. Idhu irundha dhaan lag features-la `rowsBetween` correct-ah velai seiyyum
# MAGIC (oru row = oru naal).

# COMMAND ----------

outlets = (spark.read.option("header", True).option("inferSchema", True)
           .csv(f"{REF}/outlets.csv").select("outlet_id", "city"))
dishes  = (spark.read.option("header", True).option("inferSchema", True)
           .csv(f"{REF}/dishes.csv")
           .select("dish_id", "dish_name", "cuisine", "category", "is_veg", "base_price"))

# COMMAND ----------

bounds = silver.agg(F.min("order_date").alias("d0"),
                    F.max("order_date").alias("d1")).first()

dates = spark.range(1).select(
    F.explode(F.sequence(F.lit(bounds.d0), F.lit(bounds.d1))).alias("order_date"))

spine = dates.crossJoin(outlets).crossJoin(dishes)

full = (spine
    .join(spark.table(GOLD_DEMAND).drop("city"),
          ["order_date", "outlet_id", "dish_id"], "left"))

for c in ["order_lines", "units_ordered", "units_cancelled", "units_fulfilled"]:
    full = full.withColumn(c, F.coalesce(F.col(c), F.lit(0)))
full = full.withColumn("revenue",
        F.coalesce(F.col("revenue"), F.lit(0)).cast("decimal(14,2)"))

(full.write.mode("overwrite")
     .option("overwriteSchema", "true")
     .saveAsTable(GOLD_FULL))

# COMMAND ----------

# Verify the spine
f = spark.table(GOLD_FULL)
n_days    = f.select("order_date").distinct().count()
expected  = n_days * outlets.count() * dishes.count()
print("rows:", f.count(), "| expected:", expected)
assert f.count() == expected, "spine incomplete!"
print("zero-demand rows:", f.filter("units_ordered = 0").count())
print("units match Silver:", f.agg(F.sum("units_ordered")).first()[0] == silver_units)
display(f.groupBy("dish_name").agg(F.sum("units_ordered").alias("units"))
         .orderBy(F.col("units").desc()))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Forecast features
# MAGIC Model-ku inputs: calendar, weather, lags, rolling averages.
# MAGIC
# MAGIC **Data leakage rule:** oru naal-oda feature-la andha naal-oda units kalandhu irukka koodaadhu.
# MAGIC Adhaan rolling average `rowsBetween(-7, -1)` (munnadiya 7 naal, indha naal illa).

# COMMAND ----------

cal = (spark.read.option("header", True).csv(f"{REF}/calendar_events.csv")
       .select(F.to_date("date").alias("order_date"),
               F.col("event").alias("event_name"),
               (F.col("is_ipl_day") == "True").cast("int").alias("is_ipl_day")))

weather = (spark.read.option("header", True).csv(f"{REF}/weather_sim.csv")
       .select(F.to_date("date").alias("order_date"), "city",
               F.col("rain_flag").cast("int").alias("rain_flag"),
               F.col("temp_c").cast("double").alias("temp_c")))

# COMMAND ----------

w   = Window.partitionBy("outlet_id", "dish_id").orderBy("order_date")
w7  = w.rowsBetween(-7, -1)
w28 = w.rowsBetween(-28, -1)

feat = (spark.table(GOLD_FULL)
    .join(cal, "order_date", "left")
    .join(weather, ["order_date", "city"], "left")
    # calendar features (Monday = 0 ... Sunday = 6)
    .withColumn("day_of_week", (F.dayofweek("order_date") + 5) % 7)
    .withColumn("is_weekend", (F.col("day_of_week") >= 5).cast("int"))
    .withColumn("month", F.month("order_date"))
    .withColumn("is_salary_week", (F.dayofmonth("order_date") <= 7).cast("int"))
    .withColumn("is_festival", (F.col("event_name") != "none").cast("int"))
    # history features (only past days)
    .withColumn("lag_1",  F.lag("units_ordered", 1).over(w))
    .withColumn("lag_7",  F.lag("units_ordered", 7).over(w))
    .withColumn("lag_14", F.lag("units_ordered", 14).over(w))
    .withColumn("rolling_7_avg",  F.round(F.avg("units_ordered").over(w7), 2))
    .withColumn("rolling_28_avg", F.round(F.avg("units_ordered").over(w28), 2))
    .select("order_date", "outlet_id", "city", "dish_id", "dish_name",
            "cuisine", "category", "is_veg", "base_price",
            "day_of_week", "is_weekend", "month", "is_salary_week",
            "event_name", "is_festival", "is_ipl_day",
            "rain_flag", "temp_c",
            "lag_1", "lag_7", "lag_14", "rolling_7_avg", "rolling_28_avg",
            F.col("units_ordered").alias("target_units")))

(feat.write.mode("overwrite")
     .option("overwriteSchema", "true")
     .saveAsTable(GOLD_FEAT))

# COMMAND ----------

# Verify features
ft = spark.table(GOLD_FEAT)
n = ft.count()
combos = outlets.count() * dishes.count()
print("rows:", n, "| expected:", expected)
assert n == expected

dups = n - ft.select("order_date", "outlet_id", "dish_id").distinct().count()
print("duplicate keys:", dups)
assert dups == 0

row = ft.agg(
    F.sum(F.col("lag_7").isNull().cast("int")).alias("lag_7_nulls"),
    F.sum(F.col("lag_14").isNull().cast("int")).alias("lag_14_nulls"),
    F.sum(F.col("temp_c").isNull().cast("int")).alias("weather_nulls"),
    F.sum(F.col("event_name").isNull().cast("int")).alias("calendar_nulls")).first()
print(row)
assert row.lag_7_nulls == 7 * combos, "lag_7 should be null only for the first 7 days"
assert row.lag_14_nulls == 14 * combos
assert row.weather_nulls == 0 and row.calendar_nulls == 0, "calendar or weather join missed rows"

# COMMAND ----------

# Spot check: lag_1 on a row must equal units_ordered of the previous row
display(ft.filter((F.col("outlet_id") == 1) & (F.col("dish_id") == 1))
          .orderBy("order_date")
          .select("order_date", "target_units", "lag_1", "lag_7", "rolling_7_avg",
                  "event_name", "rain_flag")
          .limit(15))
