# Databricks notebook source
from pyspark.sql import functions as F, Window
from delta.tables import DeltaTable

BRONZE = "workspace.bronze.orders"
SILVER = "workspace.silver.orders"
QUAR   = "workspace.silver.orders_quarantine"

# COMMAND ----------

b = spark.table(BRONZE)

total   = b.count()
dups    = total - b.select("order_id").distinct().count()
bad_qty = b.filter(F.col("quantity").cast("int") <= 0).count()

print("rows:", total, "| duplicate order_ids:", dups, "| quantity <= 0:", bad_qty)
display(b.groupBy("city").count().orderBy("city"))

# COMMAND ----------

typed = (spark.table(BRONZE)
  .withColumn("order_id",     F.col("order_id").cast("long"))
  .withColumn("order_ts",     F.to_timestamp("order_ts"))
  .withColumn("order_date",   F.to_date("order_ts"))
  .withColumn("outlet_id",    F.col("outlet_id").cast("int"))
  .withColumn("city",         F.initcap(F.trim("city")))
  .withColumn("dish_id",      F.col("dish_id").cast("int"))
  .withColumn("quantity",     F.col("quantity").cast("int"))
  .withColumn("unit_price",   F.col("unit_price").cast("decimal(10,2)"))
  .withColumn("discount_pct", F.col("discount_pct").cast("int"))
  .withColumn("rating",       F.col("rating").cast("double"))
  .withColumn("net_amount",   F.round(F.col("quantity") * F.col("unit_price") * (1 - F.col("discount_pct") / 100), 2).cast("decimal(12,2)"))
  .select("order_id", "order_ts", "order_date", "outlet_id", "city", "dish_id",
          "quantity", "unit_price", "discount_pct", "net_amount", "platform",
          "rating", "status", "payment_mode", "_ingested_at", "_source_file"))

# COMMAND ----------

typed.printSchema()
display(typed.limit(5))

print("distinct cities:", typed.select("city").distinct().count())
display(typed.select(
    F.sum(F.col("order_id").isNull().cast("int")).alias("null_order_id"),
    F.sum(F.col("order_ts").isNull().cast("int")).alias("null_order_ts"),
    F.sum(F.col("quantity").isNull().cast("int")).alias("null_quantity")))

# COMMAND ----------

valid = F.coalesce(
    F.col("order_id").isNotNull() & F.col("order_ts").isNotNull()
    & (F.col("quantity") > 0)
    & F.col("status").isin("delivered", "cancelled", "refunded"),
    F.lit(False))

good = typed.filter(valid)

bad = (typed.filter(~valid)
  .withColumn("_reject_reason",
      F.when(F.col("order_id").isNull(), "null order_id")
       .when(F.col("order_ts").isNull(), "bad timestamp")
       .when(~F.coalesce(F.col("quantity") > 0, F.lit(False)), "bad quantity")
       .otherwise("bad status")))

bad.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(QUAR)

# COMMAND ----------

n_typed = typed.count()
n_good  = good.count()
n_bad   = spark.table(QUAR).count()

print("typed:", n_typed, "| good:", n_good, "| quarantine:", n_bad)
assert n_good + n_bad == n_typed, "rows lost!"

display(spark.table(QUAR).groupBy("_reject_reason").count())

# COMMAND ----------

w = Window.partitionBy("order_id").orderBy(
        F.col("_ingested_at").desc(), F.col("_source_file").desc())

silver_new = (good
    .withColumn("rn", F.row_number().over(w))
    .filter("rn = 1")
    .drop("rn"))

if not spark.catalog.tableExists(SILVER):
    silver_new.write.format("delta").saveAsTable(SILVER)
else:
    (DeltaTable.forName(spark, SILVER).alias("t")
        .merge(silver_new.alias("s"), "t.order_id = s.order_id")
        .whenMatchedUpdateAll(condition="s._ingested_at > t._ingested_at")
        .whenNotMatchedInsertAll()
        .execute())

# COMMAND ----------

s = spark.table(SILVER)
n_silver = s.count()
n_unique = s.select("order_id").distinct().count()

print("silver:", n_silver, "| unique order_ids:", n_unique)
assert n_silver == n_unique, "duplicates still in Silver!"

display(s.groupBy("city").count().orderBy("city"))
display(s.groupBy("status").count())

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE HISTORY workspace.silver.orders

# COMMAND ----------

h = spark.sql("DESCRIBE HISTORY workspace.silver.orders")
display(h.select("version", "operation",
    F.col("operationMetrics")["numSourceRows"].alias("source_rows"),
    F.col("operationMetrics")["numTargetRowsInserted"].alias("inserted"),
    F.col("operationMetrics")["numTargetRowsUpdated"].alias("updated")))