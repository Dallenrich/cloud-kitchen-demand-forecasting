# Databricks notebook source
from pyspark.sql import functions as F

LANDING    = "/Volumes/workspace/raw/landing/orders"
CHECKPOINT = "/Volumes/workspace/raw/landing/_checkpoints/bronze_orders"
SCHEMA_LOC = "/Volumes/workspace/raw/landing/_schemas/bronze_orders"
TARGET     = "workspace.bronze.orders"

# COMMAND ----------

raw = (spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "csv")
    .option("cloudFiles.schemaLocation", SCHEMA_LOC)
    .option("cloudFiles.schemaEvolutionMode", "addNewColumns")
    .option("rescuedDataColumn", "_rescued_data")
    .option("header", True)
    .load(LANDING)
    .withColumn("_ingested_at", F.current_timestamp())
    .withColumn("_source_file", F.col("_metadata.file_path")))

# COMMAND ----------

query = (raw.writeStream
    .option("checkpointLocation", CHECKPOINT)
    .option("mergeSchema", "true")
    .trigger(availableNow=True)
    .toTable(TARGET))

query.awaitTermination()

# COMMAND ----------

df = spark.table(TARGET)
print(df.count())
df.printSchema()
display(df.limit(10))

# COMMAND ----------

display(
    df.groupBy(F.substring("order_ts", 1, 7).alias("month"))
      .agg(F.count("*").alias("rows"), F.count("payment_mode").alias("rows_with_payment_mode"))
      .orderBy("month")
)

# COMMAND ----------

print(spark.table(TARGET).count())

# COMMAND ----------

df = spark.table("workspace.bronze.orders")
print("rows:", df.count())
df.printSchema()

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE HISTORY workspace.bronze.orders