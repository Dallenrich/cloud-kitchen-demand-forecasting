{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 0,
   "metadata": {
    "application/vnd.databricks.v1+cell": {
     "cellMetadata": {
      "byteLimit": 2048000,
      "rowLimit": 10000
     },
     "inputWidgets": {},
     "nuid": "ae5a5c47-e0da-4621-844d-ff9fa48785da",
     "showTitle": false,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "outputs": [],
   "source": [
    "from pyspark.sql import functions as F, Window\n",
    "from delta.tables import DeltaTable\n",
    "\n",
    "BRONZE = \"workspace.bronze.orders\"\n",
    "SILVER = \"workspace.silver.orders\"\n",
    "QUAR   = \"workspace.silver.orders_quarantine\""
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 0,
   "metadata": {
    "application/vnd.databricks.v1+cell": {
     "cellMetadata": {
      "byteLimit": 2048000,
      "rowLimit": 10000
     },
     "inputWidgets": {},
     "nuid": "11bde04c-c00a-4583-a390-e9e4649b59bb",
     "showTitle": false,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "outputs": [],
   "source": [
    "b = spark.table(BRONZE)\n",
    "\n",
    "total   = b.count()\n",
    "dups    = total - b.select(\"order_id\").distinct().count()\n",
    "bad_qty = b.filter(F.col(\"quantity\").cast(\"int\") <= 0).count()\n",
    "\n",
    "print(\"rows:\", total, \"| duplicate order_ids:\", dups, \"| quantity <= 0:\", bad_qty)\n",
    "display(b.groupBy(\"city\").count().orderBy(\"city\"))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 0,
   "metadata": {
    "application/vnd.databricks.v1+cell": {
     "cellMetadata": {
      "byteLimit": 2048000,
      "rowLimit": 10000
     },
     "inputWidgets": {},
     "nuid": "63d3d3a0-d731-4161-9905-c1f1cea7678c",
     "showTitle": false,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "outputs": [],
   "source": [
    "typed = (spark.table(BRONZE)\n",
    "  .withColumn(\"order_id\",     F.col(\"order_id\").cast(\"long\"))\n",
    "  .withColumn(\"order_ts\",     F.to_timestamp(\"order_ts\"))\n",
    "  .withColumn(\"order_date\",   F.to_date(\"order_ts\"))\n",
    "  .withColumn(\"outlet_id\",    F.col(\"outlet_id\").cast(\"int\"))\n",
    "  .withColumn(\"city\",         F.initcap(F.trim(\"city\")))\n",
    "  .withColumn(\"dish_id\",      F.col(\"dish_id\").cast(\"int\"))\n",
    "  .withColumn(\"quantity\",     F.col(\"quantity\").cast(\"int\"))\n",
    "  .withColumn(\"unit_price\",   F.col(\"unit_price\").cast(\"decimal(10,2)\"))\n",
    "  .withColumn(\"discount_pct\", F.col(\"discount_pct\").cast(\"int\"))\n",
    "  .withColumn(\"rating\",       F.col(\"rating\").cast(\"double\"))\n",
    "  .withColumn(\"net_amount\",   F.round(F.col(\"quantity\") * F.col(\"unit_price\") * (1 - F.col(\"discount_pct\") / 100), 2).cast(\"decimal(12,2)\"))\n",
    "  .select(\"order_id\", \"order_ts\", \"order_date\", \"outlet_id\", \"city\", \"dish_id\",\n",
    "          \"quantity\", \"unit_price\", \"discount_pct\", \"net_amount\", \"platform\",\n",
    "          \"rating\", \"status\", \"payment_mode\", \"_ingested_at\", \"_source_file\"))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 0,
   "metadata": {
    "application/vnd.databricks.v1+cell": {
     "cellMetadata": {
      "byteLimit": 2048000,
      "rowLimit": 10000
     },
     "inputWidgets": {},
     "nuid": "dd536997-11d2-42bf-8fff-8e20ec9530ff",
     "showTitle": false,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "outputs": [],
   "source": [
    "typed.printSchema()\n",
    "display(typed.limit(5))\n",
    "\n",
    "print(\"distinct cities:\", typed.select(\"city\").distinct().count())\n",
    "display(typed.select(\n",
    "    F.sum(F.col(\"order_id\").isNull().cast(\"int\")).alias(\"null_order_id\"),\n",
    "    F.sum(F.col(\"order_ts\").isNull().cast(\"int\")).alias(\"null_order_ts\"),\n",
    "    F.sum(F.col(\"quantity\").isNull().cast(\"int\")).alias(\"null_quantity\")))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 0,
   "metadata": {
    "application/vnd.databricks.v1+cell": {
     "cellMetadata": {
      "byteLimit": 2048000,
      "rowLimit": 10000
     },
     "inputWidgets": {},
     "nuid": "a700aa51-86d7-47ab-9359-75cc083d2e05",
     "showTitle": false,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "outputs": [],
   "source": [
    "valid = F.coalesce(\n",
    "    F.col(\"order_id\").isNotNull() & F.col(\"order_ts\").isNotNull()\n",
    "    & (F.col(\"quantity\") > 0)\n",
    "    & F.col(\"status\").isin(\"delivered\", \"cancelled\", \"refunded\"),\n",
    "    F.lit(False))\n",
    "\n",
    "good = typed.filter(valid)\n",
    "\n",
    "bad = (typed.filter(~valid)\n",
    "  .withColumn(\"_reject_reason\",\n",
    "      F.when(F.col(\"order_id\").isNull(), \"null order_id\")\n",
    "       .when(F.col(\"order_ts\").isNull(), \"bad timestamp\")\n",
    "       .when(~F.coalesce(F.col(\"quantity\") > 0, F.lit(False)), \"bad quantity\")\n",
    "       .otherwise(\"bad status\")))\n",
    "\n",
    "bad.write.mode(\"overwrite\").option(\"overwriteSchema\", \"true\").saveAsTable(QUAR)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 0,
   "metadata": {
    "application/vnd.databricks.v1+cell": {
     "cellMetadata": {
      "byteLimit": 2048000,
      "rowLimit": 10000
     },
     "inputWidgets": {},
     "nuid": "89d8ed8a-ea5a-4214-a654-5476906d8300",
     "showTitle": false,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "outputs": [],
   "source": [
    "n_typed = typed.count()\n",
    "n_good  = good.count()\n",
    "n_bad   = spark.table(QUAR).count()\n",
    "\n",
    "print(\"typed:\", n_typed, \"| good:\", n_good, \"| quarantine:\", n_bad)\n",
    "assert n_good + n_bad == n_typed, \"rows lost!\"\n",
    "\n",
    "display(spark.table(QUAR).groupBy(\"_reject_reason\").count())"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 0,
   "metadata": {
    "application/vnd.databricks.v1+cell": {
     "cellMetadata": {
      "byteLimit": 2048000,
      "rowLimit": 10000
     },
     "inputWidgets": {},
     "nuid": "7c14642c-2f3f-4e9b-a3d0-7725dd9d9438",
     "showTitle": false,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "outputs": [],
   "source": [
    "w = Window.partitionBy(\"order_id\").orderBy(\n",
    "        F.col(\"_ingested_at\").desc(), F.col(\"_source_file\").desc())\n",
    "\n",
    "silver_new = (good\n",
    "    .withColumn(\"rn\", F.row_number().over(w))\n",
    "    .filter(\"rn = 1\")\n",
    "    .drop(\"rn\"))\n",
    "\n",
    "if not spark.catalog.tableExists(SILVER):\n",
    "    silver_new.write.format(\"delta\").saveAsTable(SILVER)\n",
    "else:\n",
    "    (DeltaTable.forName(spark, SILVER).alias(\"t\")\n",
    "        .merge(silver_new.alias(\"s\"), \"t.order_id = s.order_id\")\n",
    "        .whenMatchedUpdateAll(condition=\"s._ingested_at > t._ingested_at\")\n",
    "        .whenNotMatchedInsertAll()\n",
    "        .execute())"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 0,
   "metadata": {
    "application/vnd.databricks.v1+cell": {
     "cellMetadata": {
      "byteLimit": 2048000,
      "rowLimit": 10000
     },
     "inputWidgets": {},
     "nuid": "924797ab-bf0e-4ea4-a38b-da3ed4a9b8b5",
     "showTitle": false,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "outputs": [],
   "source": [
    "s = spark.table(SILVER)\n",
    "n_silver = s.count()\n",
    "n_unique = s.select(\"order_id\").distinct().count()\n",
    "\n",
    "print(\"silver:\", n_silver, \"| unique order_ids:\", n_unique)\n",
    "assert n_silver == n_unique, \"duplicates still in Silver!\"\n",
    "\n",
    "display(s.groupBy(\"city\").count().orderBy(\"city\"))\n",
    "display(s.groupBy(\"status\").count())"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 0,
   "metadata": {
    "application/vnd.databricks.v1+cell": {
     "cellMetadata": {
      "byteLimit": 2048000,
      "implicitDf": true,
      "rowLimit": 10000
     },
     "inputWidgets": {},
     "nuid": "fe5e3abd-e125-4868-be32-3951ba47c2a0",
     "showTitle": false,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "outputs": [],
   "source": [
    "%sql\n",
    "DESCRIBE HISTORY workspace.silver.orders"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 0,
   "metadata": {
    "application/vnd.databricks.v1+cell": {
     "cellMetadata": {
      "byteLimit": 2048000,
      "rowLimit": 10000
     },
     "inputWidgets": {},
     "nuid": "4968a97e-3a3b-45e3-b9ed-c196a9654b8e",
     "showTitle": false,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "outputs": [],
   "source": [
    "h = spark.sql(\"DESCRIBE HISTORY workspace.silver.orders\")\n",
    "display(h.select(\"version\", \"operation\",\n",
    "    F.col(\"operationMetrics\")[\"numSourceRows\"].alias(\"source_rows\"),\n",
    "    F.col(\"operationMetrics\")[\"numTargetRowsInserted\"].alias(\"inserted\"),\n",
    "    F.col(\"operationMetrics\")[\"numTargetRowsUpdated\"].alias(\"updated\")))"
   ]
  }
 ],
 "metadata": {
  "application/vnd.databricks.v1+notebook": {
   "computePreferences": null,
   "dashboards": [],
   "environmentMetadata": {
    "base_environment": "",
    "environment_version": "6"
   },
   "inputWidgetPreferences": null,
   "language": "python",
   "notebookMetadata": {
    "mostRecentlyExecutedCommandWithImplicitDF": {
     "commandId": 6946347381978302,
     "dataframes": [
      "_sqldf"
     ]
    },
    "pythonIndentUnit": 4
   },
   "notebookName": "03_silver_clean",
   "widgets": {}
  },
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 0
}
