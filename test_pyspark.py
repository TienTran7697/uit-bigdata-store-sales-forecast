"""Chạy thử PySpark: đọc 6 file CSV của Store Sales và thử ghi Parquet.
Cách chạy (trong thư mục DoAnMon):  python test_pyspark.py
"""
import os
import sys
import time
from pathlib import Path

# Dùng đúng Python đang chạy cho cả driver và worker (tránh lỗi "Python worker failed to connect" trên Windows)
ROOT_DIR = Path(__file__).resolve().parent
HADOOP_HOME = ROOT_DIR / "tools" / "hadoop"
os.environ["HADOOP_HOME"] = str(HADOOP_HOME)
os.environ["PATH"] = str(HADOOP_HOME / "bin") + os.pathsep + os.environ["PATH"]
import pyspark
os.environ["SPARK_HOME"] = os.path.dirname(pyspark.__file__)   # tránh cảnh báo "Missing Python executable" trên Windows
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession, functions as F

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

spark = (
    SparkSession.builder
    .appName("store-sales-test")
    .master("local[*]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")
print(f"Spark {spark.version} | Python {sys.version.split()[0]}")
print("Spark UI:", spark.sparkContext.uiWebUrl)

# 1. Đọc toàn bộ CSV
t0 = time.time()
tables = {}
for name in ["train", "test", "stores", "oil", "holidays_events", "transactions"]:
    df = spark.read.csv(str(RAW / f"{name}.csv"), header=True, inferSchema=True)
    tables[name] = df
    print(f"{name:<16} {df.count():>10,} dòng  | cột: {', '.join(df.columns)}")
print(f"Đọc xong trong {time.time() - t0:.1f}s\n")

# 2. Vài thống kê nhanh trên train
train = tables["train"]
train.printSchema()
train.agg(
    F.min("date").alias("from"),
    F.max("date").alias("to"),
    F.countDistinct("store_nbr").alias("stores"),
    F.countDistinct("family").alias("families"),
    F.round(F.mean((F.col("sales") == 0).cast("int")), 3).alias("zero_ratio"),
).show()

(train.groupBy("family")
      .agg(F.round(F.sum("sales")).alias("total_sales"))
      .orderBy(F.desc("total_sales"))
      .show(10, truncate=False))

# 3. Thử ghi Parquet (trên Windows, bước này hay lỗi nếu thiếu winutils/HADOOP_HOME)
try:
    out = PROCESSED / "_test_parquet"
    train.limit(1000).write.mode("overwrite").parquet(str(out))
    print("Ghi Parquet OK:", out)
except Exception as e:
    print("Ghi Parquet LỖI:", str(e).splitlines()[0])
    print("=> Cần cài winutils (HADOOP_HOME) hoặc chạy trong WSL2.")

spark.stop()
