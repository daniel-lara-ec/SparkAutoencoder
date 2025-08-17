import os

from dotenv import load_dotenv
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    OneHotEncoder,
    StandardScaler,
    StringIndexer,
    VectorAssembler,
)
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType

load_dotenv()

AccountName = os.getenv("AZ_ACCOUNT_NAME")
AccountKey = os.getenv("AZ_ACCOUNT_KEY")
RUTA_AZ_CRUDA = "abfss://{}@{}.dfs.core.windows.net".format("zona-raw", AccountName)
RUTA_AZ_PRD = "abfss://{}@{}.dfs.core.windows.net".format(
    "zona-productiva", AccountName
)

# Conectarse al Spark Standalone
spark = (
    SparkSession.builder.appName("PipelineOptimizado")
    .master("spark://localhost:7077")
    .config("spark.executor.memory", "8g")
    .config("spark.driver.memory", "4g")
    .config("spark.driver.host", "localhost")
    .config("spark.jars.packages", "org.apache.hadoop:hadoop-azure:3.3.1")
    .config(
        f"spark.hadoop.fs.azure.account.key.{AccountName}.dfs.core.windows.net",
        AccountKey,
    )
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)

df_base = spark.read.format("parquet").load(f"{RUTA_AZ_PRD}/data/prd/Fuente")

df_filtro = df_base.filter(F.col("recuentoRegistros") >= 6)

df_filtro_2 = df_filtro.withColumn("mF11", F.col("mF11").cast(StringType()))

df = df_filtro_2.withColumn("mF11", F.coalesce(F.col("mF11"), F.lit("NA")))

cat_cols = [
    "mF1",
    "mF2",
    "mF3",
    "mF4",
    "mF5",
    "mF5",
    "mF6",
    "mF7",
    "mF8",
    "mF9",
    "mF10",
    "mF11",
]
num_cols = [
    "N1",
    "N2",
    "N3",
    "N4",
]

indexers = [StringIndexer(inputCol=col, outputCol=f"{col}_idx") for col in cat_cols]

valid_cat_cols = [
    c for c in cat_cols if df.select(F.countDistinct(F.col(c))).collect()[0][0] > 1
]

encoders = [
    OneHotEncoder(inputCol=f"{col}_idx", outputCol=f"{col}_ohe")
    for col in valid_cat_cols
]

assembler_num = VectorAssembler(inputCols=num_cols, outputCol="num_features")

scaler = StandardScaler(
    inputCol="num_features",
    outputCol="num_features_scaled",
    withMean=True,
    withStd=True,
)

assembler_final = VectorAssembler(
    inputCols=[f"{col}_ohe" for col in valid_cat_cols] + ["num_features_scaled"],
    outputCol="features",
)

pipeline = Pipeline(
    stages=indexers + encoders + [assembler_num, scaler, assembler_final]
)

model = pipeline.fit(df)
df_transformed = model.transform(df)

df_transformed.show(truncate=False)

pdf_datos = df_transformed.toPandas()

pdf_datos.to_csv(
    "~/ApacheSpark/mdt_entrenamiento.csv",
    index=False,
    sep=";",
)
