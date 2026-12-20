from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml import Pipeline

def to_spark_dataframe(spark, pdf):
    df = spark.createDataFrame(pdf)
    for name in df.columns:
        df = df.withColumn(name, F.col(name).cast("double"))
    return df

def split_data(df, seed=42, train_ratio=0.60):
    train_df, remainder = df.randomSplit([train_ratio, 1.0 - train_ratio], seed=seed)
    valid_df, test_df = remainder.randomSplit([0.5, 0.5], seed=seed)
    return train_df, valid_df, test_df

def build_preprocessing_stages(feature_cols):
    assembler = VectorAssembler(
        inputCols=feature_cols,
        outputCol="raw_features",
        handleInvalid="error"
    )
    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="features",
        withMean=True,
        withStd=True
    )
    return assembler, scaler
