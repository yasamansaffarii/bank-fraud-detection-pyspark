from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from .preprocessing import build_preprocessing_stages

def add_training_class_weights(train_df):
    counts = {
        int(row["Class"]): int(row["count"])
        for row in train_df.groupBy("Class").count().collect()
    }
    if 0 not in counts or 1 not in counts:
        raise ValueError("Training split must contain both classes.")
    positive_weight = counts[0] / counts[1]
    weighted = train_df.withColumn(
        "class_weight",
        F.when(F.col("Class") == 1.0, F.lit(float(positive_weight)))
         .otherwise(F.lit(1.0))
    )
    print(f"Training-only positive-class weight: {positive_weight:.3f}")
    return weighted

def train_pipeline(train_df, feature_cols, max_iter=100,
                   reg_param=0.01, elastic_net_param=0.0):
    assembler, scaler = build_preprocessing_stages(feature_cols)
    classifier = LogisticRegression(
        featuresCol="features",
        labelCol="Class",
        weightCol="class_weight",
        maxIter=max_iter,
        regParam=reg_param,
        elasticNetParam=elastic_net_param
    )
    pipeline = Pipeline(stages=[assembler, scaler, classifier])
    fitted_model = pipeline.fit(train_df)
    return fitted_model
