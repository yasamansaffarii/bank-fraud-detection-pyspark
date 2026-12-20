from pathlib import Path
import pandas as pd

from config import (
    RANDOM_STATE, MAX_ITER, REG_PARAM, ELASTIC_NET_PARAM,
    OPENML_DATASET_ID, OUTPUT_DIR, THRESHOLD_MIN,
    THRESHOLD_MAX, THRESHOLD_STEP
)
from src.spark_session import create_spark
from src.data_loader import download_dataset
from src.preprocessing import to_spark_dataframe, split_data
from src.modeling import add_training_class_weights, train_pipeline
from src.evaluation import (
    spark_predictions_to_pandas, select_threshold, evaluate_test
)
from src.explainability import save_logistic_coefficients

def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    spark = create_spark()
    try:
        # 1. Download and inspect the dataset.
        pdf = download_dataset(OPENML_DATASET_ID)
        pdf.head(10).to_csv(output_dir / "data_preview.csv", index=False)

        # 2. Convert to Spark and split.
        df = to_spark_dataframe(spark, pdf)
        feature_cols = [c for c in df.columns if c != "Class"]
        train_df, valid_df, test_df = split_data(
            df, seed=RANDOM_STATE, train_ratio=0.60
        )

        print(f"Train rows: {train_df.count():,}")
        print(f"Validation rows: {valid_df.count():,}")
        print(f"Test rows: {test_df.count():,}")

        # 3. Weight classes using training split only.
        train_weighted = add_training_class_weights(train_df)

        # 4. Fit Spark ML pipeline.
        model = train_pipeline(
            train_weighted,
            feature_cols,
            max_iter=MAX_ITER,
            reg_param=REG_PARAM,
            elastic_net_param=ELASTIC_NET_PARAM
        )
        print("Model training completed.")

        # 5. Select threshold on validation set only.
        valid_results = spark_predictions_to_pandas(model, valid_df)
        threshold, threshold_table = select_threshold(
            valid_results["label"].to_numpy(),
            valid_results["fraud_probability"].to_numpy(),
            output_dir,
            threshold_min=THRESHOLD_MIN,
            threshold_max=THRESHOLD_MAX,
            step=THRESHOLD_STEP
        )
        threshold_table.to_csv(output_dir / "validation_thresholds.csv", index=False)
        print(f"Selected validation threshold: {threshold:.2f}")

        # 6. Evaluate once on the held-out test set.
        test_results = spark_predictions_to_pandas(model, test_df)
        y_test = test_results["label"].to_numpy()
        probabilities = test_results["fraud_probability"].to_numpy()
        metrics, predictions = evaluate_test(
            y_test, probabilities, threshold, output_dir
        )

        test_results["predicted_class"] = predictions
        test_results.to_csv(output_dir / "test_predictions.csv", index=False)

        # 7. Save model and coefficient-based explanation.
        model_path = output_dir / "spark_pipeline_model"
        model.write().overwrite().save(str(model_path))
        coefficient_table = save_logistic_coefficients(
            model, feature_cols, output_dir
        )

        print("\\nProject completed successfully.")
        print(f"Artifacts saved in: {output_dir.resolve()}")
        print("\\nTop features:")
        print(coefficient_table.head(10).to_string(index=False))
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
