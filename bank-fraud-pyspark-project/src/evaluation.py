import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pyspark.sql import functions as F
from pyspark.ml.functions import vector_to_array
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    precision_recall_curve, average_precision_score, roc_auc_score,
    precision_score, recall_score, f1_score
)

def spark_predictions_to_pandas(model, spark_df):
    transformed = model.transform(spark_df)
    return (
        transformed.select(
            F.col("Class").cast("int").alias("label"),
            vector_to_array("probability")[1].alias("fraud_probability")
        ).toPandas()
    )

def select_threshold(y_true, probabilities, output_dir,
                     threshold_min=0.01, threshold_max=0.99, step=0.01):
    thresholds = np.arange(threshold_min, threshold_max + 1e-9, step)
    rows = []
    for threshold in thresholds:
        pred = (probabilities >= threshold).astype(int)
        rows.append({
            "threshold": float(threshold),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0)
        })
    table = pd.DataFrame(rows)
    best = table.loc[table["f1"].idxmax()]
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4))
    for metric in ["precision", "recall", "f1"]:
        plt.plot(table["threshold"], table[metric], label=metric.title())
    plt.axvline(best["threshold"], linestyle="--",
                label=f"Selected = {best['threshold']:.2f}")
    plt.xlabel("Decision threshold")
    plt.ylabel("Validation score")
    plt.title("Threshold selection on validation data")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "threshold_analysis.png", dpi=150)
    plt.close()
    return float(best["threshold"]), table

def evaluate_test(y_true, probabilities, threshold, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "selected_threshold": float(threshold),
        "test_roc_auc": float(roc_auc_score(y_true, probabilities)),
        "test_average_precision": float(average_precision_score(y_true, probabilities)),
        "test_precision": float(precision_score(y_true, predictions, zero_division=0)),
        "test_recall": float(recall_score(y_true, predictions, zero_division=0)),
        "test_f1": float(f1_score(y_true, predictions, zero_division=0)),
        "test_rows": int(len(y_true))
    }

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    report = classification_report(y_true, predictions, digits=4, zero_division=0)
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")

    cm = confusion_matrix(y_true, predictions)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Legitimate", "Fraud"])
    disp.plot(values_format="d")
    plt.title(f"Test confusion matrix (threshold={threshold:.2f})")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Test Precision-Recall curve")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "precision_recall_curve.png", dpi=150)
    plt.close()

    print("\\nFinal held-out test metrics:")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print("\\nClassification report:\\n", report)
    return metrics, predictions
