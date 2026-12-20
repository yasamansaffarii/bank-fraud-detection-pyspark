from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def save_logistic_coefficients(model, feature_cols, output_dir):
    """Save standardized Logistic Regression coefficients as a baseline explanation."""
    classifier = model.stages[-1]
    coefficients = np.asarray(classifier.coefficients)
    result = pd.DataFrame({
        "feature": feature_cols,
        "coefficient": coefficients,
        "absolute_coefficient": np.abs(coefficients)
    }).sort_values("absolute_coefficient", ascending=False)

    output_dir = Path(output_dir)
    result.to_csv(output_dir / "feature_coefficients.csv", index=False)

    plt.figure(figsize=(9, 6))
    sns.barplot(
        data=result.head(15),
        x="absolute_coefficient",
        y="feature"
    )
    plt.title("Top 15 features by absolute standardized coefficient")
    plt.xlabel("Absolute coefficient")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_coefficients.png", dpi=150)
    plt.close()
    return result
