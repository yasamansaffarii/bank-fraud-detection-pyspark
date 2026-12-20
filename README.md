# Credit Card Fraud Detection with PySpark

An end-to-end, modular machine learning project for detecting potentially fraudulent credit-card transactions using **Apache Spark (PySpark)**.

The project demonstrates a practical data-science workflow: downloading a real research dataset, processing it with Spark DataFrames, preparing features, training a class-weighted model, selecting a decision threshold on validation data, evaluating on an independent test set, and saving the trained pipeline and reports.

> **Important:** The dataset is anonymized and intended for research and education. It is not a live banking dataset and this repository is not a production fraud-detection system.

---

## Project Highlights

- Download data directly from **OpenML** — no Kaggle API key required.
- Use **PySpark DataFrames** for data processing.
- Build a reusable **Spark ML Pipeline**.
- Handle class imbalance using weights calculated from the training set.
- Train a Logistic Regression classifier with PySpark MLlib.
- Select the classification threshold using validation data.
- Evaluate the final model on a held-out test set.
- Export evaluation metrics, plots, predictions, feature coefficients, and the fitted Spark pipeline.

## Dataset

This project uses **OpenML dataset 1597**, based on the European credit-card fraud dataset released for research by Worldline and the Université Libre de Bruxelles (ULB).

- [OpenML dataset 1597](https://www.openml.org/d/1597)
- [Original dataset page on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The dataset contains anonymized transaction features and a binary target:

| Target | Meaning |
|---|---|
| `0` | Legitimate transaction |
| `1` | Fraudulent transaction |

The target classes are highly imbalanced, which makes metrics such as **Precision, Recall, F1-score, ROC-AUC, and Average Precision** more informative than accuracy alone.

## Tech Stack

- **Language:** Python
- **Big Data Processing:** Apache Spark, PySpark
- **Machine Learning:** Spark MLlib, Logistic Regression
- **Data Handling:** Pandas, NumPy
- **Evaluation:** Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Environment:** Google Colab or local Python environment

## Repository Structure

```text
bank-fraud-pyspark-project/
├── README.md
├── requirements.txt
├── config.py
├── run_project.py
├── src/
│   ├── __init__.py
│   ├── spark_session.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── modeling.py
│   ├── evaluation.py
│   └── explainability.py
└── outputs/
    └── .gitkeep
```

### Main modules

| File | Responsibility |
|---|---|
| `run_project.py` | Runs the complete workflow |
| `config.py` | Stores project configuration |
| `src/data_loader.py` | Downloads and validates the dataset |
| `src/spark_session.py` | Creates the Spark session |
| `src/preprocessing.py` | Converts data, splits datasets, and defines feature preprocessing |
| `src/modeling.py` | Calculates class weights and trains the Spark ML pipeline |
| `src/evaluation.py` | Selects the threshold and evaluates model performance |
| `src/explainability.py` | Exports Logistic Regression coefficients |

---

## Run on Google Colab

The project can run on the **free CPU runtime** in Google Colab. A GPU is not required.

1. Download this repository as a ZIP file and extract it.
2. Upload the extracted project folder to your Google Drive.
3. Open a new notebook in [Google Colab](https://colab.research.google.com/).
4. Mount Google Drive:

```python
from google.colab import drive
drive.mount("/content/drive")
```

5. Change to the project directory (update the path if your folder is elsewhere):

```python
%cd /content/drive/MyDrive/bank-fraud-pyspark-project
```

6. Install dependencies:

```python
!pip install -r requirements.txt
```

7. Run the complete pipeline:

```python
!python run_project.py
```

The dataset is downloaded automatically from OpenML when the script runs. Make sure internet access is enabled in the Colab runtime.

## Run Locally

Requirements:

- Python 3.9–3.11
- Java runtime compatible with PySpark 3.5.1 (Java 8, 11, or 17)
- Internet access for the initial dataset download

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Install dependencies and run:

```bash
pip install -r requirements.txt
python run_project.py
```

## Workflow

```text
OpenML Dataset
      |
      v
Data Download and Validation
      |
      v
Spark DataFrame
      |
      v
Train / Validation / Test Split
      |
      v
Feature Assembly and Scaling
      |
      v
Class-Weighted Logistic Regression
      |
      v
Threshold Selection on Validation Data
      |
      v
Final Evaluation on Test Data
      |
      v
Saved Model, Metrics, Predictions and Plots
```

## Generated Outputs

After a successful run, the `outputs/` directory contains:

| Artifact | Description |
|---|---|
| `metrics.json` | Final test metrics and selected threshold |
| `classification_report.txt` | Precision, recall, F1-score, and support |
| `confusion_matrix.png` | Confusion matrix on the test set |
| `precision_recall_curve.png` | Precision–Recall curve |
| `threshold_analysis.png` | Validation metrics across decision thresholds |
| `validation_thresholds.csv` | Validation precision, recall, and F1 by threshold |
| `feature_coefficients.csv` | Logistic Regression coefficients |
| `feature_coefficients.png` | Coefficient visualization |
| `test_predictions.csv` | Test labels, predicted fraud probabilities, and predicted classes |
| `spark_pipeline_model/` | Saved Spark ML pipeline |

## Evaluation

The workflow reports:

- **Precision:** How many transactions flagged as fraud were actually fraudulent.
- **Recall:** How many fraudulent transactions were detected.
- **F1-score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Ranking performance across classification thresholds.
- **Average Precision:** A useful summary of the Precision–Recall curve, especially for imbalanced data.

The decision threshold is selected on the validation set by maximizing F1-score. The test set is reserved for final evaluation and is not used for threshold selection.

## Methodological Notes and Limitations

- Class weights are calculated from the training split only.
- Feature scaling is fitted within the Spark ML pipeline on training data.
- The data split is random, not chronological. A time-based split would be more suitable for testing future-in-time performance when timestamp information is available.
- Spark runs in local mode on one machine in this project. This demonstrates PySpark APIs and Spark ML workflows, but it does not demonstrate deployment on a multi-node cluster.
- Logistic Regression is used as an interpretable baseline. Further experiments could compare Random Forest, Gradient-Boosted Trees, and other classifiers.
- In real banking operations, threshold selection should account for fraud losses, false-positive costs, customer impact, and the capacity of investigation teams.
- Coefficient magnitude is a baseline model interpretation method; it should not be treated as causal evidence or definitive feature importance.

## Future Improvements

- Compare Logistic Regression with Spark Random Forest and Gradient-Boosted Trees.
- Add time-based validation and testing.
- Tune hyperparameters with cross-validation or a validation strategy.
- Add SHAP-based explanations for individual predictions.
- Compare processing time and memory use between Pandas and PySpark.
- Add experiment tracking and model versioning.

## Author

**Yasaman Saffari**

Research interests: Artificial Intelligence, Machine Learning, Deep Learning, Natural Language Processing, and Data Science.

---

If you find this project useful, feel free to ⭐ the repository or open an issue with suggestions.
