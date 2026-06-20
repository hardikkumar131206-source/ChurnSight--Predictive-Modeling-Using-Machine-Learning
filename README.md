#  ChurnSight — Predictive Customer Churn Modeling

> An end-to-end supervised machine learning pipeline that predicts e-commerce customer churn using real-world data, three ML algorithms, and full evaluation dashboards.

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=flat&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C?style=flat)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

---

##  Overview

ChurnSight uses the **IBM Telco Customer Churn dataset** (7,043 real customer records) to build, compare, and evaluate three machine learning models for binary classification — predicting whether a customer will churn or not.

The project covers the full ML workflow: raw data ingestion → cleaning → feature engineering → model training → evaluation → visualization.

---

##  Dataset

| Property | Detail |
|---|---|
| **Source** | IBM Telco Customer Churn (public) |
| **Rows** | 7,043 customers |
| **Features** | 21 (tenure, contract type, monthly charges, internet services, etc.) |
| **Target** | `Churn` — Yes / No (binary classification) |
| **Class Split** | ~73% No Churn / ~27% Churn |

---

##  Models & Results

Three supervised learning algorithms were trained and evaluated on an 80/20 stratified split with 5-fold cross-validation:

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | CV Accuracy |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.804 | — | — | 0.609 | **0.836** | 0.803 |
| Decision Tree | 0.780 | — | — | 0.543 | 0.815 | 0.780 |
| **Random Forest** | 0.796 | — | — | 0.568 | 0.835 | **0.806** |

> **Best overall:** Logistic Regression — highest AUC (0.836) with strong interpretability.
> **Most stable:** Random Forest — best cross-validation score (0.806).

---

##  Dashboard Preview

The project generates a full multi-panel visualization dashboard including:

- Target class distribution & EDA charts (tenure, monthly charges by churn)
- Confusion matrices with raw counts and percentages for all 3 models
- ROC curves plotted together for direct comparison
- Side-by-side metrics bar chart (Accuracy, Precision, Recall, F1)
- Top 15 Feature Importances from Random Forest
- 5-Fold Cross-Validation comparison
- Summary performance scorecard

![ChurnSight Dashboard](churn_ml_dashboard.png)

---

##  Project Structure

```
churnsight/
├── churn_ml_project.py      # Main pipeline script
├── churn_ml_dashboard.png   # Generated visualization dashboard
├── README.md
└── requirements.txt
```

---

##  Installation & Usage

**1. Clone the repo**
```bash
git clone https://github.com/yourusername/churnsight.git
cd churnsight
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the pipeline**
```bash
python churn_ml_project.py
```

The script will automatically download the dataset, train all models, print metrics to the terminal, and save `churn_ml_dashboard.png`.

---

##  Requirements

```
pandas>=2.0
scikit-learn>=1.3
matplotlib>=3.7
seaborn>=0.12
numpy>=1.24
```

Or install directly:
```bash
pip install pandas scikit-learn matplotlib seaborn numpy
```

---

##  ML Pipeline Steps

1. **Data Ingestion** — Download real dataset from public GitHub source
2. **EDA** — Inspect class balance, distributions, feature types
3. **Preprocessing** — Fix mixed types, label-encode binary columns, one-hot encode categoricals, apply `StandardScaler`
4. **Train/Test Split** — 80/20 stratified split (preserves class ratio)
5. **Model Training** — Logistic Regression, Decision Tree (max_depth=6), Random Forest (200 estimators)
6. **Evaluation** — Accuracy, Precision, Recall, F1, ROC-AUC, 5-fold CV
7. **Visualization** — Full dashboard with confusion matrices, ROC curves, feature importances

---

##  Key Findings

- **Tenure** and **MonthlyCharges** are the strongest predictors of churn
- Customers on **month-to-month contracts** churn significantly more than annual/two-year customers
- **Logistic Regression** performs competitively with ensemble methods on this dataset, making it a strong baseline for interpretability
- All three models achieve **AUC > 0.81**, confirming the features are highly predictive

---

##  Concepts Demonstrated

- Supervised learning (binary classification)
- Feature engineering and preprocessing pipelines
- Model evaluation with multiple metrics
- Cross-validation for generalization assessment
- Confusion matrix analysis and ROC curve interpretation
- Feature importance from ensemble models

---

##  License

This project is licensed under the MIT License. The dataset is publicly available via [IBM on GitHub](https://github.com/IBM/telco-customer-churn-on-icp4d).

---

##  Author

**Hardik Kumar**
📧 hardikumar131206@gmail.com
🔗 [linkedin.com/in](https://www.linkedin.com/in/hardik-kumar-7631a832b)
🐙 [github.com](https://github.com/hardikkumar131206-source)

---
