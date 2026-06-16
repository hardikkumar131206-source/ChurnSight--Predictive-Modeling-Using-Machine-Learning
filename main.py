"""
============================================================
 E-Commerce Customer Churn — Predictive ML Pipeline
============================================================
 Dataset  : IBM Telco Customer Churn (7,043 customers, 21 features)
 Models   : Logistic Regression | Decision Tree | Random Forest
 Tasks    : EDA → Preprocessing → Training → Evaluation → Visualization
============================================================
"""

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    accuracy_score, precision_score, recall_score, f1_score
)


# 1. LOAD DATASET (from GitHub – real public data)

URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d"
       "/master/data/Telco-Customer-Churn.csv")

print("Downloading dataset …")
df = pd.read_csv(URL)
print(f"Loaded {df.shape[0]:,} rows × {df.shape[1]} columns\n")
print(df['Churn'].value_counts().rename("Count").to_frame())


# 2. CLEAN & PREPROCESS

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)
df.drop('customerID', axis=1, inplace=True)

le = LabelEncoder()
binary_cols = [
    'gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling',
    'Churn', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'
]
for col in binary_cols:
    df[col] = le.fit_transform(df[col].astype(str))

df = pd.get_dummies(df,
                    columns=['InternetService', 'Contract', 'PaymentMethod'],
                    drop_first=True)

X = df.drop('Churn', axis=1)
y = df['Churn']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain samples : {X_train.shape[0]:,}")
print(f"Test  samples : {X_test.shape[0]:,}")
print(f"Features      : {X_train.shape[1]}")


# 3. TRAIN MODELS

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree':       DecisionTreeClassifier(max_depth=6, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=200, max_depth=10,
                                                   random_state=42, n_jobs=-1),
}

results = {}
print("\n" + "="*55)
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_prob  = model.predict_proba(X_test)[:, 1]
    cv      = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy').mean()
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    results[name] = dict(
        model=model, y_pred=y_pred, y_prob=y_prob,
        acc=accuracy_score(y_test, y_pred),
        prec=precision_score(y_test, y_pred),
        rec=recall_score(y_test, y_pred),
        f1=f1_score(y_test, y_pred),
        cv=cv, fpr=fpr, tpr=tpr, auc=roc_auc,
        cm=confusion_matrix(y_test, y_pred),
    )
    print(f"  {name:<22}  Acc={results[name]['acc']:.3f}  "
          f"F1={results[name]['f1']:.3f}  AUC={roc_auc:.3f}  CV={cv:.3f}")

print("="*55)


# 4. VISUALISE — DASHBOARD

COLORS = {
    'Logistic Regression': '#4C72B0',
    'Decision Tree':       '#DD8452',
    'Random Forest':       '#55A868',
}
BG, CARD, TEXT, ACCENT = '#0F1117', '#1A1D27', '#E8EAF0', '#7C83FD'
matplotlib.use('Agg')   

fig = plt.figure(figsize=(22, 26), facecolor=BG)
fig.suptitle('E-Commerce Customer Churn — Predictive ML Dashboard',
             fontsize=22, color=TEXT, fontweight='bold', y=0.99)

gs = gridspec.GridSpec(5, 3, figure=fig, hspace=0.55, wspace=0.38,
                       top=0.96, bottom=0.03, left=0.06, right=0.97)


for ax_idx, (col_name, title, xlabel) in enumerate([
    ('Churn',          'Target Distribution',        None),
    ('tenure',         'Tenure by Churn',            'Months'),
    ('MonthlyCharges', 'Monthly Charges by Churn',   '$ / Month'),
]):
    ax = fig.add_subplot(gs[0, ax_idx])
    ax.set_facecolor(CARD)
    if col_name == 'Churn':
        vals = df['Churn'].value_counts().values
        ax.bar(['No Churn', 'Churn'], vals,
               color=['#55A868', '#C44E52'], width=0.5, edgecolor='none')
        for i, v in enumerate(vals):
            ax.text(i, v + 30, f'{v:,}', ha='center', color=TEXT,
                    fontsize=11, fontweight='bold')
    else:
        for churn_val, label, color in [(0, 'No Churn', '#55A868'),
                                        (1, 'Churn',    '#C44E52')]:
            ax.hist(df[df['Churn'] == churn_val][col_name],
                    bins=25, alpha=0.7, color=color, label=label, edgecolor='none')
        ax.legend(facecolor=CARD, labelcolor=TEXT, fontsize=9)
    ax.set_title(title, color=TEXT, fontsize=12, pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT)
    ax.tick_params(colors=TEXT)
    for spine in ax.spines.values():
        spine.set_color('#333')

# Row 1 – Confusion matrices
for col_idx, (name, res) in enumerate(results.items()):
    ax = fig.add_subplot(gs[1, col_idx])
    ax.set_facecolor(CARD)
    cm_norm = res['cm'].astype('float') / res['cm'].sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=True, fmt='.1%', cmap='Blues', ax=ax,
                xticklabels=['No Churn', 'Churn'],
                yticklabels=['No Churn', 'Churn'],
                linewidths=0.5, linecolor='#333', cbar=False,
                annot_kws={'size': 13, 'weight': 'bold', 'color': TEXT})
    for i in range(2):
        for j in range(2):
            ax.text(j + 0.5, i + 0.72, f'n={res["cm"][i,j]}',
                    ha='center', va='center', fontsize=8, color='#AAA')
    ax.set_title(f'Confusion Matrix\n{name}', color=TEXT, fontsize=11, pad=6)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.set_xlabel('Predicted', color=TEXT)
    ax.set_ylabel('Actual', color=TEXT)
    for spine in ax.spines.values():
        spine.set_color('#333')

# Row 2 – ROC + Metrics bar
ax_roc = fig.add_subplot(gs[2, :2])
ax_roc.set_facecolor(CARD)
ax_roc.plot([0, 1], [0, 1], '--', color='#555', lw=1.5, label='Baseline')
for name, res in results.items():
    ax_roc.plot(res['fpr'], res['tpr'], lw=2.5, color=COLORS[name],
                label=f"{name}  (AUC={res['auc']:.3f})")
ax_roc.set_xlim([0, 1]); ax_roc.set_ylim([0, 1.02])
ax_roc.set_xlabel('False Positive Rate', color=TEXT)
ax_roc.set_ylabel('True Positive Rate', color=TEXT)
ax_roc.set_title('ROC Curves', color=TEXT, fontsize=13, pad=8)
ax_roc.legend(facecolor=CARD, labelcolor=TEXT, fontsize=10, loc='lower right')
ax_roc.tick_params(colors=TEXT)
for spine in ax_roc.spines.values():
    spine.set_color('#444')

ax_bar = fig.add_subplot(gs[2, 2])
ax_bar.set_facecolor(CARD)
metric_keys, metric_labels = ['acc', 'prec', 'rec', 'f1'], \
                             ['Accuracy', 'Precision', 'Recall', 'F1']
x, w = np.arange(len(metric_keys)), 0.26
for i, (name, res) in enumerate(results.items()):
    ax_bar.bar(x + (i - 1) * w, [res[m] for m in metric_keys],
               w, label=name, color=COLORS[name], edgecolor='none', alpha=0.9)
ax_bar.set_ylim(0, 1.05)
ax_bar.set_xticks(x)
ax_bar.set_xticklabels(metric_labels, color=TEXT, fontsize=8)
ax_bar.set_ylabel('Score', color=TEXT)
ax_bar.tick_params(colors=TEXT)
ax_bar.set_title('Metrics Comparison', color=TEXT, fontsize=12, pad=8)
ax_bar.legend(facecolor=CARD, labelcolor=TEXT, fontsize=7, loc='lower right')
ax_bar.axhline(0.8, color='#FFD700', lw=0.8, linestyle='--', alpha=0.6)
for spine in ax_bar.spines.values():
    spine.set_color('#444')

# Row 3 – Feature importance + CV
ax_fi = fig.add_subplot(gs[3, :2])
ax_fi.set_facecolor(CARD)
fi = (pd.Series(results['Random Forest']['model'].feature_importances_,
                index=X.columns)
        .sort_values(ascending=True).tail(15))
fi_colors = [ACCENT if v > fi.mean() else '#666' for v in fi.values]
ax_fi.barh(fi.index, fi.values, color=fi_colors, edgecolor='none')
ax_fi.axvline(fi.mean(), color='#FFD700', lw=1.2, linestyle='--',
              alpha=0.7, label='Mean importance')
ax_fi.set_title('Top 15 Feature Importances (Random Forest)',
                color=TEXT, fontsize=12, pad=8)
ax_fi.set_xlabel('Importance Score', color=TEXT)
ax_fi.tick_params(colors=TEXT, labelsize=8)
ax_fi.legend(facecolor=CARD, labelcolor=TEXT, fontsize=9)
for spine in ax_fi.spines.values():
    spine.set_color('#444')

ax_cv = fig.add_subplot(gs[3, 2])
ax_cv.set_facecolor(CARD)
names_cv = list(results.keys())
cv_vals  = [results[n]['cv'] for n in names_cv]
b = ax_cv.bar(names_cv, cv_vals,
              color=[COLORS[n] for n in names_cv], edgecolor='none', width=0.5)
for bar, val in zip(b, cv_vals):
    ax_cv.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
               f'{val:.3f}', ha='center', color=TEXT, fontsize=11, fontweight='bold')
ax_cv.set_ylim(0.75, 0.85)
ax_cv.set_ylabel('5-Fold CV Accuracy', color=TEXT)
ax_cv.set_title('Cross-Validation Scores', color=TEXT, fontsize=12, pad=8)
ax_cv.tick_params(colors=TEXT, labelsize=8)
for spine in ax_cv.spines.values():
    spine.set_color('#444')

# Row 4 – Scorecard table
ax_sc = fig.add_subplot(gs[4, :])
ax_sc.set_facecolor(CARD)
ax_sc.axis('off')
table_data = [
    [name, f"{res['acc']:.3f}", f"{res['prec']:.3f}",
     f"{res['rec']:.3f}", f"{res['f1']:.3f}",
     f"{res['auc']:.3f}", f"{res['cv']:.3f}"]
    for name, res in results.items()
]
headers = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC', 'CV Acc']
tbl = ax_sc.table(cellText=table_data, colLabels=headers,
                  loc='center', cellLoc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(11)
tbl.scale(1, 2.2)
for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor('#444')
    if r == 0:
        cell.set_facecolor(ACCENT)
        cell.set_text_props(color='white', fontweight='bold')
    elif r % 2 == 0:
        cell.set_facecolor('#1E2130')
        cell.set_text_props(color=TEXT)
    else:
        cell.set_facecolor('#252836')
        cell.set_text_props(color=TEXT)
ax_sc.set_title('Performance Scorecard', color=TEXT, fontsize=13,
                pad=12, loc='left', fontweight='bold')

plt.savefig('churn_ml_dashboard.png', dpi=150, bbox_inches='tight',
            facecolor=BG, edgecolor='none')
print("\nDashboard saved → churn_ml_dashboard.png")