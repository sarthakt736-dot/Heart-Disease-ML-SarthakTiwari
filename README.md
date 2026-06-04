# 🫀 Heart Disease Prediction — ML Classification Project

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white"/>
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white"/>
  <img src="https://img.shields.io/badge/Status-Complete-brightgreen?style=for-the-badge"/>
</p>

<p align="center">
  <b>Project 02 — AI & ML Internship Program</b><br/>
  <i>PlutoAcademy | Submitted by Sarthak Tiwari</i>
</p>

---

## 📌 Problem Statement

> Build, train, and evaluate multiple machine learning models that predict whether a patient has heart disease based on clinical parameters. Compare at least 3 algorithms using proper evaluation metrics and identify the best-performing model with clear justification.

---

## 📂 Dataset

| Property | Details |
|---|---|
| **Name** | Heart Disease Dataset |
| **Source** | [Kaggle — johnsmith88](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) |
| **Rows** | 1,025 patients |
| **Features** | 13 clinical features + 1 target |
| **Task** | Binary Classification (Disease: Yes / No) |
| **Class Balance** | 51.3% Disease / 48.7% No Disease |

### Feature Description

| Feature | Description |
|---|---|
| `age` | Age of the patient |
| `sex` | Sex (1 = male, 0 = female) |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl |
| `restecg` | Resting ECG results |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of peak exercise ST segment |
| `ca` | Number of major vessels (0–4) |
| `thal` | Thalassemia type |
| **`target`** | **1 = Heart Disease, 0 = No Disease** |

---

## 🛠️ Project Workflow

```
📥 Load Data → 🔍 EDA → ⚙️ Preprocess → 🧠 Train 3 Models → 📊 Evaluate → ✅ Conclude
```

### Step 1 — Load, Explore & Preprocess
- Loaded dataset: **1,025 rows × 14 columns**, zero missing values
- One-hot encoded multi-class categorical columns: `cp`, `restecg`, `slope`, `thal`
- Binary columns (`sex`, `fbs`, `exang`) kept as-is (already 0/1 encoded)
- Applied **StandardScaler** — fit on train set only (no data leakage)
- **80/20 stratified train-test split** → 820 train / 205 test

### Step 2 — Feature Engineering
- Correlation analysis revealed top predictors: `oldpeak`, `exang`, `cp`, `thalach`, `ca`
- `fbs` had near-zero correlation (0.041) but retained — tree models can still extract signal
- No features dropped due to small dataset size (1,025 rows)

### Step 3 — Models Trained

| # | Model | Key Hyperparameters |
|---|---|---|
| 1 | **Logistic Regression** | `max_iter=1000` |
| 2 | **Random Forest** | `n_estimators=150`, `max_depth=8` |
| 3 | **KNN** | `k=7` |

---

## 📊 Results & Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| 🥇 **Random Forest** | **99.02%** | **98.13%** | **100%** | **0.9906** | **0.9996** |
| 🥈 Logistic Regression | 85.85% | 82.20% | 92.38% | 0.8700 | 0.9253 |
| 🥉 KNN (k=7) | 82.93% | 83.02% | 83.81% | 0.8341 | 0.9420 |

### Confusion Matrix — Best Model (Random Forest)

```
                 Predicted
                 No Disease   Disease
Actual No Disease    97           2
       Disease        0         106
```
> **Zero false negatives** — the model caught every single heart disease case in the test set.

---

## 🏆 Conclusion

1. **Random Forest** was the clear winner with **F1=0.991** and **ROC-AUC=0.9996**, outperforming both other models significantly.
2. Its ensemble approach (150 trees) captures **non-linear feature interactions** that Logistic Regression misses.
3. **Logistic Regression** was a strong baseline (F1=0.870), confirming meaningful linear signal in the feature space.
4. **KNN (k=7)** underperformed due to the mixed numerical/binary feature space where Euclidean distance is less meaningful.
5. Most important features: `cp` (chest pain type), `thalach` (max heart rate), `oldpeak` (ST depression), `thal` — all clinically consistent with cardiology literature.

---

## 📁 Repository Structure

```
📦 Heart-Disease-ML-SarthakTiwari
 ┣ 📓 Heart_Disease_ML_SarthakTiwari.ipynb   ← Main notebook (Google Colab)
 ┣ 📊 heart.csv                               ← Dataset
 ┣ 🖼️ fig1_correlation_heatmap.png            ← EDA heatmap
 ┣ 🖼️ fig2_model_comparison.png               ← Metrics bar chart
 ┣ 🖼️ fig3_confusion_matrices.png             ← All 3 confusion matrices
 ┣ 🖼️ fig4_feature_importance.png             ← Random Forest feature importances
 ┗ 📄 README.md                               ← You are here
```

---

## 🚀 How to Run

### Option 1 — Google Colab (Recommended)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](PASTE_YOUR_COLAB_LINK_HERE)

1. Click the badge above
2. Upload `heart.csv` via the Colab file sidebar
3. Click **Runtime → Run All**

### Option 2 — Local Setup
```bash
git clone https://github.com/sarthakt736-dot/Heart-Disease-ML-SarthakTiwari.git
cd Heart-Disease-ML-SarthakTiwari
pip install pandas numpy scikit-learn matplotlib seaborn
jupyter notebook Heart_Disease_ML_SarthakTiwari.ipynb
```

---

## 🧰 Tech Stack

- **Language:** Python 3.10
- **ML Library:** Scikit-learn
- **Data:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Environment:** Google Colab / Jupyter Notebook

---

## 👤 Author

**Sarthak Tiwari**
- 🎓 AI & ML Intern — PlutoAcademy
- 🐙 GitHub: [@sarthakt736-dot](https://github.com/sarthakt736-dot)

---

<p align="center">
  <i>Made with ❤️ as part of the PlutoAcademy AI & ML Internship Program</i>
</p>
