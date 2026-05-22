# Waiter Tip Prediction 🍽️

A machine learning project that predicts restaurant tip amounts based on customer and meal features. Built as part of my ML portfolio to demonstrate end-to-end data science skills including EDA, feature engineering, model comparison, and statistical feature selection.

---

## Problem Statement

Tipping behaviour is inconsistent and difficult to predict. Given observable information about a restaurant table — bill amount, party size, day, time, and demographics — can we build a model that predicts how much a customer will tip?

This is a regression problem. The target variable is the tip amount in dollars.

---

## Dataset

- **Source:** Seaborn built-in tips dataset
- **Rows:** 243 (after removing 1 duplicate)
- **Features:** 6 input features, 1 target variable

| Feature    | Type        | Description                        |
| ---------- | ----------- | ---------------------------------- |
| total_bill | Numerical   | Total bill amount in dollars       |
| sex        | Categorical | Gender of the bill payer           |
| smoker     | Categorical | Whether the party included smokers |
| day        | Categorical | Day of the week                    |
| time       | Categorical | Lunch or dinner                    |
| size       | Numerical   | Number of people in the party      |
| tip        | Numerical   | Tip amount in dollars (target)     |

---

## Project Structure

waiter-tip-prediction/
├── notebooks/
│ └── tip_prediction.ipynb ← full ML pipeline
├── data/
│ └── tips.csv
├── requirements.txt
└── README.md

---

## Methodology

### 1. Data Cleaning

- Identified and removed 1 duplicate row
- Confirmed zero missing values across all columns

### 2. Exploratory Data Analysis

- Distribution plots for bill amount, tip amount, and party size
- Scatter plots to visualise bill vs tip relationship
- Box plots to compare tips across days and gender
- Correlation heatmap — identified total_bill (~0.68) and size (~0.49) as strongest predictors

### 3. Feature Engineering

- Created new feature: tip percentage (tip / total_bill × 100)
- Label encoded all categorical columns:
  - sex → Male: 0, Female: 1
  - smoker → No: 0, Yes: 1
  - time → Lunch: 0, Dinner: 1
  - day → Thur: 4, Fri: 5, Sat: 6, Sun: 7

### 4. Backward Elimination

- Used statsmodels OLS to identify statistically significant features
- Removed features with p-value > 0.05 iteratively
- Result: only total_bill and size passed the significance threshold
- sex, smoker, day, and time were eliminated as statistically insignificant

### 5. Model Training & Comparison

Trained 5 models on both 2 features (backward elimination) and 6 features (all) to compare performance:

- Linear Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- SVR

### 6. Cross Validation

- 5-fold cross validation on all 5 models using 6 features
- Used to detect overfitting and confirm true generalisation performance

### 7. LASSO Feature Selection

- Applied LASSO regression to confirm feature importance
- Coefficients confirmed total_bill and size as dominant predictors
- Results consistent with backward elimination findings

---

## Results

### 2 Features vs 6 Features (Single Split)

| Model             | R2 (2 features) | R2 (6 features) |
| ----------------- | --------------- | --------------- |
| Linear Regression | 0.5218          | 0.5201          |
| Gradient Boosting | 0.4101          | 0.5445          |
| Random Forest     | 0.3715          | 0.5076          |
| SVR               | 0.3358          | 0.3590          |
| Decision Tree     | 0.0623          | 0.1990          |

### Cross Validation R2 Scores (5 Fold)

| Model             | Mean R2 | Std    |
| ----------------- | ------- | ------ |
| Linear Regression | 0.3368  | 0.1844 |
| SVR               | 0.3016  | 0.1244 |
| Random Forest     | 0.2414  | 0.2348 |
| Gradient Boosting | 0.1881  | 0.2315 |
| Decision Tree     | -0.3941 | 0.4262 |

### Final Model — Linear Regression

| Metric            | Score |
| ----------------- | ----- |
| MAE               | $0.77 |
| RMSE              | $1.08 |
| R2 (single split) | 0.52  |
| R2 (CV mean)      | 0.34  |

---

## Key Findings

- **Linear Regression outperformed all ensemble models** on this dataset. This is because backward elimination reduced the significant features to just total_bill and size — both of which have a near-linear relationship with tip amount.

- **Tree based models showed significant overfitting.** Gradient Boosting scored R2 of 0.54 on a single split but dropped to 0.19 under cross validation — revealing it was memorising the training data rather than learning generalisable patterns.

- **SVR was the most consistent model** with the lowest standard deviation (0.12) across all CV folds, indicating stable performance even if not the highest accuracy.

- **The moderate R2 scores reflect irreducible noise** — tipping is heavily influenced by factors not present in this dataset such as service quality, wait time, and individual customer habits. No model can predict what was never measured.

- **Both backward elimination and LASSO agreed** — total_bill and size are the only features that meaningfully predict tip amount. The remaining 4 features added noise rather than signal.

---

## Technologies Used

- Python 3
- Pandas
- NumPy
- Seaborn
- Matplotlib
- Scikit-learn
- Statsmodels

---

## How to Run

```bash
# clone the repo
git clone https://github.com/Sj011106/waiter-tip-prediction.git
cd waiter-tip-prediction

# install dependencies
pip install -r requirements.txt

# open the notebook
jupyter notebook notebooks/tip_prediction.ipynb
```

---

## Requirements
