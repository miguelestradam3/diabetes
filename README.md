# Diabetes Analysis

A machine learning project that explores the **Pima Indians Diabetes dataset** and evaluates Logistic Regression models for binary diabetes outcome classification. The notebook uses Python, pandas, visualization libraries, and scikit-learn to prepare the data, investigate feature relationships, train models, and interpret predictive feature importance.

> **Disclaimer:** This is an educational data analysis project, not a medical diagnostic tool. Model predictions should not be used to make healthcare decisions.

## Project Overview

The notebook investigates whether the dataset's clinical measurements can help predict the `Outcome` variable:

- `0` — No diabetes
- `1` — Diabetes

It compares two models using the same stratified train/test split:

1. **All Features:** Logistic Regression trained with all eight available predictors.
2. **Glucose Only:** Logistic Regression trained using only the `Glucose` feature.

## Dataset

The notebook expects a CSV file named `diabetes.csv` in the same directory as the Jupyter notebook.

The dataset contains the following predictor columns:

| Feature | Description |
|---|---|
| `Pregnancies` | Number of pregnancies |
| `Glucose` | Plasma glucose concentration |
| `BloodPressure` | Diastolic blood pressure |
| `SkinThickness` | Triceps skin fold thickness |
| `Insulin` | 2-hour serum insulin |
| `BMI` | Body mass index |
| `DiabetesPedigreeFunction` | Diabetes pedigree function |
| `Age` | Age in years |
| `Outcome` | Target class (0 or 1) |

The notebook identifies zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` as invalid/missing measurements. These values are replaced with `NaN`. Zero remains valid for `Pregnancies` and `Outcome`.

## Technologies and Libraries

- **Python**
- **Jupyter Notebook**
- **Pandas** — data loading, cleaning, and analysis
- **NumPy** — numerical operations
- **Matplotlib** and **Seaborn** — data visualization
- **Scikit-learn** — preprocessing, Logistic Regression, cross-validation, and model evaluation

## Workflow

### 1. Data loading and inspection
Loads `diabetes.csv`, checks the dataset dimensions, previews records, and audits missing and zero values.

### 2. Data cleaning and exploratory data analysis
- Replaces biologically impossible zero measurements with missing values.
- Reviews descriptive statistics and target class distribution.
- Visualizes glucose distributions by outcome.
- Compares age distributions between outcome classes.
- Uses a Pearson correlation heatmap to inspect relationships among variables.

### 3. Model preparation
Separates the predictors (`X`) from the target (`y`) and creates a **75% training / 25% test split** using `random_state=42` and stratification.

### 4. Preprocessing and Logistic Regression
The notebook uses a scikit-learn Pipeline containing:

1. `SimpleImputer(strategy="median")` to fill missing values.
2. `StandardScaler()` to standardize predictor values.
3. `LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)` to train the classifier.

Keeping imputation and scaling inside the pipeline ensures that preprocessing parameters are learned from the training data rather than the held-out test set. The model also uses balanced class weights to account for the target class imbalance.

A 5-fold `StratifiedKFold` cross-validation evaluates ROC-AUC on the training split.

### 5. Model evaluation
The notebook evaluates both models with:

- Accuracy
- ROC-AUC
- Log Loss
- Confusion Matrix
- Precision
- Recall
- F1-score

### 6. Feature importance and model interpretation
For the all-features model, it uses two complementary approaches:

- **Permutation importance:** measures the decrease in test ROC-AUC when a feature is shuffled.
- **Standardized Logistic Regression coefficients:** show the direction and magnitude of each feature's relationship with the model's predicted log-odds, with predictors standardized by the pipeline.

These methods describe model behavior and predictive associations; they do not establish causation.

## Results

The following values are from the notebook's saved outputs, using the 25% held-out test set (192 observations).

### All Features vs. Glucose Only

| Metric | All Features (8) | Glucose Only (1) |
|---|---:|---:|
| Accuracy | **0.7500** | 0.6927 |
| ROC-AUC | **0.8233** | 0.7773 |
| Log Loss | **0.5256** | 0.5804 |
| Diabetes Recall | **0.7015** | 0.6567 |
| Diabetes F1-score | **0.6620** | 0.5986 |

The all-features model performs better than the glucose-only model across the metrics shown in this comparison.

### Cross-validation

The all-features model achieved a mean training 5-fold ROC-AUC of **0.8329** with a standard deviation of **0.0211**.

### Feature importance

The permutation-importance results rank the strongest predictors as follows:

1. `Glucose`
2. `BMI`
3. `Pregnancies`
4. `DiabetesPedigreeFunction`
5. `Age`
6. `BloodPressure`
7. `Insulin`
8. `SkinThickness`

`Glucose` has the largest mean decrease in ROC-AUC when shuffled. The coefficient analysis also gives `Glucose`, `BMI`, and `Pregnancies` the largest positive standardized coefficients.

Small or negative permutation-importance values can indicate that a feature adds little unique predictive value when the other features are already present, or that the measured difference is within sampling variation. Correlated predictors can share information, which can affect individual importance scores and coefficient estimates.

## How to Run

1. Clone or download this repository.
2. Make sure `diabetes.csv` is in the same folder as the notebook.
3. Install the required packages:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```

4. Start Jupyter:

   ```bash
   jupyter notebook
   ```

5. Open the notebook and run the cells in order.

## Project Structure

```text
diabetes-analysis/
├── main(20261129-194511).ipynb
├── diabetes.csv
└── README.md
```

The notebook filename in this structure is the uploaded notebook's current filename; rename it if you prefer a shorter project filename.

## Key Takeaways

- The notebook demonstrates a complete binary classification workflow, from data auditing to model comparison.
- Replacing invalid zero measurements and imputing within a Pipeline helps keep preprocessing consistent and avoids test-set leakage.
- The all-features model outperformed the glucose-only baseline on the reported test metrics.
- Glucose was the strongest predictor according to both permutation importance and standardized coefficient magnitude in this fitted model.
- Feature importance describes predictive contribution in this dataset; it should not be interpreted as evidence of medical causation.

## Author

**Miguel Estrada**
