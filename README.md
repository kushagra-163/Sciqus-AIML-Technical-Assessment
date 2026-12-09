# Sciqus Technical Assessment — AI/ML Track

## Task 1: Industrial Machine Failure Prediction
An end-to-end, leak-free machine learning pipeline built to predict industrial machine failures (`Target`: `0` = No Failure, `1` = Failure) from operational sensor readings.

### 1. Understanding of the Data
* **Size & Integrity:** 10,000 rows and 10 columns with zero missing values.
* **Features:** Product variant (`Type`: L, M, H) and 5 physical sensor measurements (`Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, and `Tool wear [min]`).
* **Class Imbalance:** Only **3.39% (339/10,000)** of operations represent machine failures, requiring imbalance-aware training and evaluation metrics beyond raw accuracy.

### 2. Preprocessing & Feature Handling
* **Identifier Removal:** Dropped `UDI` and `Product ID` to prevent row-level memorization.
* **Target Leakage Prevention:** Removed `Failure Type` because it records the post-failure diagnosis and would artificially leak the target label.
* **Leak-Free Pipeline:** Applied `StandardScaler` on numerical features and `OneHotEncoder(drop='first')` on `Type` inside a `ColumnTransformer` + `Pipeline` fit exclusively on the stratified training split (`80/20`).

### 3. Model Selection
* **Logistic Regression (`class_weight='balanced'`):** Used as a simple, interpretable linear baseline.
* **Random Forest Classifier (`class_weight='balanced'`):** Chosen as the primary model because mechanical failures arise from non-linear interactions across torque, rotational speed, temperature, and tool wear without violating the no-deep-learning / no-AutoML constraints.

### 4. Evaluation Results (Test Set: 2,000 Samples)
| Model | ROC-AUC | Precision (Failure) | Recall (Failure) | F1-Score (Failure) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | `0.9069` | `0.14` | `0.82` | `0.24` |
| **Random Forest Classifier** | **`0.9632`** | **`0.94`** | `0.47` | **`0.63`** |

### 5. Future Improvements (Given More Time)
1. **Domain Feature Engineering:** Derive `Temp_Diff` (`Process temperature - Air temperature`) and `Mechanical_Power` (`Torque * Rotational speed`) to directly capture heat dissipation and overstrain failure modes.
2. **Threshold Optimization:** Tune the classification probability threshold using the Precision-Recall curve to increase failure recall in safety-critical production environments.
3. **Cross-Validation:** Run `StratifiedKFold` with `GridSearchCV` to tune tree depth and leaf constraints for better generalization.
