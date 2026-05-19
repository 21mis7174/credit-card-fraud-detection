# 🔐 Credit Card Fraud Detection — Notebook Guide

> **Industry-standard reference for the complete 12-notebook ML pipeline.**  
> Dataset: Kaggle Credit Card Fraud Detection · 284,807 transactions · 30 features · Binary target (fraud / legitimate)  
> Core challenge: **99.8% / 0.2% class imbalance**

---

## 📑 Table of Contents

| # | Notebook | Phase | Key Goal |
|---|----------|-------|----------|
| [00](#notebook-00--environment-setup--dependencies) | Environment Setup & Dependencies | Setup | Validate runtime |
| [01](#notebook-01--data-acquisition--initial-exploration) | Data Acquisition & Initial Exploration | Phase 1 | Load & validate data |
| [02](#notebook-02--exploratory-data-analysis-eda) | Exploratory Data Analysis (EDA) | Phase 1 | Statistical deep-dive |
| [03](#notebook-03--feature-analysis--engineering) | Feature Analysis & Engineering | Phase 1 | Create model-ready features |
| [04](#notebook-04--handling-class-imbalance) | Handling Class Imbalance | Phase 1 | Compare resampling strategies |
| [05](#notebook-05--data-preprocessing--normalization) | Data Preprocessing & Normalization | Phase 2 | Clean splits + scaling |
| [06](#notebook-06--baseline-models) | Baseline Models | Phase 2 | Establish performance floors |
| [07](#notebook-07--advanced-ensemble-methods) | Advanced Ensemble Methods | Phase 3 | Combine models |
| [08](#notebook-08--deep-learning-models) | Deep Learning Models | Phase 3 | Neural network approach |
| [09](#notebook-09--anomaly-detection--hybrid-approaches) | Anomaly Detection & Hybrid Approaches | Phase 3 | Unsupervised methods |
| [10](#notebook-10--hyperparameter-tuning--optimisation) | Hyperparameter Tuning & Optimisation | Phase 3 | Maximise recall |
| [11](#notebook-11--final-model-evaluation--explainability) | Final Model Evaluation & Explainability | Phase 3 | Test-set verdict + SHAP |

---

## 🏗️ Pipeline Phases

```
Phase 1 — Data Understanding & Preparation  (Notebooks 00 → 04)
Phase 2 — Preprocessing & Baseline          (Notebooks 05 → 06)
Phase 3 — Advanced Modelling & Evaluation   (Notebooks 07 → 11)
```

---

## Notebook 00 — Environment Setup & Dependencies

**Phase:** Pre-pipeline Setup  
**Purpose:** Validate the Python 3.11.2 environment, confirm all ML/DL library versions are correct, probe hardware (CPU/GPU), and produce a reproducibility report so every team member starts from an identical baseline.

### Key Steps

1. Print Python version and platform info (`sys`, `platform`)
2. Import-test every required library and record installed version
3. Check GPU availability via TensorFlow / PyTorch device listing
4. Compute available RAM and disk space
5. Write results to `environment_report.csv`
6. Generate a visual capability summary (`environment_capabilities.png`)

### Techniques & Libraries

| Library | Role |
|---------|------|
| `sys`, `platform` | Python & OS metadata |
| `importlib.metadata` | Programmatic version lookup |
| `subprocess` | GPU probe (`nvidia-smi`) |
| `psutil` | RAM / CPU info |
| `matplotlib` | Capability summary plot |

### Inputs

- None (standalone notebook)

### Outputs

| File | Location | Description |
|------|----------|-------------|
| `environment_report.csv` | `outputs/` | Library name → version table |
| `environment_capabilities.png` | `outputs/` | Visual hardware / library summary |

### Notes & Tips

- Run this notebook first — always. Pin exact versions used into `requirements.txt`.
- If GPU is not detected, all DL notebooks (08, 09) will fall back to CPU; expect ~3–5× slower training.

---

## Notebook 01 — Data Acquisition & Initial Exploration

**Phase:** Phase 1 — Data Understanding & Preparation  
**Purpose:** Download the Kaggle Credit Card Fraud dataset (or load from local cache), validate data integrity end-to-end, and capture first-pass statistics to confirm the raw data is sound before any transformation.

### Key Steps

1. Authenticate with Kaggle API (`kaggle.json`) and download `creditcard.csv`
2. Load DataFrame with `pandas.read_csv`; confirm shape = (284807, 31)
3. Inspect dtypes, memory usage, and column names
4. Run null-value scan (`df.isnull().sum()`)
5. Detect and report duplicates
6. Compute class distribution — visualise as bar + pie chart
7. Generate descriptive statistics (`df.describe()`)
8. Serialise metadata to `dataset_info.json`
9. Export integrity report to `data_integrity_report.csv`
10. Save initial EDA composite plot to `initial_eda.png`

### Techniques & Libraries

| Library | Role |
|---------|------|
| `kaggle` | Dataset download via API |
| `pandas` | DataFrame loading, stats |
| `matplotlib`, `seaborn` | Distribution & class plots |
| `json` | Metadata serialisation |

### Inputs

- Kaggle API credentials (`~/.kaggle/kaggle.json`)  
  *or* locally cached `data/raw/creditcard.csv`

### Outputs

| File | Location | Description |
|------|----------|-------------|
| `creditcard.csv` | `data/raw/` | Raw Kaggle dataset |
| `dataset_info.json` | `outputs/` | Shape, dtypes, column list, class counts |
| `data_integrity_report.csv` | `outputs/` | Nulls, duplicates, range checks per column |
| `initial_eda.png` | `outputs/` | Class distribution + feature histogram grid |

### Notes & Tips

- Dataset features `V1`–`V28` are pre-anonymised via PCA; `Time` and `Amount` are raw.
- **No nulls** expected; if found, flag as data-pipeline error.
- Store `creditcard.csv` once locally — avoid re-downloading every run.

---

## Notebook 02 — Exploratory Data Analysis (EDA)

**Phase:** Phase 1 — Data Understanding & Preparation  
**Purpose:** Perform a rigorous statistical characterisation of every feature — normality tests, outlier profiling, correlation structure, and a thorough visualisation of the class imbalance — to guide all subsequent feature engineering and modelling decisions.

### Key Steps

1. **Normality testing** — Shapiro-Wilk (small samples) and Kolmogorov-Smirnov per feature; record p-values
2. **Q-Q plots** — visualise deviation from Gaussian for `Amount` and `Time`
3. **Outlier analysis** — IQR-based fencing; count & fraction of outliers per feature
4. **Correlation heatmap** — Pearson correlation matrix, highlight |r| > 0.5
5. **Multicollinearity** — Variance Inflation Factor (VIF) per feature
6. **Class imbalance visualisation** — count bar, class-stratified distribution overlays
7. **Statistical report** — compile all metrics to `statistical_report.csv`
8. **9-panel composite plot** — advanced_eda.png

### Techniques & Libraries

| Library | Role |
|---------|------|
| `scipy.stats` | Shapiro-Wilk, KS test, Q-Q data |
| `statsmodels` | VIF computation |
| `seaborn` | Heatmap, violin plots |
| `matplotlib` | Multi-panel figure |
| `pandas` | Descriptive stats |

### Inputs

- `data/raw/creditcard.csv`

### Outputs

| File | Location | Description |
|------|----------|-------------|
| `advanced_eda.png` | `outputs/02_eda/` | 9-panel statistical overview |
| `statistical_report.csv` | `outputs/02_eda/` | Normality stats, VIF, outlier counts per feature |
| `class_imbalance_analysis.png` | `outputs/02_eda/` | Class ratio visualisation |

### Notes & Tips

- `Amount` is heavily right-skewed; log-transform before modelling improves most models.
- All V-features are already zero-mean thanks to PCA — normality tests mostly confirm this.

---

## Notebook 03 — Feature Analysis & Engineering

**Phase:** Phase 1 — Data Understanding & Preparation  
**Purpose:** Derive new, discriminative features from the raw dataset to give models additional signal beyond the anonymised PCA components.

### Key Steps

1. **Permutation feature importance** — train a quick RandomForest; rank raw features
2. **Anomaly score column** — apply Isolation Forest; store `anomaly_score` as a feature
3. **Temporal decomposition** — from `Time` (seconds elapsed) derive:
   - `hour_of_day`, `day_number`, `is_weekend`
4. **Amount features** — log-transform (`log_amount`), magnitude bins (`amount_bin`)
5. **Interaction terms** — e.g., `amount × hour_of_day`, `V1 × V2`
6. **Aggregate statistics** — rolling/expanding stats on `Amount` (mean, std, max)
7. Export enriched dataset; log feature list to `engineered_features_report.csv`

### Techniques & Libraries

| Library | Role |
|---------|------|
| `sklearn.inspection.permutation_importance` | Feature ranking |
| `sklearn.ensemble.IsolationForest` | Anomaly scoring |
| `pandas` datetime ops | Time decomposition |
| `numpy` | Log-transform, binning |

### Inputs

- `data/raw/creditcard.csv`

### Outputs

| File | Location | Description |
|------|----------|-------------|
| `creditcard_engineered.csv` | `data/processed/` | Dataset + all new features |
| `feature_importance.png` | `outputs/03_features/` | Permutation importance bar chart |
| `engineered_features_report.csv` | `outputs/03_features/` | Feature names, types, statistics |
| `temporal_patterns.png` | `outputs/03_features/` | Fraud rate by hour / day plots |

### Notes & Tips

- Keep a feature registry (`engineered_features_report.csv`) — easier to ablate features later.
- Avoid data leakage: compute aggregates only on training rows when applying to test.

---

## Notebook 04 — Handling Class Imbalance

**Phase:** Phase 1 — Data Understanding & Preparation  
**Purpose:** Empirically compare five strategies for handling the 99.8 / 0.2% imbalance and identify which approach (or combination) delivers the best Recall and PR-AUC on a held-out validation slice.

### Key Steps

1. Split 80/20 stratified for this comparison experiment
2. **Strategy A** — Random Undersampling (match majority to minority count)
3. **Strategy B** — SMOTE oversampling (`k_neighbors=5`)
4. **Strategy C** — ADASYN adaptive oversampling
5. **Strategy D** — `class_weight='balanced'` on LogisticRegression (no resampling)
6. **Strategy E** — SMOTE + Tomek Links (hybrid clean-up)
7. Train a fixed LogisticRegression on each balanced dataset; evaluate Precision, Recall, F1, ROC-AUC, PR-AUC
8. Threshold sweep for strategy D — plot Precision vs Recall at varying thresholds
9. Summarise results in `imbalance_strategies_comparison.csv`

### Techniques & Libraries

| Library | Role |
|---------|------|
| `imblearn.over_sampling` | SMOTE, ADASYN |
| `imblearn.under_sampling` | RandomUnderSampler |
| `imblearn.combine` | SMOTETomek |
| `sklearn.linear_model` | LogisticRegression |
| `sklearn.metrics` | `precision_recall_curve`, `roc_auc_score` |

### Inputs

- `data/processed/creditcard_engineered.csv`

### Outputs

| File | Location | Description |
|------|----------|-------------|
| `imbalance_strategies_comparison.csv` | `outputs/04_imbalance/` | Per-strategy metric table |
| `resampling_methods.png` | `outputs/04_imbalance/` | Bar chart + PR-curve overlays |

### Notes & Tips

- **Recommended:** SMOTE or ADASYN typically outperform random undersampling at the cost of training time.
- Threshold tuning (Strategy D) is often as effective as resampling with zero data creation.
- The chosen strategy from this notebook is the one used in Notebook 05.

---

## Notebook 05 — Data Preprocessing & Normalization

**Phase:** Phase 2 — Preprocessing & Baseline  
**Purpose:** Produce the definitive, analysis-ready data splits that all downstream modelling notebooks will consume — correctly stratified, normalised, and balanced.

### Key Steps

1. **Stratified split** — 70% train / 15% validation / 15% test (preserve class ratio)
2. **Normalisation comparison** — fit & compare three scalers on train set:
   - `StandardScaler` (μ=0, σ=1)
   - `MinMaxScaler` (0–1)
   - `RobustScaler` (IQR-based, outlier-resistant)
3. Apply the best-performing scaler (or all three for model-specific use)
4. Apply the chosen resampling strategy (from Notebook 04) to **training set only**
5. Persist arrays with `numpy.save` and scalers with `joblib.dump`
6. Serialise split metadata to `split_info.json`

### Techniques & Libraries

| Library | Role |
|---------|------|
| `sklearn.model_selection.train_test_split` | Stratified splitting |
| `sklearn.preprocessing` | StandardScaler, MinMaxScaler, RobustScaler |
| `imblearn` | Chosen resampling strategy |
| `joblib` | Scaler serialisation |
| `numpy` | Array persistence (`.npy`) |

### Inputs

- `data/processed/creditcard_engineered.csv`

### Outputs

| File | Location | Description |
|------|----------|-------------|
| `X_train_normalized.npy` | `data/processed/` | Normalised, balanced training features |
| `X_val_normalized.npy` | `data/processed/` | Normalised validation features |
| `X_test_normalized.npy` | `data/processed/` | Normalised test features (do NOT touch until Notebook 11) |
| `y_train.npy`, `y_val.npy`, `y_test.npy` | `data/processed/` | Target arrays |
| `scalers.pkl` | `models/` | Fitted scaler(s) for inference |
| `split_info.json` | `outputs/` | Split sizes, class ratios, scaler choice |

### Notes & Tips

- **Never** apply resampling to the validation or test sets.
- Save test arrays but load them only in Notebook 11 to prevent any leakage.

---

## Notebook 06 — Baseline Models

**Phase:** Phase 2 — Preprocessing & Baseline  
**Purpose:** Establish honest performance baselines using four diverse models so all advanced techniques in Phase 3 have a reference to beat.

### Key Steps

1. Load train/val splits from `data/processed/`
2. **Model 1 — Logistic Regression** (linear baseline, `max_iter=1000`)
3. **Model 2 — Random Forest** (100 trees, `class_weight='balanced'`)
4. **Model 3 — Gradient Boosting** (sklearn GradientBoostingClassifier)
5. **Model 4 — Isolation Forest** (anomaly detection; no labels during fit)
6. Evaluate all four on the validation set: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC
7. Stratified 5-fold cross-validation on train set for variance estimation
8. ROC curve overlay plot
9. Serialise trained models with `joblib`

### Techniques & Libraries

| Library | Role |
|---------|------|
| `sklearn.linear_model.LogisticRegression` | Linear baseline |
| `sklearn.ensemble.RandomForestClassifier` | Tree ensemble |
| `sklearn.ensemble.GradientBoostingClassifier` | Sequential ensemble |
| `sklearn.ensemble.IsolationForest` | Unsupervised baseline |
| `sklearn.model_selection.StratifiedKFold` | Cross-validation |
| `sklearn.metrics` | Full metric suite |

### Inputs

- `X_train_normalized.npy`, `X_val_normalized.npy`, `y_train.npy`, `y_val.npy`

### Outputs

| File | Location | Description |
|------|----------|-------------|
| `baseline_comparison.csv` | `outputs/06_baseline/` | Model × metric comparison table |
| `baseline_metrics.png` | `outputs/06_baseline/` | Bar chart + ROC curve panel |
| `model_lr.pkl`, `model_rf.pkl`, etc. | `models/baseline/` | Serialised baseline models |

### Notes & Tips

- Isolation Forest scores are inverted anomaly scores; threshold must be tuned separately.
- Use PR-AUC (not ROC-AUC) as the headline metric given the severe imbalance.

---

## Notebook 07 — Advanced Ensemble Methods

**Phase:** Phase 3 — Advanced Modelling & Evaluation  
**Purpose:** Combine the baseline models through voting, stacking, and blending to achieve better fraud detection than any single model.

### Key Steps

1. Load trained baseline models from `models/baseline/`
2. **Voting Classifier** — hard voting (majority class) and soft voting (averaged probabilities)
3. **Stacking Classifier** — use Logistic Regression as the meta-learner; train on out-of-fold predictions from base models
4. **Blending** — simple probability averaging of all base models
5. **Weighted Ensemble** — assign weights proportional to each model's val Recall
6. Evaluate all ensembles on validation set; compare to best baseline
7. Select champion ensemble for Phase 3 continuation

### Techniques & Libraries

| Library | Role |
|---------|------|
| `sklearn.ensemble.VotingClassifier` | Hard / soft voting |
| `sklearn.ensemble.StackingClassifier` | Meta-learning |
| `numpy` | Probability averaging / weighting |

### Inputs

- Trained baseline model files (`models/baseline/`)
- `X_train_normalized.npy`, `X_val_normalized.npy`

### Outputs

| File | Location | Description |
|------|----------|-------------|
| `ensemble_comparison.csv` | `outputs/07_ensemble/` | Ensemble × metric table |
| `ensemble_performance.png` | `outputs/07_ensemble/` | Precision-Recall curves overlay |
| `model_stacking.pkl` | `models/` | Best stacking model |

### Notes & Tips

- Stacking generally beats voting if base models are diverse (different algorithm families).
- Use out-of-fold predictions for stacking to avoid leakage in meta-learner training.

---

## Notebook 08 — Deep Learning Models

**Phase:** Phase 3 — Advanced Modelling & Evaluation  
**Purpose:** Apply neural network architectures that can learn non-linear fraud patterns, with special handling for the class imbalance via class weights and Focal Loss.

### Key Steps

1. Define **MLP Architecture A** — Dense(256) → BatchNorm → Dropout(0.3) → Dense(128) → Dropout(0.2) → Dense(1, sigmoid)
2. Define **MLP Architecture B** — same structure with `class_weight` set to fraud-class weight
3. Define **Focal Loss variant** — custom Keras loss `α=0.25, γ=2.0`
4. Train each architecture with:
   - Optimizer: Adam (`lr=1e-3`)
   - Callbacks: `EarlyStopping(patience=10)`, `ReduceLROnPlateau(factor=0.5)`
5. Plot training & validation loss / Recall curves per model
6. Evaluate on validation set; compare to ensemble models

### Techniques & Libraries

| Library | Role |
|---------|------|
| `tensorflow.keras` | Model definition & training |
| `tensorflow.keras.callbacks` | EarlyStopping, ReduceLROnPlateau |
| Custom `focal_loss` | Imbalance-aware loss |
| `sklearn.metrics` | Recall, PR-AUC evaluation |

### Inputs

- `X_train_normalized.npy`, `X_val_normalized.npy`

### Outputs

| File | Location | Description |
|------|----------|-------------|
| `neural_network_performance.csv` | `outputs/08_deep_learning/` | Architecture × metric table |
| `training_curves.png` | `outputs/08_deep_learning/` | Loss & recall curves per model |
| `model_mlp_best.keras` | `models/` | Best Keras model weights |

### Notes & Tips

- Focal Loss is particularly effective here — it down-weights the easy majority class.
- If GPU is available (Notebook 00 check), training is 10–20× faster.
- Always reset Keras session between model definitions to avoid graph pollution.

---

## Notebook 09 — Anomaly Detection & Hybrid Approaches

**Phase:** Phase 3 — Advanced Modelling & Evaluation  
**Purpose:** Exploit the fact that fraud is rare and structurally different using unsupervised anomaly detectors; combine their scores with supervised models in a hybrid pipeline.

### Key Steps

1. **Isolation Forest deep dive** — sweep `contamination` from 0.001 to 0.05; find optimal
2. **One-Class SVM** — tune `nu` (upper bound on fraction of outliers) and `kernel`
3. **Local Outlier Factor (LOF)** — tune `n_neighbors`; use `novelty=True` for new data
4. **Autoencoder** — Encoder(128 → 64 → 32) + Decoder(32 → 64 → 128 → features); train on legitimate transactions only; use reconstruction error as anomaly score
5. **Hybrid pipeline** — threshold anomaly score; pass flagged transactions to the best supervised model for final verdict
6. Compare all approaches on validation set

### Techniques & Libraries

| Library | Role |
|---------|------|
| `sklearn.ensemble.IsolationForest` | Tree-based anomaly |
| `sklearn.svm.OneClassSVM` | Kernel-based anomaly |
| `sklearn.neighbors.LocalOutlierFactor` | Density-based anomaly |
| `tensorflow.keras` | Autoencoder architecture |

### Inputs

- `X_train_normalized.npy`, `X_val_normalized.npy`

### Outputs

| File | Location | Description |
|------|----------|-------------|
| `anomaly_detection_comparison.csv` | `outputs/09_anomaly/` | Method × metric table |
| `anomaly_score_distribution.png` | `outputs/09_anomaly/` | Score distributions for fraud vs legit |
| `autoencoder_model.keras` | `models/` | Trained autoencoder |

### Notes & Tips

- Autoencoder threshold = mean reconstruction error + 2σ on training (legitimate) set.
- LOF requires `novelty=True` to score unseen test data; fit only on training set.

---

## Notebook 10 — Hyperparameter Tuning & Optimisation

**Phase:** Phase 3 — Advanced Modelling & Evaluation  
**Purpose:** Push the best-performing supervised models from previous notebooks to their peak Recall / PR-AUC via systematic hyperparameter search and optimal decision threshold selection.

### Key Steps

1. Identify top-2 candidate models from Notebooks 06–09 (by val PR-AUC)
2. **RandomizedSearchCV** — broad exploration of hyperparameter space (100 iterations, 5-fold CV, `scoring='recall'`)
3. **Bayesian Optimisation with Optuna** — narrow search around RandomizedSearch best params; 50 trials
4. **Threshold Optimisation** — generate Precision-Recall curve; find threshold maximising F-beta (β=2, recall-biased)
5. Log all trial results to `tuning_results.csv`
6. Serialise final optimal hyperparameters to `optimal_hyperparameters.json`

### Techniques & Libraries

| Library | Role |
|---------|------|
| `sklearn.model_selection.RandomizedSearchCV` | Random search |
| `optuna` | Bayesian optimisation |
| `sklearn.metrics.precision_recall_curve` | Threshold analysis |
| `scipy.stats` | Hyperparameter distributions |

### Inputs

- `X_train_normalized.npy`, `X_val_normalized.npy`
- Best model from Notebooks 06/07/08

### Outputs

| File | Location | Description |
|------|----------|-------------|
| `tuning_results.csv` | `outputs/10_tuning/` | All trial params + scores |
| `optimal_hyperparameters.json` | `models/` | Best params per model |
| `threshold_analysis.png` | `outputs/10_tuning/` | Precision-Recall vs threshold plot |

### Notes & Tips

- Set `scoring='recall'` or a custom F-beta scorer — do not optimise accuracy.
- Optuna's `pruner=MedianPruner()` cuts unpromising trials early, saving compute time.

---

## Notebook 11 — Final Model Evaluation & Explainability

**Phase:** Phase 3 — Advanced Modelling & Evaluation  
**Purpose:** Produce the definitive model performance report on the untouched test set, generate full model explainability artefacts, and quantify the business cost impact of the system.

### Key Steps

1. Load **final tuned model** and `X_test_normalized.npy` (first time test set is used)
2. **Final Metrics** — Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC on test set
3. **Confusion Matrix** — normalised heatmap (TP, FP, FN, TN)
4. **ROC Curve** — with AUC annotation vs baseline
5. **Precision-Recall Curve** — with PR-AUC vs no-skill line
6. **SHAP Analysis**:
   - `shap.TreeExplainer` or `shap.KernelExplainer` (model-dependent)
   - Summary plot (feature importance across test set)
   - Decision plot (why did model flag this specific transaction?)
   - Waterfall plot (individual prediction explanation)
7. **Cost-Benefit Analysis** — assume FN cost (missed fraud) = transaction amount; FP cost (false alert) = $5 operational cost; compute total cost at optimal threshold vs naïve baseline
8. Export comprehensive `model_report.json`

### Techniques & Libraries

| Library | Role |
|---------|------|
| `shap` | Model-agnostic explainability |
| `sklearn.metrics` | Full metric suite + confusion matrix |
| `matplotlib` | All evaluation plots |
| `json` | Model report serialisation |

### Inputs

- Final tuned model (`models/best_model.pkl` or `.keras`)
- `X_test_normalized.npy`, `y_test.npy`
- `optimal_hyperparameters.json`

### Outputs

| File | Location | Description |
|------|----------|-------------|
| `final_evaluation.png` | `outputs/11_final/` | Confusion matrix + ROC + PR curves |
| `shap_analysis.png` | `outputs/11_final/` | SHAP summary + decision plots |
| `model_report.json` | `outputs/11_final/` | All final metrics + cost analysis |

### Notes & Tips

- **Only open the test set here** — treating it as sacrosanct prevents overly optimistic estimates.
- SHAP `KernelExplainer` is slow on large datasets; sample 200–500 test rows for summary plots.
- Cost-benefit analysis is what makes ML results understandable to non-technical stakeholders.

---

## 📦 Full Tech Stack

| Library | Version | Used In |
|---------|---------|---------|
| `scikit-learn` | 1.8.0 | 00–11 |
| `TensorFlow` | 2.21.0 | 08, 09 |
| `Keras` | 3.14.1 | 08, 09 |
| `pandas` | 3.0.2 | 00–11 |
| `numpy` | 2.4.4 | 00–11 |
| `matplotlib` | 3.10.9 | 00–11 |
| `seaborn` | 0.13.2 | 02–04 |
| `scipy` | 1.17.1 | 02 |
| `imbalanced-learn` | 0.12.0 | 04, 05 |
| `shap` | 0.45.1 | 11 |
| `xgboost` | 2.1.0 | 07, 10 |
| `lightgbm` | 4.1.1 | 07, 10 |
| `optuna` | latest | 10 |
| `plotly` | 5.20.0 | optional dashboards |

---

## 🗂️ Directory Structure

```
03_Credit_Card_Fraud_Detection/
├── notebook_guide.md          ← this file
├── README.md
├── data/
│   ├── raw/
│   │   └── creditcard.csv
│   └── processed/
│       ├── creditcard_engineered.csv
│       ├── X_train_normalized.npy
│       ├── X_val_normalized.npy
│       ├── X_test_normalized.npy
│       ├── y_train.npy, y_val.npy, y_test.npy
│       └── scalers.pkl
├── models/
│   ├── baseline/              (Notebook 06)
│   ├── best_model.pkl         (Notebook 10)
│   ├── autoencoder_model.keras (Notebook 09)
│   └── optimal_hyperparameters.json
├── notebooks/
│   ├── 00_Environment_Setup.ipynb
│   ├── 01_Data_Acquisition.ipynb
│   ├── 02_EDA.ipynb
│   ├── 03_Feature_Engineering.ipynb
│   ├── 04_Class_Imbalance.ipynb
│   ├── 05_Preprocessing.ipynb
│   ├── 06_Baseline_Models.ipynb
│   ├── 07_Ensemble_Methods.ipynb
│   ├── 08_Deep_Learning.ipynb
│   ├── 09_Anomaly_Detection.ipynb
│   ├── 10_Hyperparameter_Tuning.ipynb
│   └── 11_Final_Evaluation.ipynb
├── outputs/
│   ├── 02_eda/
│   ├── 03_features/
│   ├── 04_imbalance/
│   ├── 06_baseline/
│   ├── 07_ensemble/
│   ├── 08_deep_learning/
│   ├── 09_anomaly/
│   ├── 10_tuning/
│   └── 11_final/
├── reports/
└── src/
```

---

## ▶️ How to Run the Pipeline

```bash
# 1. Set up environment
pip install -r requirements.txt

# 2. Place Kaggle credentials
cp kaggle.json ~/.kaggle/kaggle.json

# 3. Run notebooks in order
jupyter nbconvert --to notebook --execute notebooks/00_Environment_Setup.ipynb
jupyter nbconvert --to notebook --execute notebooks/01_Data_Acquisition.ipynb
# ... continue 02 → 11
```

Or open each notebook in VS Code / JupyterLab and run all cells sequentially.

---

*Generated: 2026-05-18 | Project: Credit Card Fraud Detection | Pipeline version: 1.0*
