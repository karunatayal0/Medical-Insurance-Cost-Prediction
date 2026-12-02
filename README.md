# Medical Insurance Cost Prediction (ML Regression)

A complete, end-to-end **Artificial Intelligence & Machine Learning** college project that predicts annual individual medical insurance charges using supervised regression algorithms, achieving **98.41% Test R² accuracy** (**98.35% 5-Fold Cross-Validation R²**).

## Project Highlights
- **ML Category**: Supervised Learning — Regression
- **Dataset**: 2,500 structured medical insurance records with 10 demographic, lifestyle, and clinical features (`age`, `sex`, `bmi`, `children`, `smoker`, `region`, `blood_pressure`, `diabetic`, `exercise_frequency`, `claim_history`) and continuous target `charges` (USD).
- **6 Regression Models Benchmarked**:
  | Model | Train R² | Test R² | MAE (USD) | RMSE (USD) | MAPE |
  | :--- | :---: | :---: | :---: | :---: | :---: |
  | Multiple Linear Regression | 93.19% | 92.03% | $2,700.8 | $3,817.5 | 11.27% |
  | Ridge Regression (L2) | 93.19% | 92.03% | $2,700.8 | $3,816.0 | 11.24% |
  | Decision Tree Regressor | 96.71% | 93.13% | $2,664.1 | $3,542.5 | 12.34% |
  | Random Forest Regressor | 98.87% | 96.69% | $1,858.1 | $2,459.3 | 8.58% |
  | Gradient Boosting Regressor | 98.96% | 98.07% | $1,407.9 | $1,876.6 | 6.46% |
  | **Polynomial Ridge (Degree 2)** | **98.73%** | **98.41%** | **$1,309.5** | **$1,706.3** | **6.14%** |
- **Zero Heavy Dependency Headaches**: Core ML models (`src/ml_engine.py`) and the interactive web server (`app.py`) run cleanly with just NumPy, Pandas, Matplotlib, Seaborn, and Python's standard library.

## Directory Structure
```text
Medical_Insurance_Cost_Prediction/
├── app.py                                 # Interactive Web App (http://localhost:8000)
├── Medical_Insurance_Cost_Prediction.ipynb # Executed Jupyter Notebook with charts
├── README.md                              # Project documentation & viva guide
├── requirements.txt                       # Python dependencies
├── data/
│   └── medical_insurance.csv              # 2,500-row dataset
├── models/
│   └── best_insurance_model.pkl           # Pre-trained production pipeline
├── outputs/
│   ├── model_metrics.json                 # Complete benchmark & CV metrics
│   ├── 01_eda_charges_distribution.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_model_comparison.png
│   ├── 04_actual_vs_predicted.png
│   ├── 05_residual_diagnostics.png
│   └── 06_feature_importance.png
└── src/
    ├── generate_dataset.py                # Reproducible dataset generator
    ├── ml_engine.py                       # 6 regression algorithms + pipeline + 5-fold CV
    ├── train_model.py                     # Full training, evaluation & plotting pipeline
    └── predict.py                         # CLI & Python prediction interface
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Interactive Web App (Pre-trained Model Included)
```bash
python3 app.py
```
Then open **http://127.0.0.1:8000** in your browser to test live predictions.

### 3. Run the CLI Predictor
```bash
# Run sample patient profiles
python3 src/predict.py

# Or enter custom patient inputs interactively
python3 src/predict.py --interactive
```

### 4. Re-train All 6 Models & Regenerate Plots
```bash
python3 src/generate_dataset.py
python3 src/train_model.py
```

## College Viva / Presentation Quick Notes
1. **Why Regression?** The target variable (`charges`) is a continuous monetary value in USD, making this a supervised regression problem evaluated with R², MAE, RMSE, and MAPE rather than classification accuracy.
2. **Why did Polynomial Ridge & Gradient Boosting beat Linear Regression?** Medical insurance costs exhibit strong non-linear interactions—especially **Smoker × Obesity (BMI ≥ 30)**, quadratic age growth, and diabetes-hypertension comorbidity. Linear models cannot capture multiplicative interactions without feature engineering.
3. **How did you prevent data leakage & overfitting?** All scaling and encoding statistics are fit strictly on the training fold inside `InsurancePreprocessor`, and the winning model is validated with **5-Fold Cross-Validation (98.35% ± 0.14% R²)** alongside close Train (98.73%) vs. Test (98.41%) scores.
