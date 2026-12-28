# Student Academic Performance Calculator

**Course:** CSC-342 — Artificial Neural Networks and Deep Learning  
**Category:** Artificial Neural Network (ANN) / Multilayer Perceptron (MLP) Regression  

---

## 1. Project Description
The **Student Academic Performance Calculator** is an end-to-end Artificial Neural Network regression system designed to estimate a student's final academic grade (**G3**, on a 0–20 scale) using early-stage demographic, family, study-habit, and attendance attributes. Built with TensorFlow/Keras, Scikit-learn, and Streamlit, the application provides an interactive dashboard for data exploration, model inspection, performance evaluation, and real-time grade prediction with an early academic support indicator.

## 2. Problem Statement
Universities and academic advisors need to identify students who may benefit from early academic support before mid-term or prior-period examination scores become available. Relying on prior grades (`G1`, `G2`) makes early intervention impossible at the start of a term. This project addresses early-stage prediction by modeling non-exam student attributes to estimate final performance (`G3`).

## 3. Project Objectives
- Acquire and analyze the official UCI Student Performance dataset (`student-por.csv`).
- Build a reproducible, leak-free Scikit-learn preprocessing pipeline (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`).
- Design, train, and compare two Multilayer Perceptron (MLP) regression architectures (Baseline vs. Dropout + Early Stopping).
- Select the best model strictly via validation loss and evaluate it once on an untouched test split using MAE, MSE, and RMSE.
- Deploy an interactive Streamlit web application backed by the actual trained `.keras` model and `.pkl` preprocessor.

## 4. Dataset Source
- **Repository:** UCI Machine Learning Repository — Student Performance Dataset  
- **Official URL:** https://archive.ics.uci.edu/dataset/320/student+performance  
- **Selected File:** `dataset/student-por.csv` (Portuguese language course)  
- **Authors:** Paulo Cortez and Alice Silva (2008), University of Minho, Portugal

## 5. Dataset Description
- **Total Records:** 649 students
- **Total Columns:** 33
- **Missing Values:** 0 (verified programmatically; imputation pipeline still preserved for inference safety)
- **Duplicate Rows:** 0
- **Target Variable:** `G3` (Final period grade, range 0–20)
- **Excluded Variables:** `G1` (first-period grade) and `G2` (second-period grade) are excluded from model inputs to enforce early-stage prediction without prior grade leakage.
- **Input Features:** 30 attributes (13 numerical, 17 categorical) covering demographics (`age`, `sex`, `address`), family background (`Medu`, `Fedu`, `Mjob`, `Fjob`, `famrel`), study habits (`studytime`, `failures`, `schoolsup`, `higher`), and attendance/lifestyle (`absences`, `Dalc`, `Walc`, `health`).

## 6. Preprocessing Methodology
1. **Feature/Target Separation:** `G1`, `G2`, and `G3` are removed from `X`; `G3` is assigned as `y`.
2. **Reproducible 70/15/15 Split:** `train_test_split` with `random_state=42` divides the 649 records into:
   - **Training set:** 454 samples (70%)
   - **Validation set:** 97 samples (15%)
   - **Test set:** 98 samples (15%)
3. **Leak-Free ColumnTransformer Pipeline (fitted on training data only):**
   - **Numerical features (13):** `SimpleImputer(strategy="median")` followed by `StandardScaler()`.
   - **Categorical features (17):** `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore")`.
   - **Transformed Feature Dimension:** 56 features.
4. **Persistence:** The fitted pipeline is saved to `models/preprocessor.pkl` via Joblib.

## 7. ANN Architecture
Two Multilayer Perceptron (MLP) regression architectures were implemented in TensorFlow/Keras:
- **Model A (Baseline MLP):** `Input(56) -> Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(1, Linear)`
- **Model B (Improved MLP):** `Input(56) -> Dense(64, ReLU) -> Dropout(0.30) -> Dense(32, ReLU) -> Dense(1, Linear)`

## 8. Training Configuration
- **Loss Function:** Mean Squared Error (`mse`)
- **Optimizer:** Adam (`learning_rate = 0.001`)
- **Evaluation Metric:** Mean Absolute Error (`mae`)
- **Batch Size:** 32
- **Maximum Epochs:** 100
- **Random Seed:** 42

## 9. Model Improvement Techniques
- **Dropout (0.30):** Randomly zeroes 30% of activations after the first hidden layer during training to prevent co-adaptation and reduce overfitting on the 454-sample training set.
- **Early Stopping:** Monitors `val_loss` with `patience=12` and `restore_best_weights=True`, halting training when validation error stops improving.
- **ModelCheckpoint:** Saves the best validation-loss weights to `models/improved_model.keras` (and the winning model to `models/best_model.keras`).

## 10. Evaluation Metrics
Because predicting `G3` is a continuous regression task, models are evaluated using:
- **MAE (Mean Absolute Error):** Average absolute grade-point error.
- **MSE (Mean Squared Error):** Average squared error, penalizing larger deviations.
- **RMSE (Root Mean Squared Error):** Square root of MSE, expressed in original grade units (0–20).

## 11. Actual Model Results & 12. Model Comparison
All metrics below are from actual execution on the 70/15/15 split (`random_state=42`):

| Model Configuration | Epochs Completed | Training Time (s) | Training Loss (MSE) | Validation Loss (MSE) | Test MAE | Test MSE | Test RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Model A: Baseline MLP** (`64 -> 32 -> 1`) | 100 | 12.875 | 0.4597 | 9.1154 | 2.8924 | 13.2605 | 3.6415 |
| **Model B: Improved MLP** (`64 -> Dropout(0.30) -> 32 -> 1`) | 24 (best: 12) | 3.417 | 8.4820 | **7.7929** | **2.3660** | **9.9378** | **3.1524** |

**Key Finding:** Model A severely overfit the small training set (Train MSE `0.4597` vs. Val MSE `9.1154`). Adding Dropout (`0.30`) and Early Stopping in Model B prevented overfitting, reduced training time by ~73%, improved validation MSE to `7.7929`, and lowered Test MAE from `2.8924` to `2.3660`.

## 13. Technologies Used
- Python 3.12, TensorFlow / Keras, Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, Joblib, Streamlit

## 14. Repository Structure
```text
├── dataset/
│   ├── student-por.csv
│   └── dataset_information.txt
├── notebooks/
│   └── model_training.ipynb
├── models/
│   ├── best_model.keras
│   ├── baseline_model.keras
│   ├── improved_model.keras
│   ├── preprocessor.pkl
│   └── model_metadata.json
├── results/
│   ├── exploratory_analysis/
│   ├── training_history/
│   ├── evaluation/
│   └── model_comparison/
├── screenshots/
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── model_builder.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
├── Project_Report.pdf
└── Viva_Preparation.md
```

## 15. Installation Instructions
```bash
git clone <YOUR_GITHUB_REPO_URL>
cd <REPO_FOLDER>
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

## 16. Local Execution Instructions
1. (Optional) Re-run the full ML pipeline:
   ```bash
   python -m src.data_loader
   python -m src.preprocessing
   python -m src.train
   python -m src.evaluate
   ```
2. Launch the Streamlit application:
   ```bash
   streamlit run app.py
   ```

## 17. Streamlit Community Cloud Deployment Instructions
1. Push this repository (including `app.py`, `requirements.txt`, `dataset/student-por.csv`, `models/`, and `results/`) to GitHub.
2. Sign in at https://share.streamlit.io/ using your GitHub account.
3. Click **New app**, select your repository (`CSC342-Project-<RegistrationNumber>-StudentAcademicPerformanceCalculator`), select branch `main`, and set main file path to `app.py`.
4. Click **Deploy!** and monitor the build logs.

## 18. Limitations
- Small sample size (649 records) from two Portuguese secondary schools (2005–2006).
- Excluding `G1` and `G2` increases prediction uncertainty because mid-term exam performance is unavailable at the early prediction point.
- The academic support threshold (`G3 < 10.0`) is a simple demonstration rule applied to a regression output, not a validated institutional policy.

## 19. References
1. Cortez, P., & Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance*. Proceedings of 5th Annual Future Business Technology Conference (FUBUTEC 2008), pp. 5–12.
2. UCI Machine Learning Repository: Student Performance Dataset. https://archive.ics.uci.edu/dataset/320/student+performance
3. Chollet, F., et al. (2015). *Keras*. https://keras.io
4. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, pp. 2825–2830.

## 20. Live Application URL
- **Live Streamlit App:** `[Pending Deployment — Add URL after deploying on Streamlit Community Cloud]`
