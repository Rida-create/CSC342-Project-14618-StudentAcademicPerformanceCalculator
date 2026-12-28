# Viva Preparation Guide — Student Academic Performance Calculator

**Course:** CSC-342 — Artificial Neural Networks and Deep Learning  
**Instructor:** Muhammad Salman  
**Project:** Student Academic Performance Calculator (ANN / MLP Regression)

---

## 1. Project Architecture & Code Locations

| File | Purpose & Key Symbols |
|---|---|
| [config.py](config.py) | Central configuration: `RANDOM_SEED = 42`, `TARGET_COLUMN = "G3"`, `EXCLUDED_FEATURES = ["G1", "G2"]`, `TRAIN_SIZE = 0.70`, `VAL_SIZE = 0.15`, `TEST_SIZE = 0.15`, `BATCH_SIZE = 32`, `MAX_EPOCHS = 100`, `LEARNING_RATE = 0.001`, `DROPOUT_RATE = 0.30`, `EARLY_STOPPING_PATIENCE = 12`, `SUPPORT_THRESHOLD = 10.0`. |
| [src/data_loader.py](src/data_loader.py) | `download_uci_dataset()`, `load_raw_dataset()`, `run_eda()` — downloads `student-por.csv` from UCI, performs EDA, saves 6 plots under `results/exploratory_analysis/`, and writes `dataset/dataset_information.txt`. |
| [src/preprocessing.py](src/preprocessing.py) | `separate_features_and_target()`, `build_preprocessor()`, `prepare_and_split_data()` — splits data 70/15/15, fits `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) **only on training data**, saves `models/preprocessor.pkl`. |
| [src/model_builder.py](src/model_builder.py) | `build_baseline_model()` (`64 -> 32 -> 1`) and `build_improved_model()` (`64 -> Dropout(0.30) -> 32 -> 1`), compiled with `Adam(0.001)`, `loss="mse"`, `metrics=["mae"]`. |
| [src/train.py](src/train.py) | `train_models()` — trains both models on identical splits, applies `EarlyStopping` and `ModelCheckpoint` to Model B, selects the best model via **validation loss**, and saves `models/best_model.keras` and `models/model_metadata.json`. |
| [src/evaluate.py](src/evaluate.py) | `compute_regression_metrics()`, `evaluate_all()` — evaluates on the untouched 98-sample test set, computes MAE/MSE/RMSE with Scikit-learn, generates loss/MAE curves, actual-vs-predicted scatter, residual distribution, and `results/model_comparison/model_comparison.csv`. |
| [src/predict.py](src/predict.py) | `load_artifacts()`, `validate_student_input()`, `predict_student_grade()` — loads `.keras` model and `.pkl` preprocessor, validates 30 inputs (rejecting `G1`, `G2`, `G3`), clips output to `[0, 20]`, and applies the `< 10.0` academic support threshold rule. |
| [app.py](app.py) | Streamlit web dashboard with 6 sections (`Home`, `Dataset Information`, `Model Architecture`, `Student Prediction`, `Model Performance`, `About / Limitations`) using `@st.cache_resource` and `@st.cache_data`. |

---

## 2. Actual Experimental Results (70/15/15 Split, `random_state=42`)

- **Dataset:** 649 rows, 33 columns, 0 missing values, 0 duplicates.
- **Splits:** 454 Training (70%), 97 Validation (15%), 98 Test (15%).
- **Transformed Input Dimension:** 56 features (from 30 raw inputs: 13 numerical + 17 categorical).

| Model Configuration | Epochs Completed | Time (s) | Train Loss (MSE) | Val Loss (MSE) | Test MAE | Test MSE | Test RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Model A: Baseline MLP** (`64 -> 32 -> 1`) | 100 | 12.875 | 0.4597 | 9.1154 | 2.8924 | 13.2605 | 3.6415 |
| **Model B: Improved MLP** (`64 -> Dropout(0.30) -> 32 -> 1`) | 24 (best: 12) | 3.417 | 8.4820 | **7.7929** | **2.3660** | **9.9378** | **3.1524** |

---

## 3. Core Viva Questions & Answers (1–35)

1. **What is an Artificial Neural Network (ANN)?**  
   An ANN is a computational model inspired by biological neural networks, composed of interconnected layers of artificial neurons that learn patterns from data by adjusting connection weights and biases through training.

2. **What is an MLP (Multilayer Perceptron)?**  
   An MLP is a feedforward ANN consisting of an input layer, one or more fully connected (`Dense`) hidden layers with non-linear activation functions, and an output layer. In this project, `build_improved_model()` uses `Input(56) -> Dense(64, ReLU) -> Dropout(0.30) -> Dense(32, ReLU) -> Dense(1, Linear)`.

3. **Why was ANN selected?**  
   Student performance depends on complex, non-linear interactions among demographic, family, study-habit, and attendance variables. An MLP can learn these non-linear combinations automatically without manual polynomial feature engineering.

4. **Why is this a regression problem?**  
   The target variable `G3` is a continuous numerical grade ranging from `0` to `20`. Predicting a continuous scalar quantity rather than discrete class labels is a regression task.

5. **What is a neuron?**  
   A neuron computes a weighted sum of its inputs plus a bias term, $z = \sum_i w_i x_i + b$, and applies an activation function $a = f(z)$ to produce its output.

6. **What are weights and biases?**  
   **Weights ($w$)** control the strength and direction (positive/negative) of each input connection; **biases ($b$)** shift the activation threshold independently of the inputs, allowing neurons to fit data that does not pass through the origin.

7. **What are activation functions?**  
   Activation functions introduce non-linearity into hidden layers. Without non-linear activations, stacking multiple linear layers collapses mathematically into a single linear transformation.

8. **Why was ReLU selected?**  
   $\text{ReLU}(z) = \max(0, z)$ is computationally fast, avoids the vanishing gradient problem for positive activations, and produces sparse representations, making it ideal for hidden layers in tabular MLPs.

9. **Why was linear activation used in the output layer?**  
   A linear activation $f(z) = z$ outputs an unbounded real number, allowing the network to predict any continuous grade value (unlike sigmoid, which squashes outputs to $(0, 1)$, or ReLU, which clips negative values during gradient updates).

10. **What is forward propagation?**  
    Forward propagation passes the 56-dimensional preprocessed input vector sequentially through `hidden_1`, `dropout_1` (inactive during inference), `hidden_2`, and `output_layer` to compute $\hat{y}$.

11. **What is backpropagation?**  
    Backpropagation applies the chain rule of calculus backward from the MSE loss at the output layer to compute gradients $\frac{\partial \mathcal{L}}{\partial w}$ and $\frac{\partial \mathcal{L}}{\partial b}$ for every layer.

12. **What is gradient descent?**  
    Gradient descent iteratively updates weights in the opposite direction of the loss gradient, $w \leftarrow w - \eta \frac{\partial \mathcal{L}}{\partial w}$, to minimize the objective function.

13. **What is the Adam optimizer?**  
    Adam (Adaptive Moment Estimation) combines momentum (exponentially decaying average of past gradients) and RMSProp (exponentially decaying average of squared gradients) to adapt per-parameter learning rates, initialized here at `learning_rate = 0.001`.

14. **What is MSE (Mean Squared Error)?**  
    $$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$  
    Used as the training loss function; squaring errors penalizes large grade prediction mistakes more heavily and provides a smooth, differentiable gradient. Selected Model B achieved Test MSE = `9.9378`.

15. **What is MAE (Mean Absolute Error)?**  
    $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$  
    Measures the average absolute error in grade points (0–20). Selected Model B achieved Test MAE = `2.3660` grade points.

16. **What is RMSE (Root Mean Squared Error)?**  
    $$\text{RMSE} = \sqrt{\text{MSE}}$$  
    Converts MSE back into original grade units (0–20) while retaining sensitivity to large errors. Selected Model B achieved Test RMSE = `3.1524`.

17. **Why is feature scaling important?**  
    Numerical features have very different ranges (e.g., `absences` 0–93 vs. `studytime` 1–4). `StandardScaler` standardizes them to mean 0 and variance 1 so gradients stay balanced, preventing large-scale features from dominating weight updates and helping Adam converge faster.

18. **What is one-hot encoding?**  
    `OneHotEncoder(handle_unknown="ignore")` converts nominal categorical variables (e.g., `Mjob`, `reason`, `school`) into binary indicator columns without imposing a false ordinal ranking. `handle_unknown="ignore"` prevents crashes if an unseen category appears during inference.

19. **Why do we handle missing values?**  
    Neural networks cannot process `NaN` values—a single `NaN` propagates into `NaN` weights and loss. Even though `student-por.csv` has 0 missing values, our `ColumnTransformer` includes `SimpleImputer` (median for numerical, most-frequent for categorical) for production robustness.

20. **What is dropout?**  
    `Dropout(0.30)` randomly sets 30% of `hidden_1` outputs to zero during each training step. This prevents neurons from co-adapting to noise in the 454-sample training set and acts as an ensemble regularizer.

21. **What is early stopping?**  
    `EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True)` stops training if validation MSE does not improve for 12 consecutive epochs and restores the best weights. In Model B, training stopped at epoch 24 and restored epoch 12 weights (`val_loss = 7.7929`).

22. **What is overfitting?**  
    Overfitting occurs when a model memorizes training data noise and fails to generalize to unseen data. **Model A** demonstrated severe overfitting: its training MSE dropped to `0.4597` while validation MSE climbed to `9.1154` (Test MAE `2.8924`).

23. **What is underfitting?**  
    Underfitting occurs when a model is too simple or under-trained to capture underlying patterns, resulting in high error on both training and validation sets.

24. **What is data leakage?**  
    Data leakage happens when information from validation/test sets or future outcomes influences training. We prevented it in two ways: (1) fitting `preprocessor` strictly on `X_train` (454 rows), and (2) excluding `G1` and `G2`.

25. **Why were G1 and G2 excluded?**  
    `G1` and `G2` are first- and second-period exam grades. Including them would make the model rely on prior exam scores rather than predicting early-stage performance from demographics, study habits, and attendance.

26. **Why was G3 selected as the target?**  
    `G3` is the final period grade (0–20) representing overall course performance, which directly aligns with identifying students who need early academic support.

27. **Why did we use a 70/15/15 split?**  
    With 649 records, 70% (454 samples) provides sufficient training data, while 15% (97 samples) for validation and 15% (98 samples) for testing give reliable, separate sets for model selection and final unbiased evaluation.

28. **What is the difference between training and validation data?**  
    Training data updates model weights via backpropagation; validation data is never used for weight updates and instead guides early stopping and model selection (choosing Model B over Model A).

29. **Why must the test set remain separate?**  
    If the test set were used during training or model selection, reported metrics would be optimistically biased. Keeping the 98 test samples untouched until final evaluation ensures an honest measure of generalization.

30. **How does Streamlit generate predictions?**  
    `app.py` caches and loads `models/best_model.keras` and `models/preprocessor.pkl` via `@st.cache_resource`, collects the 30 validated inputs into a single-row DataFrame, calls `predict_student_grade()` in `src/predict.py`, clips the grade to `[0, 20]`, and checks the configurable threshold.

31. **What is the role of the preprocessing pipeline?**  
    `models/preprocessor.pkl` guarantees that inference inputs undergo the exact same imputation, scaling (using training mean/std), and one-hot encoding (56 columns) used during training.

32. **How did we compare the two ANN configurations?**  
    Both models used identical data splits (`random_state=42`), batch size (32), optimizer (`Adam`, lr=0.001), and loss (`MSE`). Model B was selected strictly because its validation loss (`7.7929`) beat Model A (`9.1154`).

33. **What were the actual model results?**  
    Selected Model B achieved **Test MAE = 2.3660**, **Test MSE = 9.9378**, and **Test RMSE = 3.1524** on the 98 untouched test samples (vs. Model A's Test MAE `2.8924`, MSE `13.2605`, RMSE `3.6415`).

34. **What are the project's limitations?**  
    Small dataset (649 samples from two Portuguese schools in 2005–2006), higher prediction uncertainty due to excluding `G1`/`G2`, potential socioeconomic bias in features, and a simple threshold rule (`G3 < 10.0`) rather than a validated institutional policy.

35. **What improvements could be made in the future?**  
    Collect larger multi-university datasets, perform k-fold cross-validation, tune hyperparameters systematically (e.g., Keras Tuner), add SHAP/feature importance explainability, and calibrate prediction intervals.

---

## 4. Likely Strict Examiner Follow-Up Questions

- **Q: Why is Test MAE ~2.37 grade points when papers using G1/G2 get MAE < 1.0?**  
  *A:* Because `G1` and `G2` correlate >0.80 with `G3`. Excluding them makes the problem genuinely an early-stage prediction task using only background/behavioral features, where ~2.37 points on a 0–20 scale is an honest, realistic result.
- **Q: How do you know `preprocessor.pkl` didn't leak test statistics?**  
  *A:* In `src/preprocessing.py`, `preprocessor.fit_transform(X_train_raw)` is called only on the 454 training rows; `X_val_raw` and `X_test_raw` only call `.transform()`.
- **Q: What happens if a user enters a category not seen in training?**  
  *A:* `OneHotEncoder(handle_unknown="ignore")` encodes unseen categories as all-zero indicator vectors instead of raising an exception.
