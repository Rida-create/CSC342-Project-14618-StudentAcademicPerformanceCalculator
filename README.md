# Student Academic Performance Calculator
CSC-342 project: an MLP regression model predicting final grade G3 (0-20).

**Live app:** (add after deployment)

## Problem and objectives
Identify students who may need support early, predict G3 without earlier grades, and serve predictions in a web app.

## Dataset
[UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance), Portuguese subset. See `dataset/dataset_information.txt`.

## Preprocessing
G1 and G2 excluded; median / most-frequent imputation; standard scaling; one-hot encoding; 70/15/15 split (seed 42); fitted on training data only. Split sizes: {'train': 454, 'validation': 97, 'test': 98}

## Models and training
Baseline 64-32-1; improved 64-Dropout(0.3)-32-1 with early stopping (patience 12) and checkpointing. Adam 0.001, MSE loss, MAE metric, batch 32, up to 100 epochs.
Selected by validation loss: **improved**.

## Results and comparison
```
Model,Epochs,Time (s),Train loss,Val loss,Test MAE,Test MSE,Test RMSE
baseline,100,18.2678,0.3796,9.2767,2.9246,13.5842,3.6857
improved,25,7.5261,6.4087,7.5672,2.3016,9.4275,3.0704

```
Selected model test metrics (MAE, MSE, RMSE):
```
{
  "MAE": 2.3016269207000732,
  "MSE": 9.427525520324707,
  "RMSE": 3.0704275793974865,
  "mean_baseline": {
    "MAE": 2.59318529173784,
    "MSE": 12.410572152554472,
    "RMSE": 3.522864197290959
  }
}
```

## Technologies
Python 3.13, TensorFlow/Keras, scikit-learn, pandas, NumPy, Matplotlib, Seaborn, Streamlit.

## Structure
`src/` code, `models/` artifacts, `results/` figures, `dataset/`, `notebooks/`, `app.py`, `config.py`.

## Run locally
```
pip install -r requirements.txt
python -m src.train
python -m src.evaluate
streamlit run app.py
```

## Deploy
On https://share.streamlit.io choose this repository, branch `main`, file `app.py`, Python 3.13.

## Limitations
Small two-school dataset, possible bias, self-reported fields, uncertain predictions. Not for high-stakes decisions.

## References
- Cortez, P. and Silva, A. (2008). Using data mining to predict secondary school student performance.
- TensorFlow, scikit-learn and Streamlit documentation.
