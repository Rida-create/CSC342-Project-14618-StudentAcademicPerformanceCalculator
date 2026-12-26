from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import config
from src.data_loader import load_data

def get_splits():
    df = load_data().drop_duplicates()
    X, y = df[list(config.FEATURES)], df[config.TARGET]
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=config.VAL_SIZE + config.TEST_SIZE, random_state=config.SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=config.SEED)
    return X_train, X_val, X_test, y_train, y_val, y_test

def build_preprocessor(X):
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                   sparse_output=False))]), cat),
    ])
