import pandas as pd
import config

def load_data():
    if not config.DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {config.DATA_PATH}")
    df = pd.read_csv(config.DATA_PATH, sep=";")
    missing = set(config.FEATURES) | set(config.EXCLUDE) | {config.TARGET}
    missing -= set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df
