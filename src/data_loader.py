import os
import pandas as pd
from ucimlrepo import fetch_ucirepo


def load_and_save_raw():
    os.makedirs("data/raw", exist_ok=True)
    heart_disease = fetch_ucirepo(id=45)
    df = pd.concat([heart_disease.data.features, heart_disease.data.targets], axis=1)
    df.to_csv("data/raw/cleveland_raw.csv", index=False)
    return df
