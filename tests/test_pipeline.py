import pandas as pd
from pipeline import COLUMNS, FEATURES, make_preprocessor

def test_schema():
    assert len(FEATURES)==13
    assert COLUMNS[-1]=='target'

def test_preprocessor():
    sample = pd.DataFrame([{c:1.0 for c in FEATURES},{c:2.0 for c in FEATURES}])
    transformed = make_preprocessor().fit_transform(sample)
    assert transformed.shape[0]==2
