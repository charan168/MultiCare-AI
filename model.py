from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

DATASETS = {"Diabetes": "diabetes", "Heart disease": "heart", "Kidney disease": "kidney_disease"}
ZERO_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
CODES = "sex cp fbs restecg exang slope ca thal sg al su".split()


def load(name, audit=None):
    path = Path(__file__).parent / "dataset" / (DATASETS[name] + ".csv")
    frame = pd.read_csv(path).drop(columns=["id"], errors="ignore")
    raw = frame.copy()
    for key in frame.select_dtypes("object"):
        frame[key] = frame[key].str.strip().replace(["", "?"], np.nan)
        if key in ("pcv", "wc", "rc"):
            frame[key] = pd.to_numeric(frame[key], errors="raise")
    if name == "Diabetes":
        frame[ZERO_MISSING] = frame[ZERO_MISSING].replace(0, np.nan)
    if audit is not None:
        audit.update(rows=len(raw), duplicates=int(frame.duplicated().sum()),
                     missing=int(frame.isna().sum().sum()),
                     flagged=int((frame.isna() & raw.notna()).sum().sum()))
    if name == "Kidney disease":
        frame["classification"] = frame.classification.map({"ckd": 1, "notckd": 0})
    if set(frame.iloc[:, -1]) != {0, 1}:
        raise ValueError("Unexpected target labels")
    frame = frame.drop_duplicates().reset_index(drop=True)
    return frame.iloc[:, :-1], frame.iloc[:, -1]


def split(name):
    x, y = load(name)
    train_x, test_x, train_y, test_y = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42
    )
    cats = [k for k in x if x[k].dtype == object or k in CODES]
    numeric = [k for k in x if k not in cats]
    prep = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("category", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                   OneHotEncoder(handle_unknown="ignore")), cats),
    ])
    return train_x, test_x, train_y, test_y, cats, prep


def train(name, tune=False):
    train_x, test_x, train_y, test_y, cats, prep = split(name)
    model = make_pipeline(prep, RandomForestClassifier(
        n_estimators=200, min_samples_leaf=3, class_weight="balanced", random_state=42
    ))
    if tune:
        from sklearn.model_selection import GridSearchCV, StratifiedKFold
        search = GridSearchCV(model, {
            "randomforestclassifier__min_samples_leaf": [1, 3, 7],
            "randomforestclassifier__max_features": ["sqrt", 0.6],
        }, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="balanced_accuracy")
        search.fit(train_x, train_y)
        return search
    model.set_params(**settings()[name])
    if name == "Heart disease":
        # Repeated training-fold accuracy favored natural class frequencies.
        model.set_params(randomforestclassifier__class_weight=None,
                         randomforestclassifier__min_samples_leaf=7,
                         randomforestclassifier__max_features="sqrt")
    model.fit(train_x, train_y)
    matrix = confusion_matrix(test_y, model.predict(test_x), labels=[0, 1])
    return model, train_x, test_x, test_y, cats, matrix


def settings():
    import json
    report = Path(__file__).with_name("evaluation.json")
    return {k: v["selected"] for k, v in json.loads(report.read_text()).items()}
