"""Run from the repository root with python survey.py. Raw data stays in the cache."""
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

CACHE = Path(os.getenv("BRFSS_CACHE", Path.home() / ".cache" / "multicare"))
# One-based ASCII positions from CDC SASOUT23_LLCP and SASOUT24_LLCP.
BINARY = dict(SEXVAR=88, EXERANY2=113, CVDSTRK3=140, ASTHMA3=141, CHCCOPD3=145,
              CHCKDNY2=147, HAVARTH4=148, DEAF=215, BLIND=216, DECIDE=217, DIFFWALK=218)
TARGETS = dict(DIABETE4=149, CVDCRHD4=139)
LAYOUT = {2023: (433323, 2065, 2082, 2091), 2024: (457670, 1977, 1994, 2019)}


def load(year):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{year}.zip"
    if not path.exists():
        url = f"https://www.cdc.gov/brfss/annual_data/{year}/files/LLCP{year}ASC.zip"
        with requests.get(url, timeout=120) as r:
            r.raise_for_status()
            path.write_bytes(r.content)
    count, age, bmi, smoking = LAYOUT[year]
    with ZipFile(path) as archive, archive.open(archive.namelist()[0]) as source:
        rows = np.empty((count, 227), dtype="S1")
        for n, line in enumerate(source, 1):
            if len(line.rstrip(b"\r\n")) < smoking:
                raise ValueError("Short survey record")
            rows[n-1] = np.frombuffer(line[:220] + line[age-1:age+1] + line[bmi-1:bmi+3]
                                      + line[smoking-1:smoking], dtype="S1")
        if n != count:
            raise ValueError("Unexpected CDC release size")

    age, bmi, smoking = 221, 223, 227

    def field(start, width=1):
        data = rows[:, start-1:start-1+width].copy().view(f"S{width}").ravel()
        return pd.to_numeric(pd.Series(data), errors="coerce")

    frame = pd.DataFrame({k: field(v) for k, v in BINARY.items()})
    frame = frame.where(frame.isin([1, 2]))
    for k, pos, maximum in [("GENHLTH", 101, 5), ("EDUCA", 187, 6), ("_SMOKER3", smoking, 4),
                            ("_AGEG5YR", age, 13), ("INCOME3", 204, 11)]:
        s = field(pos, 2 if maximum > 9 else 1)
        frame[k] = s.where(s.between(1, maximum))
    for key, pos in [("PHYSHLTH", 102), ("MENTHLTH", 104)]:
        s = field(pos, 2).replace(88, 0)
        frame[key] = s.where(s.between(0, 30))
    frame["_BMI5"] = field(bmi, 4) / 100
    return frame, {key: field(pos) for key, pos in TARGETS.items()}


def metrics(y, score, cutoff):
    tn, fp, fn, tp = map(int, confusion_matrix(y, score >= cutoff, labels=[0, 1]).ravel())
    return dict(threshold=float(cutoff), accuracy=(tp+tn)/len(y), recall=tp/(tp+fn),
                specificity=tn/(tn+fp), precision=tp/max(1, tp+fp),
                balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,
                matrix=[[tn, fp], [fn, tp]])


def evaluate(train, test, target):
    def eligible(data):
        x, labels = data
        y = labels[target]
        keep = y.isin([1, 3] if target == "DIABETE4" else [1, 2])
        return x[keep], (y[keep] == 1).astype(int)

    x, y = eligible(train)
    xt, yt = eligible(test)
    a, b, c, d = train_test_split(x, y, test_size=.2, stratify=y, random_state=42)
    candidates = []
    for leaves in (7, 31):
        model = HistGradientBoostingClassifier(max_leaf_nodes=leaves, random_state=42,
                                               max_iter=150, early_stopping=True).fit(a, c)
        score = model.predict_proba(b)[:, 1]
        fpr, tpr, thresholds = roc_curve(d, score)
        candidates.append((roc_auc_score(d, score), leaves, thresholds[np.argmax(tpr-fpr)], model))
    auc, leaves, threshold, model = max(candidates, key=lambda item: item[0])
    scores = model.predict_proba(xt)[:, 1]
    # Compare the two estimators on identical rows and thresholds selected
    # by the same validation criterion. Never tune on the later year.
    forest = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=30,
                                    random_state=42, n_jobs=3).fit(a, c)
    validation = forest.predict_proba(b)[:, 1]
    fpr, tpr, cutoffs = roc_curve(d, validation)
    cutoff = cutoffs[np.argmax(tpr - fpr)]
    predictions = forest.predict_proba(xt)[:, 1]
    rf = dict(default=metrics(yt, predictions, .5), balanced=metrics(yt, predictions, cutoff),
              validation_auc=float(roc_auc_score(d, validation)),
              test_auc=float(roc_auc_score(yt, predictions)))
    return dict(forest=rf, fit=len(a), validation=len(b), test=len(yt), positives=int(yt.sum()),
                leaves=leaves, validation_auc=float(auc), test_auc=float(roc_auc_score(yt, scores)),
                always_negative=float(1-yt.mean()), default=metrics(yt, scores, .5),
                balanced=metrics(yt, scores, threshold))


if __name__ == "__main__":
    train, test = load(2023), load(2024)
    results = {target: evaluate(train, test, target) for target in TARGETS}
    Path("web/survey.json").write_text(json.dumps(results, indent=2) + "\n")
