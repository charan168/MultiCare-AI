"""Compare classifiers by repeated training-fold accuracy with the original holdout sealed."""
import json
from pathlib import Path

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from model import split


def candidate(prep, kind, value):
    if kind in ("forest", "extra", "baseline"):
        cls = ExtraTreesClassifier if kind == "extra" else RandomForestClassifier
        estimator = cls(n_estimators=200, min_samples_leaf=value, random_state=42,
                        class_weight="balanced" if kind == "baseline" else None)
        return make_pipeline(prep, estimator)
    estimator = (LogisticRegression(C=value, max_iter=2000) if kind == "logistic"
                 else SVC(C=value))
    return make_pipeline(prep, StandardScaler(), estimator)


def compare(name, indicators=False):
    x, _, y, _, _, prep = split(name)
    if indicators:
        prep.set_params(numeric__add_indicator=True)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    results = []
    grid = {"logistic": [.01, .1, 1, 10], "rbf": [.1, 1, 3, 10],
                         "baseline": [7], "forest": [1, 3, 7], "extra": [1, 3, 7]}
    if indicators:
        grid = {k: [3, 7, 12] for k in ("baseline", "forest", "extra")}
    for kind, values in grid.items():
        for value in values:
            scores = cross_validate(candidate(prep, kind, value), x, y, cv=cv,
                                    scoring=["accuracy", "balanced_accuracy", "recall"],
                                    n_jobs=4, error_score="raise")
            row = dict(kind=kind, value=value, **{
                metric: round(float(scores["test_" + metric].mean()), 6)
                for metric in ("accuracy", "balanced_accuracy", "recall")})
            results.append(row)
            print(name, row, flush=True)
    return sorted(results, key=lambda r: (r["accuracy"], r["balanced_accuracy"]), reverse=True)


if __name__ == "__main__":
    report = {name: compare(name) for name in ("Diabetes", "Heart disease")}
    report["Diabetes with missing indicators"] = compare("Diabetes", indicators=True)
    Path("benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
