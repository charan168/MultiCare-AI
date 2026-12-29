import json
from pathlib import Path
from model import DATASETS, load, train

report = {}
for name in DATASETS:
    audit = {}
    load(name, audit)
    search = train(name, tune=True)
    candidates = [
        dict(params=params, mean=round(float(mean), 6), std=round(float(std), 6))
        for params, mean, std in zip(*(search.cv_results_[key] for key in
                                     ("params", "mean_test_score", "std_test_score")))
    ]
    report[name] = dict(audit=audit, selected=search.best_params_, candidates=candidates)
    print(name, audit, search.best_params_, search.best_score_, flush=True)
Path("evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
