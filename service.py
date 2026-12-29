from functools import lru_cache
from math import isfinite

import pandas as pd

from labels import labels
from model import DATASETS, train

SLUGS = {slug: name for name, slug in DATASETS.items()}


@lru_cache(maxsize=3)
def bundle(slug):
    name = SLUGS[slug]
    model, x, test, y, cats, matrix = train(name)
    fields = {}
    for key, series in pd.concat([x, test]).items():
        values = series.dropna()
        field = {"label": labels.get(key, key if key[0].isupper() else key.title())}
        if key in cats:
            field["options"] = sorted(values.unique().tolist())
        else:
            field.update(min=float(values.min()), max=float(values.max()),
                         integer=bool((values % 1 == 0).all()))
        fields[key] = field
    examples = test.dropna().head(10)
    return model, dict(name=name, fields=fields, matrix=matrix.tolist(),
                       samples=examples.to_dict("records"), actual=y.loc[examples.index].tolist())


def classify(slug, data):
    model, spec = bundle(slug)
    fields = spec["fields"]
    if not isinstance(data, dict) or data.keys() != fields.keys():
        raise ValueError("Supply exactly the fields listed in the model schema.")
    for key, rule in fields.items():
        value = data[key]
        numeric = type(value) in (int, float) and abs(value) < 1e20 and isfinite(value)
        if "options" in rule:
            valid = (numeric or isinstance(value, str)) and value in rule["options"]
        else:
            valid = (numeric and rule["min"] <= value <= rule["max"]
                     and (not rule["integer"] or value % 1 == 0))
        if not valid:
            raise ValueError(f"Invalid field: {key}")
    score = float(model.predict_proba(pd.DataFrame([data], columns=list(fields)))[0, 1])
    features = model[0].transform(pd.DataFrame([data], columns=list(fields)))
    bins = [0] * 10
    for tree in model[-1].estimators_:
        value = tree.predict_proba(features)[0, 1]
        bins[min(9, int(value * 10))] += 1
    return dict(prediction=int(score > 0.5), score=score, bins=bins)
