"""Generate the standalone GitHub Pages demo from the fitted pipelines."""
import json
from pathlib import Path
from shutil import copytree

from service import SLUGS, bundle


def export(slug):
    model, spec = bundle(slug)
    prep, forest = model.steps[0][1], model.steps[1][1]
    features = [[key] for key in prep.transformers_[0][2]]
    _, encoder, cats = prep.transformers_[1]
    if cats:
        for key, options in zip(cats, encoder.steps[-1][1].categories_):
            features.extend([key, option] for option in options.tolist())
    trees = []
    for estimator in forest.estimators_:
        t = estimator.tree_
        trees.append([
            [int(t.feature[i]), float(t.threshold[i]), int(t.children_left[i]),
             int(t.children_right[i])] if t.children_left[i] >= 0
            else [float(t.value[i, 0, 1])]
            for i in range(t.node_count)
        ])
    return dict(spec, features=features, trees=trees)


if __name__ == "__main__":
    out = Path("public")
    copytree("web", out / "web", dirs_exist_ok=True)
    html = Path("web/index.html").read_text().replace('data-mode="api"', 'data-mode="local"')
    (out / "index.html").write_text(html)
    for slug in SLUGS:
        data = export(slug)
        (out / f"{slug}.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
