# MultiCare AI

[**Open the interactive demo**](https://charan168.github.io/MultiCare-AI/) · [Flask web app](https://multicare-ai-charan168.onrender.com/) · [Validation results](evaluation.json) · [CI and deployment](https://github.com/charan168/MultiCare-AI/actions)

Explore three Random Forest classifiers using diabetes, heart disease and kidney disease records. Pick a sample, run a prediction, change a field and compare. The browser demo performs inference locally. Flask serves the same interface with a JSON API. Streamlit provides a second interface for exploring the full set of complete test records.

**Educational use only.** Use fictional inputs. These models lack independent clinical validation. Scores are uncalibrated class 1 estimates and cannot diagnose or rule out disease.

## Results

The table records the macOS run. The deployed Linux service refits the same seeded pipeline and classified one additional diabetes positive correctly (114/154 correct, 74.0% accuracy, 60.9% precision, 72.2% recall, 25 false positives and 15 false negatives). Heart and kidney confusion matrices matched. Check the running model’s matrix for the exact results in each environment.

| Dataset | Train / test | CV balanced accuracy | Test accuracy | Precision | Recall | FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| Diabetes | 614 / 154 | 76.7% | 73.4% | 60.3% | 70.4% | 25 / 16 |
| Heart disease | 241 / 61 | 83.7% | 77.0% | 75.7% | 84.8% | 9 / 5 |
| Kidney disease | 320 / 80 | 98.7% | 100% | 100% | 100% | 0 / 0 |

The earlier fixed configuration scored 75.3%, 78.7% and 98.8% on the same test records. Tuning reduced accuracy on the first two datasets. For diabetes it also caught one additional positive and produced four more false positives. The kidney result covers just 80 examples. None of these figures establish performance on new populations.

### Reproduce the experiment

1. Start with the three CSVs in `dataset/`. Trim whitespace, normalize missing tokens, remove the kidney ID and map ckd to 1 and notckd to 0. Preserve diabetes Outcome and heart target codes. Verify code meanings, units, provenance and licenses before reuse.
2. Treat zero glucose, blood pressure, skin thickness, insulin and BMI as missing in the diabetes dataset. This flags 652 entries. Kidney cleanup recognizes 3 additional missing entries, bringing its total to 1,012. Remove one duplicate heart record. These are counts of edits, not an estimate of noise reduction.
3. Split 80/20 with stratification and seed 42. Fit numeric median imputation, categorical mode imputation and one-hot encoding inside each training fold. Compare three minimum leaf sizes and two feature sampling settings for 200 balanced trees. Select by mean balanced accuracy over five stratified training folds. CV scores reflect model selection.
4. Run `python evaluate.py` to regenerate the [audit and search results](evaluation.json). Restart services and run tests after changes. Each service fits the selected configuration from the CSVs on first use. Historical notebooks and pickle files are unused.

## Run locally

Use Python 3.13 and Node.js 22 for the browser parity test.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest
gunicorn --threads 4 --bind 127.0.0.1:8000 api:app
```

Open http://localhost:8000. On Windows use `.venv\\Scripts\\Activate.ps1` and `python -m flask --app api run --port 8000` for development.

For the Streamlit interface, run `MULTICARE_API=http://127.0.0.1:8000 python -m streamlit run app.py` in another activated terminal. Omit MULTICARE_API for local inference.

## Prediction API

GET `/api/v1/{slug}` returns field names, bounds, category options, samples and a confusion matrix. Replace the slug with diabetes, heart or kidney_disease. POST a complete sample as JSON. Missing or extra fields, invalid categories and out-of-range values return 422. Limits reflect the datasets.

```sh
curl -sS http://localhost:8000/api/v1/diabetes/predict \
  -H 'Content-Type: application/json' \
  -d '{"Pregnancies":2,"Glucose":112,"BloodPressure":72,"SkinThickness":28,"Insulin":88,"BMI":29.1,"DiabetesPedigreeFunction":0.45,"Age":36}'
```

The response includes prediction (0 or 1) and score. GET `/health` checks process availability. GET `/metrics` reports per-process request count, errors and cumulative prediction latency in milliseconds. Counters reset on restart. Application logs record status and duration without submitted values. Avoid sending patient information. The demo API has no authentication or rate limiting.

## Deployment

- GitHub Actions runs tests, builds Docker, checks an HTTP prediction and publishes the browser version from main. The static site does not send API requests or collect prediction metrics. Run `python export.py` then `python -m http.server 8080 -d public` to preview it.
- To serve the full Flask app, run `docker build -t multicare .` and `docker run --rm -p 8000:8000 multicare`. The image accepts PORT and includes a health check.
- [Deploy the Flask service on Render](https://dashboard.render.com/blueprint/new?repo=https://github.com/charan168/MultiCare-AI) using the included Docker blueprint. Verify /health and a sample prediction after provisioning.
