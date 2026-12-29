# MultiCare AI · Random Forest prediction lab

[**Open the interactive demo**](https://charan168.github.io/MultiCare-AI/) · [Flask web app](https://multicare-ai-charan168.onrender.com/) · [Compare models](https://charan168.github.io/MultiCare-AI/#compare) · [CI and deployment](https://github.com/charan168/MultiCare-AI/actions)

Explore three Random Forest classifiers using diabetes, heart disease and kidney disease records. Pick a sample, run a prediction, change a field and compare. The browser demo performs inference locally. Flask serves the same interface with a JSON API. Streamlit provides a second interface for exploring the full set of complete test records.

**Educational use only.** Use fictional inputs. These models lack independent clinical validation. Scores are uncalibrated class 1 estimates and cannot diagnose or rule out disease.

![Diabetes prediction with a distribution of scores from 200 trees](docs/screenshots/forest.png)

## A two-minute demo

1. Open **Prediction lab**, select **Diabetes** and run Sample 01. The chart groups 200 trees by their class 1 scores. A bar on the left counts trees assigning a low score.
2. Change glucose from 68 to 160 and run again. Look at how the distribution moves. This is a sensitivity experiment on one fictional edit. It does not establish cause and effect. Reset to restore the recorded sample.
3. Open **Compare models** and select the heart survey. Switch between the default and balanced cutoffs. Watch the bottom row of each confusion matrix. It shows how many positive answers the classifier missed and found.
4. Explain the baseline. On these survey responses, predicting negative every time gives 93.71% accuracy and zero recall. Which errors matter depends on the use case.

![Random Forest and gradient boosting on the same 2024 survey records](docs/screenshots/comparison.png)

## Engineering decisions

| Question | Implementation |
|---|---|
| Why Random Forest? | Trees can learn nonlinear splits and interactions in mixed tabular data. Training on bootstrap samples with random feature subsets makes the trees less alike. Averaging reduces sensitivity to any one tree. |
| How is a class chosen? | Each tree returns a fraction of class 1 training weight at the reached leaf. The lab averages 200 scores and returns class 1 above 0.5. The histogram shows disagreement, not a confidence interval. |
| How is leakage controlled? | The split precedes fitting. Within cross-validation, each training fold learns its own medians, modes and category mappings. |
| How do both apps agree? | [Flask](api.py) calls the scikit-learn pipeline. The [exporter](export.py) writes feature mappings and tree nodes for [JavaScript](web/forest.mjs). [Parity tests](test_api.py) check the class, score and histogram on 30 complete examples. |
| What would improve confidence? | Freeze the model and test it on an independent cohort with matching features and labels. Measure subgroup errors and calibration before considering any real-world use. |

The screenshots use a local macOS build. To refresh them with Chrome installed, install Playwright in the development environment, run `python export.py`, then `python docs/screenshots.py`. That script also checks both thresholds and the mobile layout.

## Prediction lab results

The table records the macOS run. The deployed Linux service refits the same seeded pipeline and classified one additional diabetes positive correctly (114/154 correct, 74.0% accuracy, 60.9% precision, 72.2% recall, 25 false positives and 15 false negatives). Platform differences can affect fitted trees. Check the running model’s matrix for the exact results in each environment.

| Dataset | Train / test | CV balanced accuracy | Test accuracy | Precision | Recall | FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| Diabetes | 614 / 154 | 76.7% | 73.4% | 60.3% | 70.4% | 25 / 16 |
| Heart disease | 241 / 61 | 84.9% | 78.7% | 76.3% | 87.9% | 9 / 4 |
| Kidney disease | 320 / 80 | 98.7% | 100% | 100% | 100% | 0 / 0 |

### Accuracy experiments

Run `python benchmark.py` to reproduce the [training-fold comparison](benchmark.json). Each candidate uses the same three repetitions of five stratified folds, fitting preprocessing separately inside each fold. The table above uses repeated CV for heart disease and the original five-fold search for diabetes and kidney disease. The existing 20% test records have been reviewed across revisions, so these comparisons need confirmation on independent data.

- **Heart disease.** Removing class weights increased mean validation accuracy from 83.6% to 85.2%. On the reused test split, correct predictions increased from 47 to 48 out of 61. One fewer positive was missed. This small difference may reflect sampling variation.
- **Diabetes.** Logistic regression led on mean validation accuracy (78.4%) but recall fell from 72.4% to 57.8%. It correctly classified only 109 of 154 test records and missed 27 positives. Nine additional configurations with missing-value indicators failed to improve validation accuracy over the existing forest. The deployed model stays unchanged.
- **Kidney disease.** The result covers just 80 examples. No changes were made to this model.

In the benchmark, baseline means class-balanced Random Forest, forest means unweighted Random Forest, extra means Extra Trees, and rbf means a radial-basis SVM. Value is minimum leaf size for trees and C for logistic regression and SVM. The benchmark records model comparisons without automatically promoting a winner.

### Reproduce the experiment

1. Start with the three CSVs in `dataset/`. Trim whitespace, normalize missing tokens, remove the kidney ID and map ckd to 1 and notckd to 0. Preserve diabetes Outcome and heart target codes. Verify code meanings, units, provenance and licenses before reuse.
2. Treat zero glucose, blood pressure, skin thickness, insulin and BMI as missing in the diabetes dataset. This flags 652 entries. Kidney cleanup recognizes 3 additional missing entries, bringing its total to 1,012. Remove one duplicate heart record. These are counts of edits, not an estimate of noise reduction.
3. Split 80/20 with stratification and seed 42. Fit numeric median imputation, categorical mode imputation and one-hot encoding inside each training fold. Compare three minimum leaf sizes and two feature sampling settings for 200 balanced trees. Select by mean balanced accuracy over five stratified training folds. CV scores reflect model selection.
4. Run `python evaluate.py` to regenerate the [original balanced-forest audit and search results](evaluation.json). Restart services and run tests after changes. The heart configuration in `model.py` overrides the original search following the accuracy experiment. Each service fits the selected configuration from the CSVs on first use. Historical notebooks and pickle files are unused.

## Larger datasets and out-of-year evaluation

[Interactive comparison](https://charan168.github.io/MultiCare-AI/web/study.html) · [Metrics and confusion matrices](web/survey.json)

We used the CDC Behavioral Risk Factor Surveillance System public-use ASCII files from [2023](https://www.cdc.gov/brfss/annual_data/annual_2023.html) (433,323 responses) and [2024](https://www.cdc.gov/brfss/annual_data/annual_2024.html) (457,670 responses). These records support a separate survey experiment. The lab uses different features and labels, so the survey results cannot substitute for the lab’s accuracy.

The [comparison view](https://charan168.github.io/MultiCare-AI/#compare) evaluates a separate 100-tree Random Forest (depth capped at 10, minimum 30 records per leaf) and histogram gradient boosting on identical respondents. It displays aggregate results only. The lab’s three 200-tree classifiers are unchanged.

**Random Forest at the validation-selected balanced cutoff**

| Survey outcome | Accuracy | Precision | Recall | Balanced accuracy |
|---|---:|---:|---:|---:|
| Diabetes | 69.25% | 29.80% | 78.56% | 73.09% |
| Angina or coronary heart disease | 71.42% | 15.80% | 81.82% | 76.27% |

For the heart survey the forest found 23,328 positives, 1,071 more than boosting. It also flagged 17,344 more negative responses incorrectly. The higher recall comes at a measurable cost.

**Gradient boosting**

| 2024 survey target | Test records | Always negative | Default accuracy | Default recall | Balanced cutoff accuracy | Balanced cutoff recall |
|---|---:|---:|---:|---:|---:|---:|
| Diabetes | 441,934 | 85.11% | 85.67% | 12.91% | 70.03% | 78.25% |
| Angina or coronary heart disease | 453,092 | 93.71% | 93.74% | 1.94% | 75.01% | 78.06% |

**Why the lab models stayed in place.** At the default cutoff, the heart classifier caught just 553 of 28,511 positive responses. Predicting negative for everyone already exceeds 90% accuracy. The balanced cutoff caught 22,257 positives but incorrectly flagged 106,955 negatives. Neither survey experiment demonstrates reliable 90% performance on the original tasks.

- **Labels.** Keep explicit yes/no answers about diabetes (DIABETE4 codes 1 and 3) and angina or coronary heart disease (CVDCRHD4 codes 1 and 2). Exclude other answers for each respective target, including gestational-only and borderline responses for diabetes.
- **Inputs.** Use 19 shared demographic, activity, health and disability variables. Omit both targets, diagnosis age, disease-specific treatments and heart attack history. Map unknown and refused answers to missing. Histogram gradient boosting handles missing values directly.
- **Selection.** Split eligible 2023 responses 80/20 with stratification. Compare 7 and 31 leaves by validation ROC AUC. Compare the default 0.5 cutoff with the cutoff maximizing balanced accuracy on 2023 validation responses. Keep the entire eligible 2024 cohort separate until testing.
- **Limits.** The survey is cross-sectional. Some inputs may reflect consequences of existing illness. These are unweighted sample comparisons of self-reported answers, without patient linkage or independent clinical confirmation. They do not measure future disease risk or population prevalence.
- **Reproduction.** Run `python survey.py` in the project environment. It downloads both CDC archives to `~/.cache/multicare` (override with BRFSS_CACHE) and writes only aggregate metrics to `web/survey.json`. Run `python -m unittest test_survey` to check the results. CI uses the committed report and does not download raw survey data.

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

The response includes prediction (0 or 1), score and bins (ten counts totaling 200). GET `/health` checks process availability. GET `/metrics` reports per-process request count, errors and cumulative prediction latency in milliseconds. Counters reset on restart. Application logs record status and duration without submitted values. Avoid sending patient information. The demo API has no authentication or rate limiting.

## Deployment

- GitHub Actions runs tests, builds Docker, checks an HTTP prediction and publishes the browser version from main. The static site does not send API requests or collect prediction metrics. Run `python export.py` then `python -m http.server 8080 -d public` to preview it.
- To serve the full Flask app, run `docker build -t multicare .` and `docker run --rm -p 8000:8000 multicare`. The image accepts PORT and includes a health check.
- [Deploy the Flask service on Render](https://dashboard.render.com/blueprint/new?repo=https://github.com/charan168/MultiCare-AI) using the included Docker blueprint. Verify /health and a sample prediction after provisioning.
