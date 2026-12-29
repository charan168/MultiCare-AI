# MultiCare AI

Explore how a random forest classifies records from three disease datasets. Choose a complete held-out example, run the model, then change one feature and compare predictions. The **Model performance** tab shows errors as well as correct classifications.

**Educational experiment only.** Use fictional inputs. The models have no independent clinical validation. A class label cannot establish a diagnosis or rule out illness.

## Run locally

Use Python 3.13 from the repository root.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest
python -m streamlit run app.py
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell.

## Evaluation

One stratified 80/20 split with seed 42, after removing exact duplicates. Recall and precision refer to class 1.

| Dataset | Train | Test | Accuracy | Recall | Precision | False positives | False negatives |
|---|---:|---:|---:|---:|---:|---:|---:|
| Diabetes | 614 | 154 | 75.3% | 68.5% | 63.8% | 21 | 17 |
| Heart disease | 241 | 61 | 78.7% | 84.8% | 77.8% | 8 | 5 |
| Kidney disease | 320 | 80 | 98.8% | 98.0% | 100% | 0 | 1 |

These figures describe the bundled CSVs only. Small samples, missing data and differences in how records were collected limit generalization. For example, zero false positives among 30 kidney negatives leaves substantial uncertainty. The app offers only complete examples for editing, while evaluation includes incomplete rows.

## How it works

- `model.py` reads the CSVs, trims whitespace, drops the kidney ID and maps ckd to 1 and notckd to 0. Diabetes and heart preserve Outcome and target codes. Verify original data dictionaries before interpreting numeric codes or units.
- Diabetes zeros in glucose, blood pressure, skin thickness, insulin and BMI are treated as missing. Training rows supply numeric medians and categorical modes. Categories are one-hot encoded.
- Each dataset gets a cached 200-tree classifier with balanced class weights. The original notebooks and pickle files remain historical artifacts. The app does not load them.
- `test_app.py` checks splits, predictions, label handling and Streamlit interaction. Verify dataset provenance and redistribution rights before republishing the data.
