import pandas as pd
import streamlit as st

from model import DATASETS, train

st.set_page_config(page_title="MultiCare AI · Model lab", page_icon="🔬")
labels = dict(
    BloodPressure="Blood pressure", SkinThickness="Skin thickness",
    DiabetesPedigreeFunction="Diabetes pedigree function", cp="Chest pain code",
    trestbps="Resting blood pressure", chol="Cholesterol", fbs="Fasting sugar flag",
    restecg="Resting ECG code", thalach="Maximum heart rate", exang="Exercise angina flag",
    oldpeak="ST depression", slope="ST slope code", ca="Vessel code", thal="Thal code",
    bp="Blood pressure", sg="Specific gravity", al="Albumin grade", su="Sugar grade",
    rbc="Red blood cells", pc="Pus cells", pcc="Pus cell clumps", ba="Bacteria",
    bgr="Random blood glucose", bu="Blood urea", sc="Serum creatinine", sod="Sodium",
    pot="Potassium", hemo="Haemoglobin", pcv="Packed cell volume", wc="White cell count",
    rc="Red cell count", htn="Hypertension", dm="Diabetes mellitus",
    cad="Coronary artery disease", appet="Appetite", pe="Pedal edema", ane="Anemia",
    sex="Sex code",
)

st.caption("MULTICARE AI   /   MACHINE LEARNING LAB")
st.title("Explore a prediction")
st.write("Choose a dataset and change a sample to see how the classifier responds.")
st.info("For learning only. Use sample or fictional data. Never use these results for medical decisions.")
name = st.radio("Dataset", list(DATASETS), horizontal=True)
if not name:
    st.stop()
model, train_x, test_x, test_y, cats, matrix = st.cache_resource(train)(name)
tn, fp, fn, tp = matrix.ravel()
lab, report = st.tabs(["Experiment", "Model performance"])
with report:
    st.subheader(f"{name} · {len(test_x)} held-out records")
    a, b, c = st.columns(3)
    a.metric("Accuracy", f"{(tp+tn)/matrix.sum():.1%}")
    b.metric("Recall · class 1", f"{tp/(tp+fn):.1%}")
    c.metric("Precision · class 1", f"{tp/(tp+fp):.1%}")
    st.markdown(f"| Recorded | Predicted 0 | Predicted 1 |\n|---|---:|---:|\n| 0 | {tn} | {fp} |\n| 1 | {fn} | {tp} |")
    st.write(f"A random forest trained on {len(train_x)} records. The table counts correct and "
             "incorrect predictions on a single stratified 20% split. Results may change on other datasets.")
    st.caption("Missing numbers use training medians. Missing categories use the most frequent "
               "training value. No independent clinical validation.")
with lab:
    samples = test_x.dropna()
    choice = st.selectbox("Starting point", range(len(samples)),
                          format_func=lambda i: f"Sample {i+1:02d}", key=name)
    row = samples.iloc[choice]
    st.caption("Values use the original CSV scales and codes. Numeric limits reflect the dataset.")
    with st.container(border=True):
        columns = st.columns(2)
        values = {}
        for i, key in enumerate(train_x):
            label = labels.get(key, key if key[0].isupper() else key.title())
            widget = columns[i % 2]
            options = pd.concat([train_x[key], test_x[key]]).dropna()
            uid = f"{name}-{choice}-{key}"
            if key in cats:
                items = sorted(options.unique().tolist())
                values[key] = widget.selectbox(label, items, items.index(row[key]), key=uid)
            else:
                cast = int if (options % 1 == 0).all() else float
                values[key] = widget.number_input(
                    label, cast(options.min()), cast(options.max()), cast(row[key]),
                    format="%d" if cast is int else "%.3f" if key == "DiabetesPedigreeFunction" else "%.2f",
                    step=1 if cast is int else 0.001 if key == "DiabetesPedigreeFunction" else 0.1,
                    key=uid,
                )
    if any(v is None for v in values.values()):
        st.warning("Complete every field to run the classifier.")
        st.stop()
    if st.button("Run prediction", type="primary", use_container_width=True):
        prediction = model.predict(pd.DataFrame([values]))[0]
        st.subheader(f"Predicted class · {prediction}")
        if all(values[k] == row[k] for k in values):
            st.write(f"Recorded class for this sample · {test_y.loc[row.name]}")
        else:
            st.caption("Edited sample · no recorded class for this scenario.")
        st.caption({"Diabetes": "Class 1 = Outcome 1 · Class 0 = Outcome 0",
                    "Heart disease": "Classes correspond to the CSV target codes 1 and 0.",
                    "Kidney disease": "Class 1 = ckd · Class 0 = notckd"}[name])
