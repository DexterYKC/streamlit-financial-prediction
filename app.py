import json
import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Financial Inclusion", layout="centered")

model = joblib.load("model.pkl")
feat_json = Path("features.json")
if feat_json.exists():
    with open(feat_json, "r") as f:
        meta = json.load(f)
    ALL_NUM = meta.get("num", [])
    ALL_CAT = meta.get("cat", [])
else:
    ALL_NUM, ALL_CAT = [], []

NUM_EXPOSED = ["age_of_respondent", "household_size"]
CAT_EXPOSED = [
    "country",
    "location_type",
    "cellphone_access",
    "gender_of_respondent",
    "education_level",
    "job_type",
    "marital_status",
]


ALL_FEATURES = ALL_NUM + ALL_CAT
KEEP = set(NUM_EXPOSED + CAT_EXPOSED)
OTHER = [c for c in ALL_FEATURES if c not in KEEP]

defaults = {}
csv_path = Path("data/Financial_inclusion_dataset.csv")
if csv_path.exists():
    df = pd.read_csv(csv_path)
    for c in NUM_EXPOSED:
        if c in df.columns:
            defaults[c] = float(df[c].median(skipna=True)) if pd.api.types.is_numeric_dtype(df[c]) else 0.0
        else:
            defaults[c] = 0.0
    for c in CAT_EXPOSED:
        if c in df.columns:
            defaults[c] = str(df[c].mode(dropna=True)[0]) if not df[c].mode(dropna=True).empty else "Unknown"
        else:
            defaults[c] = "Unknown"
else:
    defaults = {
        "age_of_respondent": 30.0,
        "household_size": 4.0,
        "country": "Kenya",
        "location_type": "Rural",
        "cellphone_access": "Yes",
        "gender_of_respondent": "Female",
        "education_level": "Secondary",
        "job_type": "Self employed",
        "marital_status": "Married/Living together",
    }

st.title("Financial Inclusion — Prediction")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", min_value=0.0, max_value=120.0, value=float(defaults["age_of_respondent"]), step=1.0)
    hh  = st.number_input("Taille du mnage", min_value=1.0, max_value=20.0, value=float(defaults["household_size"]), step=1.0)

with col2:
    country         = st.selectbox("Pays", options=sorted(list(set([defaults["country"], "Kenya", "Rwanda", "Tanzania", "Uganda", "Burundi"]))), index=0)
    location_type   = st.selectbox("Lieu", options=["Urban", "Rural"], index=(0 if defaults["location_type"]=="Urban" else 1))
    cellphone       = st.selectbox("Access téléphone", options=["Yes", "No"], index=(0 if defaults["cellphone_access"]=="Yes" else 1))
    gender          = st.selectbox("Genre", options=["Female", "Male"], index=(0 if defaults["gender_of_respondent"]=="Female" else 1))

col3, col4 = st.columns(2)
with col3:
    edu = st.selectbox("Niveau d education",
                       options=["No formal education", "Primary", "Secondary", "Tertiary/University", "Vocational/Specialised training"],
                       index=2 if defaults["education_level"] not in ["No formal education","Primary"] else 1)
with col4:
    job = st.selectbox("Type d emploi",
                       options=["Self employed","Formally employed Government","Formally employed Private",
                                "Informally employed","Unemployed","Student","Remittance Dependent","Other income","Government Dependent"],
                       index=0)

marital = st.selectbox("Statut",
                       options=["Married/Living together","Single/Never Married","Widowed","Divorced/Seperated","Dont know"],
                       index=0)

with st.expander("Rempli par defauts"):
    st.caption("Les autres features non affichees sont remplies avec des valeurs par defaut et envoyees au modele.")
row = {f: None for f in ALL_FEATURES}

row.update({
    "age_of_respondent": age,
    "household_size": hh,
    "country": country,
    "location_type": location_type,
    "cellphone_access": cellphone,
    "gender_of_respondent": gender,
    "education_level": edu,
    "job_type": job,
    "marital_status": marital,
})
for c in OTHER:
    if c in ALL_NUM:
        row[c] = 0.0
    else:
        row[c] = "Unknown"

if st.button("Predict"):
    X = pd.DataFrame([row])
    proba = float(model.predict_proba(X)[0,1])
    pred = int(proba > 0.5)

    st.success(f"Probabilite d avoir un compte : **{proba:.2f}**")
    st.write(f"Resultat : {'Yes A un compte' if pred==1 else 'No Pas de compte'}")
