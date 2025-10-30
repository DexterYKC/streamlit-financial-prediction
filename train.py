import json, joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("data/Financial_inclusion_dataset.csv").drop_duplicates()
df = df.dropna(subset=["bank_account"])

y = df["bank_account"].map({"Yes":1, "No":0}).astype(int)

KEEP = [
    "age_of_respondent","household_size",
    "country","location_type","cellphone_access","gender_of_respondent",
    "education_level","job_type","marital_status"
]

X = df[KEEP].copy()

cat = X.select_dtypes(include="object").columns.tolist()
num = [c for c in KEEP if c not in cat]

for c in num:
    X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0)
for c in cat:
    X[c] = X[c].fillna("Unknown").astype(str)

pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ("num", "passthrough", num)
])

model = Pipeline([
    ("pre", pre),
    ("clf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))
])

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model.fit(X_tr, y_tr)
pred = model.predict(X_te)
print("ACC:", round(accuracy_score(y_te, pred), 3))

joblib.dump(model, "model.pkl")
with open("features.json","w") as f:
    json.dump({"num": num, "cat": cat}, f)
