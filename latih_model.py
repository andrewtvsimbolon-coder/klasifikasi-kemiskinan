# Jalankan: python latih_model.py  (butuh pandas, scikit-learn)
import json, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

d = pd.read_csv("data_kemiskinan.csv", sep=";", decimal=",").dropna(how="all")
y = d["Klasifikasi Kemiskinan"].astype(int)
# P0 dibuang: label berkaitan langsung dengannya (kebocoran data)
X = d.iloc[:, 3:12].apply(lambda s: pd.to_numeric(s.astype(str).str.strip().str.replace(",", "."), errors="coerce"))
Xa, Xu, ya, yu = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
models = {
 "Regresi Logistik": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
 "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42),
 "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5))}
hasil = []
for n, m in models.items():
    p = m.fit(Xa, ya).predict(Xu)
    hasil.append([n] + [round(100*f(yu, p), 1) for f in (accuracy_score, precision_score, recall_score, f1_score)] + [confusion_matrix(yu, p).tolist()])
sc, lr = models["Regresi Logistik"]
info = dict(n=len(d), miskin=int(y.sum()), latih=len(ya), uji=len(yu), hasil=hasil, mean=sc.mean_.tolist(),
 sd=sc.scale_.tolist(), w=lr.coef_[0].tolist(), b=float(lr.intercept_[0]), median=X.median().tolist(),
 lo=X.min().tolist(), hi=X.max().tolist(), prov=d[y == 1]["Provinsi"].value_counts().head(8).to_dict())
json.dump(info, open("hasil.json", "w"))
for h in hasil: print(h)
