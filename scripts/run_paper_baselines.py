"""Deney 0a: Referans makaledeki klasik makine öğrenmesi modelleri (Tablo 2).

Kullanım:
    python scripts/run_paper_baselines.py

Makaledeki gibi: 40 MFCC ortalaması, rastgele %80/%20 bölme, DT / MLP / KNN / RF / SVM.
Makale hiperparametreleri rastgele arama ile seçtiğini söylüyor ama değerlerini vermiyor.
Biz küçük bir ızgara araması (grid search) yapıyoruz. Arama, YALNIZCA eğitim kümesi
üzerinde 5 katlı çapraz doğrulama ile yapılıyor; test kümesine en sonda bir kez bakılıyor.

Her model 5 farklı tohumla (farklı bölme) çalıştırılır; sonuç ortalama ± standart sapma.

Çıktı: results/metrics/paper_baselines.csv
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from voicemood.config import METRICS_DIR, PROCESSED_DIR
from voicemood.splits import random_split
from voicemood.torch_data import Standardizer, encode_labels
from voicemood.train import compute_metrics

SEEDS = [42, 43, 44, 45, 46]

MODELS = {
    "DT": (DecisionTreeClassifier, {"max_depth": [None, 20, 40]}),
    "MLP": (MLPClassifier, {"hidden_layer_sizes": [(256,), (256, 128)], "max_iter": [500]}),
    "KNN": (KNeighborsClassifier, {"n_neighbors": [1, 3, 5, 9], "weights": ["distance"]}),
    "RF": (RandomForestClassifier, {"n_estimators": [300], "max_features": ["sqrt", 0.3]}),
    "SVM": (SVC, {"C": [1, 10, 100], "gamma": ["scale", 0.01]}),
}


def main():
    df = pd.read_csv(PROCESSED_DIR / "paper_metadata.csv")
    X = np.load(PROCESSED_DIR / "paper_features.npz")["X"]
    y = encode_labels(df["emotion"])

    rows = []
    for seed in SEEDS:
        train_idx, test_idx = random_split(y, seed=seed)
        scaler = Standardizer().fit(X[train_idx])           # yalnızca eğitimden öğren
        X_train, X_test = scaler.transform(X[train_idx]), scaler.transform(X[test_idx])

        for name, (Model, grid) in MODELS.items():
            kwargs = {"random_state": seed} if "random_state" in Model().get_params() else {}
            search = GridSearchCV(Model(**kwargs), grid, cv=5, n_jobs=-1)
            search.fit(X_train, y[train_idx])
            metrics = compute_metrics(y[test_idx], search.predict(X_test))
            rows.append({"model": name, "seed": seed, **metrics, "params": str(search.best_params_)})
            print(f"seed {seed} | {name:4s} | doğruluk {metrics['accuracy']:.4f} | {search.best_params_}")

    results = pd.DataFrame(rows)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(METRICS_DIR / "paper_baselines.csv", index=False)

    summary = results.groupby("model")[["accuracy", "precision", "recall", "f1", "uar"]].agg(["mean", "std"])
    print("\n", summary.round(4).to_string())


if __name__ == "__main__":
    main()
