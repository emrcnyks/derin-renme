"""Ödev 2: Diyabet tahmininde beş değişikliğin DNN başarısına etkisi.

diabetes_prediction_dataset.csv bu dosyayla aynı klasörde olmalıdır:
https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset
Her ayar üç farklı seed ile eğitilir, tablo ortalama ve standart sapmayı verir.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

KLASOR = Path(__file__).parent
BOLME_SEED = 6
SEEDLER = (6, 7, 8)
EPOCH, BATCH = 10, 64
METRIKLER = ["Precision", "Recall", "Specificity", "F1", "AUC"]


def veri_oku(drop_first=True):
    df = pd.read_csv(KLASOR / "diabetes_prediction_dataset.csv")
    df = pd.get_dummies(df, columns=["gender", "smoking_history"], drop_first=drop_first)
    X = df.drop(columns="diabetes").to_numpy("float32")
    return X, df["diabetes"].to_numpy("int32")


def model_kur(giris, cikis, kayip):
    model = keras.Sequential([
        layers.Input((giris,)),
        layers.Dense(128, activation="relu"), layers.Dropout(0.2),
        layers.Dense(64, activation="relu"), layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(2 if cikis == "softmax" else 1, activation=cikis),
    ])
    model.compile(optimizer="adam", loss=kayip)
    return model


def egit_ve_tahmin(X_egitim, y_egitim, X_test, seed, olcekle=True, cikis="sigmoid",
                   kayip="binary_crossentropy"):
    if olcekle:  # Ölçekleyici yalnızca eğitim verisini görür.
        olcekleyici = StandardScaler().fit(X_egitim)
        X_egitim, X_test = olcekleyici.transform(X_egitim), olcekleyici.transform(X_test)
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = model_kur(X_egitim.shape[1], cikis, kayip)
    model.fit(X_egitim, y_egitim, epochs=EPOCH, batch_size=BATCH, verbose=0)
    return model.predict(X_test, batch_size=1024, verbose=0)[:, -1]


def olc(y, olasilik):
    tahmin = (olasilik >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, tahmin).ravel()
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "Precision": precision_score(y, tahmin, zero_division=0),
            "Recall": recall_score(y, tahmin), "Specificity": tn / (tn + fp),
            "F1": f1_score(y, tahmin), "AUC": roc_auc_score(y, olasilik)}


def tek_bolme(ad, drop_first=True, **ayar):
    X, y = veri_oku(drop_first)
    Xe, Xt, ye, yt = train_test_split(X, y, test_size=0.2, stratify=y, random_state=BOLME_SEED)
    satirlar = []
    for seed in SEEDLER:
        satirlar.append({"Ayar": ad, "Seed": seed, **olc(yt, egit_ve_tahmin(Xe, ye, Xt, seed, **ayar))})
        print(satirlar[-1], flush=True)
    return satirlar


def k_fold():
    X, y = veri_oku()
    satirlar = []
    for kat, (e, t) in enumerate(StratifiedKFold(5, shuffle=True, random_state=BOLME_SEED).split(X, y), 1):
        satirlar.append({"Ayar": "5-Fold", "Seed": f"kat {kat}",
                         **olc(y[t], egit_ve_tahmin(X[e], y[e], X[t], BOLME_SEED))})
        print(satirlar[-1], flush=True)
    return satirlar


def main():
    satirlar = (
        tek_bolme("Referans")
        + tek_bolme("drop_first=False", drop_first=False)
        + k_fold()
        + tek_bolme("Ölçeklemesiz", olcekle=False)
        + tek_bolme("Softmax", cikis="softmax", kayip="sparse_categorical_crossentropy")
        + tek_bolme("MSE", kayip="mse")
    )
    tum = pd.DataFrame(satirlar)
    tum.to_csv(KLASOR / "tum_kosular.csv", index=False, encoding="utf-8-sig")
    grup = tum.groupby("Ayar", sort=False)
    ozet = pd.concat([grup[["TN", "FP", "FN", "TP"]].mean().round(0).astype(int),
                      grup[METRIKLER].mean().round(4),
                      grup[METRIKLER].std().round(4).add_suffix(" ss")], axis=1)
    ozet.to_csv(KLASOR / "ozet.csv", encoding="utf-8-sig")
    print(ozet.to_string())

    fig, eksenler = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for eksen, m in zip(eksenler, ["Precision", "Recall", "F1"]):
        eksen.barh(ozet.index, ozet[m], xerr=ozet[m + " ss"], color="#3b6ea8", capsize=3)
        eksen.set(title=m, xlim=(0, 1.05))
        eksen.grid(axis="x", alpha=0.3)
    eksenler[0].invert_yaxis()
    fig.suptitle("Ayarlara göre test başarısı (çubuk: ortalama, çizgi: standart sapma)")
    fig.tight_layout()
    fig.savefig(KLASOR / "karsilastirma.png", dpi=130)


if __name__ == "__main__":
    main()
