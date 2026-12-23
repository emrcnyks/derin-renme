"""Ödev 3: IMDB yorumlarında duygu analizi, iki parametre değişikliğinin etkisi.

"IMDB Dataset.csv" bu dosyayla aynı klasörde olmalıdır:
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

KLASOR = Path(__file__).parent
SEEDLER = (6, 7, 8)
EPOCH, BATCH = 4, 256
AYARLAR = {
    "Referans": {"kelime": 3000, "dropout": 0.3},
    "Kelime sayısı 10000": {"kelime": 10000, "dropout": 0.3},
    "Dropout 0.6": {"kelime": 3000, "dropout": 0.6},
}


def veri_oku():
    df = pd.read_csv(KLASOR / "IMDB Dataset.csv").drop_duplicates()
    metin = df["review"].str.replace(r"<br\s*/?>", " ", regex=True)
    etiket = (df["sentiment"] == "positive").astype("float32")
    # Eğitim / doğrulama / test = 64 / 16 / 20
    x, xt, y, yt = train_test_split(metin, etiket, test_size=0.2, stratify=etiket, random_state=6)
    xe, xd, ye, yd = train_test_split(x, y, test_size=0.2, stratify=y, random_state=6)
    return (xe, ye), (xd, yd), (xt, yt)


def model_kur(giris, dropout):
    model = keras.Sequential([
        layers.Input((giris,)),
        layers.Dense(128, activation="relu"), layers.Dropout(dropout),
        layers.Dense(64, activation="relu"), layers.Dropout(dropout),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(0.001), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main():
    egitim, dogrulama, test = veri_oku()
    print("Eğitim, doğrulama, test:", len(egitim[0]), len(dogrulama[0]), len(test[0]))
    satirlar, egriler = [], []
    for ad, ayar in AYARLAR.items():
        # Sözlük yalnızca eğitim metinlerinden çıkarılır.
        tfidf = TfidfVectorizer(max_features=ayar["kelime"], dtype=np.float32)
        Xe = tfidf.fit_transform(egitim[0]).toarray()
        Xd, Xt = (tfidf.transform(b[0]).toarray() for b in (dogrulama, test))
        for seed in SEEDLER:
            keras.backend.clear_session()
            keras.utils.set_random_seed(seed)
            model = model_kur(ayar["kelime"], ayar["dropout"])
            gecmis = model.fit(Xe, egitim[1].to_numpy(), validation_data=(Xd, dogrulama[1].to_numpy()),
                               epochs=EPOCH, batch_size=BATCH, verbose=0).history
            p = model.predict(Xt, batch_size=1024, verbose=0).ravel()
            satirlar.append({"Ayar": ad, "Seed": seed,
                             "Accuracy": accuracy_score(test[1], p >= 0.5),
                             "F1": f1_score(test[1], p >= 0.5), "Log loss": log_loss(test[1], p)})
            print(satirlar[-1], flush=True)
            egriler += [{"Ayar": ad, "Seed": seed, "Epoch": i + 1, "Eğitim kaybı": k, "Doğrulama kaybı": d}
                        for i, (k, d) in enumerate(zip(gecmis["loss"], gecmis["val_loss"]))]
    tum, egri = pd.DataFrame(satirlar), pd.DataFrame(egriler)
    tum.to_csv(KLASOR / "tum_kosular.csv", index=False, encoding="utf-8-sig")
    egri.to_csv(KLASOR / "egitim_egrileri.csv", index=False, encoding="utf-8-sig")
    grup = tum.groupby("Ayar", sort=False)[["Accuracy", "F1", "Log loss"]]
    ozet = grup.mean().round(4).join(grup.std().round(4).add_suffix(" ss"))
    ozet.to_csv(KLASOR / "ozet.csv", encoding="utf-8-sig")
    print(ozet.to_string())

    ort = egri.groupby(["Ayar", "Epoch"], sort=False)[["Eğitim kaybı", "Doğrulama kaybı"]].mean().reset_index()
    print(ort.round(4).to_string())
    fig, eksenler = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for eksen, tur in zip(eksenler, ["Eğitim kaybı", "Doğrulama kaybı"]):
        for ad, g in ort.groupby("Ayar", sort=False):
            eksen.plot(g["Epoch"], g[tur], marker="o", label=ad)
        eksen.set(title=tur, xlabel="Epoch", xticks=range(1, EPOCH + 1))
        eksen.grid(alpha=0.3)
    eksenler[0].legend()
    fig.tight_layout()
    fig.savefig(KLASOR / "kayip_egrileri.png", dpi=130)


if __name__ == "__main__":
    main()
