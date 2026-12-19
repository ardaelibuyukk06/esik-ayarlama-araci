"""Eşik (Threshold) Ayarlama Aracı

predict_proba çıktısında eşiği 0.1-0.9 arasında değiştirir, her eşik için
precision ve recall hesaplar, grafik ve tablolar üretir.

Kullanım:
    python esik_araci.py                 # tablo + grafik + senaryo kararı üretir
    python esik_araci.py --esik 0.35     # verilen eşik için sonucu yazdırır
    python esik_araci.py --interaktif    # eşiği kullanıcıdan ister
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT_DIR = "outputs"
ESIKLER = np.round(np.arange(0.1, 0.91, 0.1), 1)
HEDEF_RECALL = 0.95      # hastalık taraması senaryosu
HEDEF_PRECISION = 0.95   # spam filtresi senaryosu


def veri_ve_model():
    """Veriyi yükler, modeli eğitir, test seti için pozitif sınıf olasılıklarını döndürür.
    Pozitif sınıf (1) = malignant (kötü huylu)."""
    veri = load_breast_cancer()
    y = (veri.target == 0).astype(int)  # sklearn'de 0 = malignant -> 1'e çevrildi
    X_egitim, X_test, y_egitim, y_test = train_test_split(
        veri.data, y, test_size=0.3, stratify=y, random_state=42
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_egitim, y_egitim)
    olasilik = model.predict_proba(X_test)[:, 1]
    return y_test, olasilik


def esik_tablosu(y_gercek, olasilik, esikler=ESIKLER):
    satirlar = []
    for esik in esikler:
        tahmin = (olasilik >= esik).astype(int)
        satirlar.append({
            "esik": float(esik),
            "precision": precision_score(y_gercek, tahmin, zero_division=0),
            "recall": recall_score(y_gercek, tahmin, zero_division=0),
        })
    return pd.DataFrame(satirlar)


def grafik_ciz(tablo, dosya):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(tablo["recall"], tablo["precision"], marker="o")
    for _, s in tablo.iterrows():
        ax.annotate(f"{s['esik']:.1f}", (s["recall"], s["precision"]),
                    textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Grafiği (eşik 0.1-0.9)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(dosya, dpi=150)
    plt.close(fig)


def senaryo_karari(tablo):
    # Hastalık taraması: recall >= HEDEF_RECALL sağlayan en yüksek eşik
    uygun = tablo[tablo["recall"] >= HEDEF_RECALL]
    hastalik = uygun["esik"].max() if not uygun.empty else tablo["esik"].min()
    # Spam filtresi: precision >= HEDEF_PRECISION sağlayan en düşük eşik
    uygun = tablo[tablo["precision"] >= HEDEF_PRECISION]
    spam = uygun["esik"].min() if not uygun.empty else tablo["esik"].max()

    def satir(esik):
        s = tablo[tablo["esik"] == esik].iloc[0]
        return s["precision"], s["recall"]

    ph, rh = satir(hastalik)
    ps, rs = satir(spam)
    return pd.DataFrame([
        {"senaryo": "Hastalık taraması", "oncelik": "Recall (hasta kaçırmamak)",
         "secilen_esik": hastalik, "precision": ph, "recall": rh,
         "gerekce": "Kaçırılan hasta (FN) yanlış alarmdan (FP) çok daha maliyetlidir; "
                    f"recall >= {HEDEF_RECALL} sağlayan en yüksek eşik seçildi."},
        {"senaryo": "Spam filtresi", "oncelik": "Precision (normal maili spam yapmamak)",
         "secilen_esik": spam, "precision": ps, "recall": rs,
         "gerekce": "Normal mailin spama düşmesi (FP) bir spamın gelen kutusuna girmesinden (FN) "
                    f"daha maliyetlidir; precision >= {HEDEF_PRECISION} sağlayan en düşük eşik seçildi."},
    ])


def tek_esik_sonucu(y_gercek, olasilik, esik):
    tahmin = (olasilik >= esik).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_gercek, tahmin).ravel()
    p = precision_score(y_gercek, tahmin, zero_division=0)
    r = recall_score(y_gercek, tahmin, zero_division=0)
    print(f"Eşik: {esik}")
    print(f"Precision: {p:.3f}")
    print(f"Recall: {r:.3f}")
    print(f"TP={tp}  FP={fp}  FN={fn}  TN={tn}")


def main():
    ap = argparse.ArgumentParser(description="Eşik ayarlama aracı")
    ap.add_argument("--esik", type=float, help="Tek bir eşik için sonuç yazdır")
    ap.add_argument("--interaktif", action="store_true", help="Eşiği kullanıcıdan al")
    args = ap.parse_args()

    y_gercek, olasilik = veri_ve_model()

    if args.interaktif or args.esik is not None:
        esik = args.esik
        if args.interaktif:
            esik = float(input("Eşik değeri (0-1 arası): "))
        if not 0 <= esik <= 1:
            raise SystemExit("Eşik 0 ile 1 arasında olmalıdır.")
        tek_esik_sonucu(y_gercek, olasilik, esik)
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    tablo = esik_tablosu(y_gercek, olasilik)
    tablo.round(4).to_csv(f"{OUT_DIR}/esik_tablosu.csv", index=False)
    grafik_ciz(tablo, f"{OUT_DIR}/precision_recall_grafigi.png")
    karar = senaryo_karari(tablo)
    karar.round(4).to_csv(f"{OUT_DIR}/senaryo_karari.csv", index=False)

    with open(f"{OUT_DIR}/sonuclar.md", "w", encoding="utf-8") as f:
        f.write("# Eşik / Precision / Recall Tablosu\n\n")
        f.write(tablo.round(4).to_markdown(index=False))
        f.write("\n\n# Senaryo Karar Tablosu\n\n")
        f.write(karar.round(4).to_markdown(index=False))
        f.write("\n")

    print(tablo.round(4).to_string(index=False))
    print()
    print(karar.drop(columns="gerekce").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
