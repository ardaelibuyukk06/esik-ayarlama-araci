"""Akış şemasını (akis_semasi.png) ve PDF raporu (rapor.pdf) üretir.
Önce esik_araci.py çalıştırılmış olmalıdır (outputs/ klasörü gerekir)."""
import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

# ---------- Akış şeması ----------
ADIMLAR = [
    "Veriyi yükle (breast_cancer, pozitif sınıf = malignant)",
    "Eğitim / test ayır (%70 / %30, stratify)",
    "StandardScaler + LogisticRegression eğit",
    "Test seti için predict_proba (pozitif sınıf olasılığı)",
    "Her eşik (0.1 ... 0.9) için: tahmin = olasılık >= eşik\nprecision ve recall hesapla",
    "Eşik / precision / recall tablosu + PR grafiği üret",
    "Senaryo kurallarını uygula (hastalık: recall >= 0.98,\nspam: precision >= 0.99) -> senaryo karar tablosu",
    "Bonus: --esik veya --interaktif ile tek eşik sonucu yazdır",
]
fig, ax = plt.subplots(figsize=(7, 10))
ax.set_xlim(0, 10); ax.set_ylim(0, len(ADIMLAR) * 2)
for i, metin in enumerate(ADIMLAR):
    y = (len(ADIMLAR) - i) * 2 - 1.4
    ax.add_patch(FancyBboxPatch((0.6, y), 8.8, 1.1, boxstyle="round,pad=0.05",
                                fc="#eef3fb", ec="#33507a"))
    ax.text(5, y + 0.55, metin, ha="center", va="center", fontsize=9)
    if i < len(ADIMLAR) - 1:
        ax.annotate("", xy=(5, y - 0.35), xytext=(5, y),
                    arrowprops=dict(arrowstyle="->", color="#33507a"))
ax.axis("off")
fig.tight_layout()
fig.savefig("akis_semasi.png", dpi=150)
plt.close(fig)

# ---------- PDF rapor ----------
FONT_DIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")  # matplotlib ile gelen DejaVu fontu
pdfmetrics.registerFont(TTFont("DV", os.path.join(FONT_DIR, "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DVB", os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf")))
st = getSampleStyleSheet()
normal = ParagraphStyle("n", parent=st["Normal"], fontName="DV", fontSize=10, leading=14)
h1 = ParagraphStyle("h1", parent=normal, fontName="DVB", fontSize=13, spaceBefore=10, spaceAfter=6)
title = ParagraphStyle("t", parent=normal, fontName="DVB", fontSize=17, spaceAfter=10)

tablo = pd.read_csv("outputs/esik_tablosu.csv")
karar = pd.read_csv("outputs/senaryo_karari.csv")

def pdf_tablo(data, widths=None):
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "DV"), ("FONTNAME", (0, 0), (-1, 0), "DVB"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dde6f3")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return t

story = [Paragraph("Eşik (Threshold) Ayarlama Aracı - Proje Raporu", title)]
story += [Paragraph("İçindekiler", h1), Paragraph(
    "1. Akış Şeması<br/>2. Yöntem<br/>3. Bulgular<br/>4. Yorum ve Sınırlılıklar", normal)]

story += [Paragraph("1. Akış Şeması", h1), Image("akis_semasi.png", width=9*cm, height=12.9*cm)]
story.append(PageBreak())

story += [Paragraph("2. Yöntem", h1), Paragraph(
    "Scikit-learn'in breast_cancer veri seti kullanıldı (569 örnek, pozitif sınıf = malignant). "
    "Veri %70 eğitim / %30 test olarak stratify ile ayrıldı (random_state=42). StandardScaler ve "
    "LogisticRegression içeren bir pipeline eğitildi. Test seti için predict_proba ile pozitif sınıf "
    "olasılıkları alındı. 0.1 ile 0.9 arasında 0.1 adımla her eşik için olasılık >= eşik olan örnekler "
    "pozitif tahmin edildi ve precision ile recall hesaplandı. İki senaryo için kural tanımlandı: "
    "hastalık taramasında recall >= 0.98 sağlayan en yüksek eşik, spam filtresinde precision >= 0.99 "
    "sağlayan en düşük eşik seçildi.", normal)]

story.append(Paragraph("3. Bulgular", h1))
veri = [["Eşik", "Precision", "Recall"]] + [
    [f"{r.esik:.1f}", f"{r.precision:.4f}", f"{r.recall:.4f}"] for r in tablo.itertuples()]
story += [pdf_tablo(veri, [3*cm, 3.5*cm, 3.5*cm]), Spacer(1, 8),
          Image("outputs/precision_recall_grafigi.png", width=11*cm, height=7.9*cm), Spacer(1, 8)]
kv = [["Senaryo", "Öncelik", "Eşik", "Precision", "Recall"]] + [
    [Paragraph(r.senaryo, normal), Paragraph(r.oncelik, normal), f"{r.secilen_esik:.1f}",
     f"{r.precision:.4f}", f"{r.recall:.4f}"] for r in karar.itertuples()]
story.append(pdf_tablo(kv, [3.3*cm, 5.2*cm, 1.6*cm, 2.3*cm, 2.3*cm]))
story.append(Spacer(1, 6))
for r in karar.itertuples():
    story.append(Paragraph(f"<b>{r.senaryo}:</b> {r.gerekce}", normal))
    story.append(Spacer(1, 3))

story += [Paragraph("4. Yorum ve Sınırlılıklar", h1), Paragraph(
    "Eşik yükseldikçe model pozitif tahmini daha seçici verdiği için precision 0.90'dan 1.00'a çıktı, "
    "recall ise 0.9844'ten 0.7969'a düştü. Bu yüzden iki senaryo için farklı eşikler seçildi: hastalık "
    "taramasında düşük recall kaçırılan hasta demek olduğundan düşük eşik (0.2), spam filtresinde ise normal maili spam "
    "yapmamak için yüksek eşik (0.6) seçildi. "
    "Sınırlılıklar: (1) test seti küçüktür (171 örnek), (2) eşikler aynı test seti üzerinden seçildi, "
    "ayrı doğrulama seti kullanılmadı, (3) spam senaryosu ayrı bir spam veri setiyle değil aynı model "
    "çıktısı üzerinden simüle edildi, (4) 0.98 ve 0.99 hedefleri keyfi seçildi ve eşik adımı 0.1 ile kabadır.",
    normal)]

SimpleDocTemplate("rapor.pdf", pagesize=A4, leftMargin=2*cm, rightMargin=2*cm,
                  topMargin=2*cm, bottomMargin=2*cm).build(story)
