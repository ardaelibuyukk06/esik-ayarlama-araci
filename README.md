# Eşik (Threshold) Ayarlama Aracı

## Problem
Bir sınıflandırma modelinde `predict_proba` çıktısı için eşik 0.1–0.9 arasında değiştirilir; her eşik için precision ve recall hesaplanır, precision-recall grafiği çizilir ve iki senaryo (hastalık taraması, spam filtresi) için eşik seçimi gerekçelendirilir.

## Veri kaynağı
scikit-learn `load_breast_cancer` (Breast Cancer Wisconsin Diagnostic): https://archive.ics.uci.edu/dataset/17/breast-cancer-wisconsin-diagnostic
Pozitif sınıf = malignant.

## Çalıştırma adımları
```
pip install -r requirements.txt
python esik_araci.py                 # outputs/ klasörüne tablo, grafik ve senaryo kararını yazar
python esik_araci.py --esik 0.35     # tek eşik için sonucu yazdırır
python esik_araci.py --interaktif    # eşiği kullanıcıdan ister
python dokuman_uret.py               # akis_semasi.png ve rapor.pdf üretir
```

## Sonuçlar
| Eşik | Precision | Recall |
|---|---|---|
| 0.1 | 0.9000 | 0.9844 |
| 0.2 | 0.9545 | 0.9844 |
| 0.3 | 0.9841 | 0.9688 |
| 0.4 | 0.9839 | 0.9531 |
| 0.5 | 0.9836 | 0.9375 |
| 0.6 | 1.0000 | 0.9219 |
| 0.7 | 1.0000 | 0.9219 |
| 0.8 | 1.0000 | 0.8750 |
| 0.9 | 1.0000 | 0.7969 |

| Senaryo | Öncelik | Seçilen eşik | Precision | Recall |
|---|---|---|---|---|
| Hastalık taraması | Recall | 0.2 | 0.9545 | 0.9844 |
| Spam filtresi | Precision | 0.6 | 1.0000 | 0.9219 |

![Precision-Recall Grafiği](outputs/precision_recall_grafigi.png)

## Sınırlılıklar
1. Test seti küçüktür (171 örnek); sonuçlar örnekleme değişkenliğinden etkilenebilir.
2. Eşikler, değerlendirme yapılan aynı test seti üzerinden seçildi; ayrı doğrulama seti yoktur.
3. Spam senaryosu ayrı bir spam veri setiyle değil, aynı modelin çıktısı üzerinden simüle edildi.
4. Eşik adımı 0.1 olduğu için hedefe en yakın eşik kaçırılmış olabilir; 0.98 (recall) ve 0.99 (precision) hedefleri keyfi seçildi.
