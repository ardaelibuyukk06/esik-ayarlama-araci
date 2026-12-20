# Eşik / Precision / Recall Tablosu

|   esik |   precision |   recall |
|-------:|------------:|---------:|
|    0.1 |      0.9    |   0.9844 |
|    0.2 |      0.9545 |   0.9844 |
|    0.3 |      0.9841 |   0.9688 |
|    0.4 |      0.9839 |   0.9531 |
|    0.5 |      0.9836 |   0.9375 |
|    0.6 |      1      |   0.9219 |
|    0.7 |      1      |   0.9219 |
|    0.8 |      1      |   0.875  |
|    0.9 |      1      |   0.7969 |

# Senaryo Karar Tablosu

| senaryo           | oncelik                                |   secilen_esik |   precision |   recall | gerekce                                                                                                                                          |
|:------------------|:---------------------------------------|---------------:|------------:|---------:|:-------------------------------------------------------------------------------------------------------------------------------------------------|
| Hastalık taraması | Recall (hasta kaçırmamak)              |            0.4 |      0.9839 |   0.9531 | Kaçırılan hasta (FN) yanlış alarmdan (FP) çok daha maliyetlidir; recall >= 0.95 sağlayan en yüksek eşik seçildi.                                 |
| Spam filtresi     | Precision (normal maili spam yapmamak) |            0.2 |      0.9545 |   0.9844 | Normal mailin spama düşmesi (FP) bir spamın gelen kutusuna girmesinden (FN) daha maliyetlidir; precision >= 0.95 sağlayan en düşük eşik seçildi. |
