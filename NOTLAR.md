# NOTLAR

## Ne denedim
Veri olarak indirme gerektirmeyen scikit-learn `load_breast_cancer` veri setini kullandım ve StandardScaler + LogisticRegression modelini eğittim. Test setinde `predict_proba` ile pozitif sınıf olasılıklarını aldım. Eşiği 0.1'den 0.9'a 0.1 adımla değiştirdim; her eşikte olasılığı eşiğe eşit veya büyük olan örnekleri pozitif tahmin ettim ve precision ile recall hesapladım. İki senaryoda eşiği gözle seçmek yerine bir kural tanımladım: hastalık taramasında recall >= 0.98 sağlayan en yüksek eşik, spam filtresinde precision >= 0.99 sağlayan en düşük eşik. Sonuçta hastalık taraması için 0.2, spam filtresi için 0.6 çıktı. Bonus olarak `--esik` ve `--interaktif` seçenekleriyle tek bir eşik için precision, recall ve karışıklık matrisini yazdıran komut satırı arayüzünü ekledim.

## Ne yanlış gitti / nasıl düzelttim
1. **Etiket ters çıkabilirdi.** Bu veri setinde sklearn 0 etiketini malignant, 1 etiketini benign olarak veriyor. Düzeltmeseydim precision ve recall yanlışlıkla benign sınıf için hesaplanırdı. `(target == 0)` ile etiketi çevirip pozitif sınıfı malignant yaptım.
2. **Rapor betiğindeki font yolu.** `dokuman_uret.py` ilk yazıldığında font yolu yalnızca Linux'ta geçerliydi, başka bilgisayarda hata verirdi. Fontu matplotlib ile birlikte gelen DejaVu fontundan okuyacak şekilde değiştirdim.
3. **PDF'de Türkçe karakterler.** ReportLab'in varsayılan fontu ş, ğ, İ gibi harfleri göstermiyor. Bu yüzden DejaVu TTF fontunu kaydedip kullandım ve PDF'yi görsel olarak kontrol ettim.
4. **README'de grafik eksikti.** İlk halinde grafik yalnızca dosya yoluyla anılıyordu. Görseli README'ye gömdüm.
5. **Tanımsız precision ve ekransız çizim.** Hiç pozitif tahmin çıkmazsa precision tanımsız olur, bu yüzden `zero_division=0` kullandım. Grafiği ekran olmadan dosyaya kaydetmek için matplotlib'de `Agg` arka planını seçtim. Tek eşik modunda 0-1 dışındaki değerlerin hata vermesini sağladım.
6. **Senaryo eşikleri ters çıkmıştı.** İki hedef de 0.95 iken hastalık taraması için 0.4, spam filtresi için 0.2 seçiliyordu; oysa recall öncelikli senaryoda eşiğin daha düşük, precision öncelikli senaryoda daha yüksek olması beklenir. Recall hedefini 0.98, precision hedefini 0.99 yaptım; eşikler 0.2 ve 0.6 oldu.

## Kalan sınırlılık
Spam senaryosu için ayrı bir veri seti kullanmadım; karar aynı modelin eşik tablosu üzerinden verildi. Bu ve diğer sınırlılıklar README.md'de yazılı.
