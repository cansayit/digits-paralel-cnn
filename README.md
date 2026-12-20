# El yazısı rakam tanımada seri ve paralel CNN modelleri

**Sayit Can Bulut · Derin Öğrenme**

[Proje raporu](Digits_CNN_Rapor.pdf) · [Çalıştırılmış Colab defteri](Digits_CNN_Final.ipynb) · [Python kodu](deney.py) · [15 deneyin sonuçları](sonuclar.csv)

Digits veri setindeki 1.797 küçük görüntüyle, rakamın yerel ayrıntılarını ve genel şeklini ayrı kollarda işlemenin doğruluğa ve parametre sayısına etkisi incelendi. Ağlar NumPy ile sıfırdan eğitildi. Evrişim, geri yayılım ve Adam güncellemeleri Python kodunda görülebilir.

## Sonuçlar

| Model | Parametre | Doğruluk | Makro F1 |
|---|---:|---:|---:|
| A · LeNet’ten esinlenen seri CNN | 2.122 | %96,78 | %96,74 |
| B · Paralel CNN | 1.550 | %95,50 | %95,43 |
| B0 · Global kolun çıktısı sıfırlanmış B | 1.550 tanımlı | %94,39 | %94,30 |

B modeli %26,96 daha az parametre kullandı. A modeli doğrulukta 1,28 yüzde puan öndeydi. B0 kontrolünde ağın boyutları korundu. Global kolun 16 çıktısı eğitimde ve testte sıfırlandı. Bu kontrol ilk test sonuçlarının ardından eklendi.

## Paralel modelin mimarisi

```mermaid
flowchart TD
  X["8 × 8 görüntü"] --> L["3 × 3 evrişim, 8 filtre ve ReLU"]
  X --> G["Ortalama havuzlama, 4 × 4"]
  L --> H["Havuzlama ve düzleştirme, 72 değer"]
  G --> D["Tam bağlantılı katman ve ReLU, 16 değer"]
  H --> C["Birleştirme, 88 özellik"]
  D --> C
  C --> F["Tam bağlantılı katman ve ReLU, 12 nöron"]
  F --> S["10 skor ve Softmax"]
```

## Çalıştırma

Colab için `Digits_CNN_Final.ipynb` dosyasını yükleyip CPU üzerinde tüm hücreleri sırayla çalıştırın. Veri scikit-learn ile gelir. Defter açık çalışma dizinine yazar.

Yerel deney Python 3.12 ile test edildi. Proje klasöründe aşağıdaki komutları çalıştırın.

```sh
python -m pip install -r requirements.txt
python deney.py
```

Betik çıktıları `ciktilar/` klasörüne yazar. Referans sonuçları deponun ana dizinindedir. A ve B için NPZ dosyaları ilk tekrarın ağırlıklarını içerir. [Tahmin tablosunda](tahminler.csv) her satır bir test görüntüsüne karşılık gelir. Örneğin B_0 sütunu paralel modelin ilk tekrarının tahminidir.

## Deney düzeni

1.437 eğitim ve 360 test görüntüsü sınıf oranlarını koruyarak ayrıldı. Bölme tohumu 42, başlangıç tohumları 0–4, tur sayısı 40, grup boyutu 64 ve öğrenme oranı 0,003 olarak ayarlandı. Ortalamalar aynı test kümesinde beş tekrarı kapsar. Çalışma süresi karşılaştırılmadı.

![Üç koşulda ortalama eğitim kaybı](kayip.png)

![İlk tekrarda seri ve paralel modellerin hata matrisleri](matris.png)

## Kaynaklar

- [Scikit-learn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
- [LeCun ve diğerleri, Gradient-Based Learning Applied to Document Recognition, 1998](https://doi.org/10.1109/5.726791)
