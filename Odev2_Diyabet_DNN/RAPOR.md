# Ödev 2: Diyabet tahmininde beş değişikliğin DNN başarısına etkisi

Hazırlayan: Emircan Yukuş

## Yöntem

Veri setinde 100.000 kayıt var, bunların 8.500'ü (%8,5) diyabetli. Referans model 128, 64 ve 32 nöronlu üç gizli katmandan oluşuyor. İlk iki katmandan sonra 0,2 dropout, çıkışta sigmoid var. Eğitim 10 epoch, batch 64, Adam ile yapıldı, karar eşiği 0,5.

Her deneyde referanstan yalnızca bir şey değiştirildi. Test verisi 20.000 kayıt ve bütün deneylerde aynı. Sonuç rastgele başlangıca bağlı olduğu için her ayar üç seed (6, 7, 8) ile eğitildi. Tabloda ortalama, F1'de ayrıca standart sapma veriliyor. 5-Fold satırı beş katın ortalamasıdır.

## Sonuçlar

| Ayar | TN | FP | FN | TP | Precision | Recall | Specificity | F1 | AUC |
|---|---|---|---|---|---|---|---|---|---|
| Referans | 18281 | 19 | 567 | 1133 | 0,984 | 0,667 | 0,999 | 0,795 ± 0,001 | 0,974 |
| 1. drop_first=False | 18284 | 16 | 574 | 1126 | 0,986 | 0,662 | 0,999 | 0,792 ± 0,002 | 0,974 |
| 2. 5-Fold | 18277 | 23 | 560 | 1140 | 0,981 | 0,671 | 0,999 | 0,796 ± 0,008 | 0,976 |
| 3. Ölçeklemesiz | 18300 | 0 | 1455 | 245 | 1,000 | 0,144 | 1,000 | 0,246 ± 0,117 | 0,959 |
| 4. Softmax (2 nöron) | 18288 | 12 | 575 | 1125 | 0,990 | 0,662 | 0,999 | 0,793 ± 0,002 | 0,974 |
| 5. MSE kaybı | 18293 | 7 | 582 | 1118 | 0,994 | 0,658 | 1,000 | 0,791 ± 0,002 | 0,973 |

![Karşılaştırma](karsilastirma.png)

## Değerlendirme

**1. Kategorik kodlama.** F1 farkı 0,002. Seedler arasındaki oynama da bu kadar olduğu için iki kodlama arasında fark var denemez.

**2. 5-Fold.** Ortalama F1 tek bölmeyle neredeyse aynı, yani tek bölmenin sonucu şans eseri değil. Katlar arasında F1 0,786 ile 0,806 arasında değişiyor. Hangi kayıtların teste düştüğü, seed değişikliğinden daha çok etkiliyor.

**3. Ölçekleme.** Tek büyük fark burada. Ölçekleme olmayınca model 1.700 hastanın ortalama 1.455'ini kaçırdı. Precision 1,000 çıktı ama bu yanıltıcı, model çok az kişiye "diyabet" dediği için hiç yanlış alarm vermedi. Glikoz (80-300) gibi büyük değerli sütunlar 0-1 arasındaki sütunları bastırıyor, ağ 10 epoch'ta yeterince öğrenemiyor. AUC'nin 0,959'da kalması sıralamanın kısmen doğru olduğunu, asıl sorunun 0,5 eşiğinde ortaya çıktığını gösteriyor.

**4. Softmax.** İki sınıfta iki nöronlu softmax ile tek nöronlu sigmoid aynı olasılık modelini kurar. Sonuçların seed oynaması içinde kalması bununla uyumlu.

**5. MSE.** Yanlış alarm azaldı, kaçırılan hasta arttı. AUC üç seedin üçünde de referansın biraz altında. Fark küçük ama yönü tutarlı.

## Sonuç

Beş değişiklikten yalnızca ölçeklemenin kaldırılması sonucu belirgin biçimde değiştirdi. Bütün ayarlarda recall en fazla 0,67 civarında, yani model her üç hastadan yaklaşık birini kaçırıyor. Hastalık taramasında hastayı kaçırmak yanlış alarmdan daha kötü olduğundan bir sonraki adım karar eşiğini düşürmek veya sınıf ağırlığı kullanmak olabilir. Bunlar bu ödevde denenmedi.

## Çalıştırma

`pip install tensorflow scikit-learn pandas matplotlib`, ardından `python odev2.py`. Veri seti depoda yok, [Kaggle](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset) üzerinden indirilip bu klasöre konmalı. Bütün koşular `tum_kosular.csv` dosyasında. Farklı bilgisayarda son basamaklar değişebilir.
