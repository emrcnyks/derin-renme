# Ödev 3: IMDB yorumlarında duygu analizi

Hazırlayan: Emircan Yukuş

## Yöntem

50.000 film yorumundan tekrar edenler çıkarıldı, 49.582 yorum kaldı. Bunlar eğitim (%64), doğrulama (%16) ve test (%20) olarak ayrıldı. Yorumlar TF-IDF ile sayıya çevrildi. Kelime listesi yalnızca eğitim yorumlarından çıkarıldı.

Referans model 3.000 kelime, 128 ve 64 nöronlu iki gizli katman ve 0,3 dropout kullanıyor. Eğitim 4 epoch, batch 256, öğrenme oranı 0,001. İki değişiklik ayrı ayrı denendi:

1. Kelime sayısı 3.000 yerine 10.000
2. Dropout 0,3 yerine 0,6

Her ayar üç seed (6, 7, 8) ile eğitildi, tabloda ortalama ± standart sapma var.

## Sonuçlar

| Ayar | Accuracy | F1 | Log loss |
|---|---|---|---|
| Referans | 0,881 ± 0,001 | 0,882 ± 0,001 | 0,298 ± 0,001 |
| Kelime sayısı 10.000 | 0,876 ± 0,001 | 0,880 ± 0,001 | 0,368 ± 0,005 |
| Dropout 0,6 | 0,884 ± 0,000 | 0,885 ± 0,001 | 0,288 ± 0,001 |

![Kayıp eğrileri](kayip_egrileri.png)

## Değerlendirme

**Kelime sayısı.** Daha çok kelime testte daha kötü sonuç verdi. Eğitim kaybı 0,112'ye inerken doğrulama kaybı 1. epoch'taki 0,247'den 4. epoch'ta 0,341'e çıktı. Bu aşırı öğrenmedir. 1. epoch'taki 0,247 ise bütün denemelerin en düşük doğrulama kaybı. Yani sorun fazla kelimenin kendisi değil, bu modelin 4 epoch boyunca eğitilmesi.

**Dropout.** 0,6 dropout ezberlemeyi yavaşlattı ve üç seedin hepsinde referanstan daha iyi doğruluk ve log loss verdi. Kazanç küçük, doğrulukta yaklaşık 0,35 puan.

**Epoch sayısı.** Referansta doğrulama kaybı daha 1. epoch'tan sonra yükseliyor. Üç ayar için de 4 epoch fazla.

## Sonuç

En iyi test sonucunu dropout 0,6 verdi. Eğriler, erken durdurma ile 10.000 kelimelik modelin daha iyi olabileceğini düşündürüyor ama bu denenmedi.

## Çalıştırma

`pip install tensorflow scikit-learn pandas matplotlib`, ardından `python odev3.py`. Veri seti depoda yok, [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) üzerinden indirilip bu klasöre konmalı. Farklı bilgisayarda son basamaklar değişebilir.
