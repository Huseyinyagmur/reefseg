# Deney 16 – Eğitimsiz logit düzeltmesi (post-hoc logit adjustment)

**Sonuç:** Logit düzeltmesi mIoU'yu artırmadı. Her iki fold'da da seçilen tau 0, yani düzeltme yapılmadı. Tüm validation üzerinde tau büyüdükçe mIoU düzenli olarak düşüyor.

- Notebook: `notebooks/16_logit_adjustment.ipynb`
- Kod: `src/reefseg/logit_adjustment.py`
- Testler: `tests/test_logit_adjustment.py` (14 test)

## Kurulum
- **Checkpoint:** `checkpoints_half_res_geo_aug/best_model.pth` (E15, epoch 58). Dosya yalnızca okundu. SHA-256 değeri `9dcadac1…b5ea`, deneyden önce ve sonra aynı.
- **Formül:** `adjusted_logits[k] = logits[k] − τ·log π_k`, k = 1..39. Kanal 0 (void) değiştirilmedi.
  - Düzeltme, her pencerenin logit'lerine softmax'tan önce uygulandı.
  - Sonraki adımlar E15 validation hattıyla aynı: sliding 512/256, Gaussian birleştirme, girdi ölçeği 0,5, olasılıkların bilinear büyütülmesi ve ardından argmax.
- **Prior (π):** Yalnızca train split'in 1.790 maskesinden hesaplandı. Maskeler eğitimdeki gibi yarım çözünürlüğe nearest ile küçültüldü; void pikseller sayılmadı.
  - Tam çözünürlükte daha önce hesaplanmış frekanslarla en büyük göreli fark %0,12.
- **Ağırlıklar değişmedi:** Model, parametresi olmayan bir sarmalayıcı içinde çalıştı; offset bir buffer. Optimizer veya geri yayılım kullanılmadı. Parametre özeti deneyden önce ve sonra aynı.
- **Test split'i yüklenmedi.** Yalnızca `train` (prior için) ve `validation` (170 görüntü) kullanıldı.
- **2-fold:** Validation görüntüleri seed 42 ile 85/85 olarak ikiye bölündü. Her fold için tau diğer fold'da seçildi; eşitlik halinde küçük tau tercih edildi.

## Bütünlük kontrolleri (`run_meta.json`)
| Kontrol | Sonuç |
|---|---|
| Checkpoint SHA-256 değişmedi | ✔ |
| Model parametreleri değişmedi | ✔ |
| Hiçbir parametrede `requires_grad` açık değil | ✔ |
| Her tau için 170 validation görüntüsü | ✔ |
| Test split'i yüklenmedi | ✔ |
| τ=0, E15 ep58 sonucunu tolerans (0,001) içinde üretiyor | ✔ — 0,237813'e karşı 0,237815 (fark −2,8e-6) |

τ=0 sonucu E15 ile bit düzeyinde aynı değil. Confusion matrislerindeki en büyük hücre farkı 178 piksel (yaklaşık 309 milyon geçerli piksel içinde). Bunun fp16/cuDNN kaynaklı belirlenimsizlikten geldiğini düşünüyorum, ama ayrıca doğrulamadım.

## Tüm validation sonuçları (tanımlayıcı)
Bu tabloda tau seçimi ve değerlendirme aynı veri üzerinde yapıldı. Bu yüzden bağımsız bir performans tahmini değil.

| τ | mIoU | Mean Dice | Pixel Acc. | ΔmIoU | %95 eşleştirilmiş bootstrap | P(τ=0'dan iyi) |
|---|---|---|---|---|---|---|
| 0,00 | **0,2378** | 0,3322 | **0,6872** | – | – | – |
| 0,25 | 0,2375 | **0,3328** | 0,6798 | −0,0004 | [−0,0022, +0,0012] | 0,33 |
| 0,50 | 0,2345 | 0,3297 | 0,6678 | −0,0033 | [−0,0066, −0,0004] | 0,01 |
| 0,75 | 0,2296 | 0,3243 | 0,6497 | −0,0082 | [−0,0132, −0,0040] | 0,00 |
| 1,00 | 0,2215 | 0,3148 | 0,6197 | −0,0163 | [−0,0228, −0,0108] | 0,00 |

## 2-fold çapraz seçim
| Ayrılmış fold | Seçilen τ | Seçim fold'u mIoU (τ=0) | Ayrılmış fold mIoU (seçilen τ) | Ayrılmış fold mIoU (τ=0) | Δ |
|---|---|---|---|---|---|
| 0 | 0,00 | 0,2519 | 0,2577 | 0,2577 | 0 |
| 1 | 0,00 | 0,2577 | 0,2519 | 0,2519 | 0 |
| Birleşik (170 görüntü) | – | – | 0,2378 | 0,2378 | 0 |

- İki fold'da da mIoU, tau arttıkça monoton olarak düştü (fold 0: 0,2577 → 0,2420; fold 1: 0,2519 → 0,2323).
- Fold mIoU'ları yalnızca o fold'da bulunan sınıfları kapsadığı için 170 görüntülük değerle doğrudan karşılaştırılamaz.

## Sınıf bazında değişimler
**Sıklık grupları (train'de sınıfın geçtiği görüntü sayısına göre üçe bölündü):**

| τ | tail (nadir) | mid | head (sık) |
|---|---|---|---|
| 0 | 0,0553 | 0,2481 | 0,3820 |
| 0,25 | 0,0633 | 0,2417 | 0,3806 |
| 1,00 | 0,0711 | 0,2171 | 0,3533 |

Nadir sınıflar kazanıyor, ama orta ve sık sınıflar daha fazla kaybediyor.
- τ=0,25'te sınıf IoU değişimlerinin grup toplamları: tail +0,088, mid −0,084, head −0,018.
- τ=1'de 7 sınıf iyileşti, 22 sınıf geriledi.

**Odak sınıflar (IoU / precision / recall):**

| Sınıf | τ=0 | τ=0,25 | τ=1,00 | Tahmin pikseli τ=0 → τ=1 (GT) |
|---|---|---|---|---|
| other coral dead | 0,002 / 0,10 / 0,002 | 0,006 / 0,07 / 0,006 | 0,029 / 0,07 / 0,049 | 0,19M → 5,40M (7,56M) |
| algae covered substrate | 0,066 / 0,11 / 0,14 | 0,069 / 0,12 / 0,15 | 0,074 / 0,13 / 0,14 | 7,16M → 6,24M (5,89M) |
| branching alive | 0,044 / 0,07 / 0,11 | 0,044 / 0,06 / 0,13 | 0,033 / 0,04 / 0,16 | 1,22M → 3,14M (0,76M) |
| hard substrate | 0,479 / 0,57 / 0,76 | 0,472 / 0,58 / 0,72 | 0,392 / 0,63 / 0,51 | 69,3M → 42,0M (51,6M) |
| sea urchin | 0,008 / 0,01 / 0,06 | 0,018 / 0,02 / 0,24 | 0,007 / 0,01 / 0,69 | 0,08M → 1,31M (0,013M) |
| sponge | 0,042 / 0,06 / 0,14 | 0,036 / 0,05 / 0,17 | 0,024 / 0,03 / 0,19 | 0,77M → 2,18M (0,30M) |
| other coral alive | 0,354 / 0,51 / 0,54 | 0,354 / 0,51 / 0,54 | 0,323 / 0,52 / 0,46 | 11,1M → 9,5M (10,6M) |

- **En çok iyileşen sınıflar (τ=1):** massive/meandering bleached +0,137, millepora +0,036, other coral dead +0,027, meandering bleached +0,021.
- **En çok gerileyen sınıflar (τ=1):** transect tools −0,092, hard substrate −0,087, stylophora alive −0,071, transect line −0,062, fish −0,061, human −0,057.

## Confusion matrix değişimleri (τ=1 − τ=0)
**Azalan karışıklıklar** (hard substrate'in diğer sınıfları emmesi azalıyor):

| Karışıklık | τ=0 | τ=1 |
|---|---|---|
| other coral dead → hard substrate | %51 | %23 |
| algae covered substrate → hard substrate | %73 | %44 |
| branching dead → hard substrate | %18 | %5 |
| other coral alive → hard substrate | %18 | %5 |

**Yeni ortaya çıkan karışıklıklar** (gerçek hard substrate pikselleri nadir sınıflara gidiyor):

| Gerçek hard substrate piksellerinin gittiği sınıf | Piksel |
|---|---|
| massive/meandering dead | +3,0M |
| other coral dead | +2,3M |
| dead clam | +1,9M |
| sea cucumber | +1,4M |

Ayrıca background → fish karışıklığı +1,5M piksel arttı.

**τ=0,25'teki değişimler küçük:** En büyük değişim hard substrate → massive/meandering dead yönünde +0,6M piksel.

## Değerlendirme
1. **En iyi tau:** 0. Bu, hem 2-fold seçimiyle hem de tüm validation'daki tanımlayıcı sonuçla aynı. τ=0,25 istatistiksel olarak τ=0'dan ayırt edilemiyor; τ ≥ 0,5 açıkça daha kötü.
2. **Neden katkı yok:** Öncelik kaydırması nadir sınıfların recall'unu artırıyor, ama bu yeni tahminler büyük ölçüde yanlış yerlere düşüyor.
   - Örnek: other coral dead τ=1'de 5,4M piksel tahmin ediliyor (GT 7,56M), buna rağmen IoU yalnızca 0,029 ve precision 0,07.
   - Model, bu sınıfları uzamsal olarak ayırt edecek özelliklere sahip değil. Sorun yalnızca karar eşiğinde değil, özellik ayrımında.
3. **Kayıplar kazançlardan büyük:** Sık ve orta sınıflardaki precision kaybı, nadir sınıflardaki recall kazancından fazla.
4. **Sonraki adım için anlamı:** Saf bir öncelik (bias) düzeltmesi mIoU'ya katkı sağlamıyor. Repeat Factor Sampling özellik öğrenimini de etkilediği için bu sonuç onu tamamen dışlamaz. Ancak beklentiyi düşürür: önceki class-weighted deneyi de nötrdü ve bu deney darboğazın sınıf önceliği değil, ayrım olduğunu gösteriyor.
   - Bu nedenle sonraki deney için **sıfırla başlatılmış residual ASPP** (bağlamı artıran mimari değişiklik), RFS'den önce gelmeli.
   - Sınıf başına ayrı tau seçmek önerilmez: 37 parametreyi 170 görüntüde ayarlamak validation'a aşırı uyum riski taşır.

## Çıktılar
| Dosya | İçerik |
|---|---|
| `tau_results.csv` | Her tau için mIoU, Dice, PA ve τ=0'a göre eşleştirilmiş bootstrap |
| `per_class_metrics.csv` | tau × sınıf: IoU, Dice, precision, recall, GT/tahmin pikseli, sıklık grubu |
| `fold_results.csv`, `fold_indices.npy` | 2-fold seçim sonuçları ve birleşik sonuç |
| `class_delta_vs_tau0.csv`, `frequency_group_iou.csv`, `focus_classes.csv`, `focus_predicted_pixels.csv` | Sınıf değişimleri |
| `confusions/` | Her tau için görüntü başına confusion (`.npz`), meta (`.json`) ve toplam confusion (`.csv`) |
| `confusion_delta_tau*_vs_tau0.csv`, `top_confusions_tau*.csv` | Confusion değişimleri |
| `metrics_vs_tau.png`, `focus_classes_iou_vs_tau.png`, `class_delta_iou.png` | Grafikler |
| `train_class_pixel_counts.csv` | Train prior'ı |
| `run_meta.json` | Hash'ler, kontroller ve yeniden üretim bilgisi |
