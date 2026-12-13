# ReefSeg

**CoralscapesV2 Veri Seti ile Mercan Resiflerinin Derin Öğrenme Tabanlı Anlamsal Segmentasyonu**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face Datasets](https://img.shields.io/badge/Hugging%20Face-Datasets-FFD21E?logo=huggingface&logoColor=black)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

ReefSeg, sualtı mercan resifi fotoğraflarındaki her pikseli 39 sınıftan birine atayan bir anlamsal segmentasyon (semantic segmentation) projesidir. Model, PyTorch ile sıfırdan eğitilen GroupNorm tabanlı bir U-Net'tir. Canlı, ölü ve ağarmış mercan türlerini; kum, kaya ve alg gibi zemin tiplerini; balık, dalgıç ve ölçüm ekipmanını piksel düzeyinde ayırır.

Proje, **YZM393 Yapay Sinir Ağları** dersinin dönem projesi olarak geliştirilmektedir.

> **Güncel durum (12 Aralık 2026).** En iyi doğrulanmış sonuç validation setinde **0.2428 mIoU** (TTA'sız), multi-scale + flip TTA ile **0.2668 mIoU**'dur. Test seti henüz hiçbir deneyde kullanılmamıştır. Scale-Jitter eğitim deneyi devam etmektedir.

---

## İçindekiler

- [Proje hakkında](#proje-hakkında)
- [Kullanılan teknolojiler](#kullanılan-teknolojiler)
- [Veri seti](#veri-seti)
- [Sınıf eşleme ve ön işleme](#sınıf-eşleme-ve-ön-işleme)
- [Model mimarisi](#model-mimarisi)
- [Eğitim stratejisi](#eğitim-stratejisi)
- [Deneyler ve sonuçlar](#deneyler-ve-sonuçlar)
- [Test-time augmentation (TTA) sonuçları](#test-time-augmentation-tta-sonuçları)
- [Veri denetimi bulguları](#veri-denetimi-bulguları)
- [Değerlendirme metrikleri](#değerlendirme-metrikleri)
- [Görselleştirmeler](#görselleştirmeler)
- [Kurulum](#kurulum)
- [Eğitim ve değerlendirme komutları](#eğitim-ve-değerlendirme-komutları)
- [Proje klasör yapısı](#proje-klasör-yapısı)
- [Gelecek çalışmalar](#gelecek-çalışmalar)
- [Proje bilgileri](#proje-bilgileri)

---

## Proje hakkında

### Problem

Mercan resiflerinin sağlığı genellikle dalgıçların çektiği transekt fotoğraflarıyla izlenir. Bu fotoğraflarda hangi alanın canlı, ölü ya da ağarmış (bleached) mercan olduğunu elle işaretlemek çok zaman alır. Görüntü düzeyinde tek bir etiket ("bu fotoğrafta mercan var") resif örtüsünü ölçmeye yetmez. Asıl gereken, her yapının **nerede** ve **ne kadar alan** kapladığıdır.

### Amaç

Her piksele bir sınıf atayan bir model eğitmek. Böylece canlı/ölü/ağarmış mercan oranı ve zemin tipi dağılımı doğrudan piksel sayılarından hesaplanabilir.

### Neden semantic segmentation?

- **Alan ölçümü:** Kapsama oranı, piksel düzeyinde sınıflandırma olmadan hesaplanamaz.
- **Düzensiz sınırlar:** Mercan kolonileri dallı ve iç içe geçmiş yapılardır. Kutu (bounding box) tabanlı tespit bu sınırları temsil edemez.
- **Sağlık durumu:** Aynı tür canlı, ölü ya da ağarmış olabilir. Bu ayrım ancak yerel renk ve doku bilgisiyle yapılabilir.

---

## Kullanılan teknolojiler

| Teknoloji | Projedeki rolü |
|---|---|
| **Python 3.11** | Tüm kod ve notebook'lar |
| **PyTorch** (CUDA) | Model, eğitim döngüsü, fp16 AMP, GradScaler |
| **Hugging Face `datasets`** | CoralscapesV2'nin indirilmesi ve split'lerin yüklenmesi |
| **NumPy** | Maske dönüşümleri, confusion matrix ve bootstrap hesapları |
| **Pillow (PIL)** | Görüntü/maske okuma; bilinear ve nearest-neighbor yeniden boyutlandırma |
| **pandas** | Eğitim geçmişi, sınıf ve site bazlı sonuç tabloları |
| **Matplotlib** | Eğitim grafikleri, tahmin örnekleri, veri denetimi görselleri |
| **Jupyter** | Deney notebook'ları (01–20) |

Geliştirme ve deneyler Windows 11 ve tek bir **NVIDIA RTX 4050 Laptop GPU (6 GB VRAM)** üzerinde yapıldı. Eğitimde tepe VRAM kullanımı yaklaşık 1.1 GB'tır.

---

## Veri seti

[CoralscapesV2](https://huggingface.co/datasets/josauder/coralscapesV2) (`josauder/coralscapesV2`) veri seti kullanıldı. Veri seti ilk kullanımda `datasets` ile otomatik indirilir ve `data/raw/hf_cache/` altına önbelleğe alınır.

| Özellik | Değer |
|---|---|
| Toplam görüntü | 2.433 |
| Train / Validation / Test | 1.790 / 170 / 473 |
| Çözünürlük | 1024 × 2048 (yükseklik × genişlik) |
| Görüntü / maske | RGB / tek kanallı sınıf ID maskesi |
| Sınıflar | 95 fine-grained sınıf → 39 legacy sınıf |
| Void | ID 0 (etiketsiz); loss ve metriklerde kullanılmaz |

**Split kullanımı**
- Model seçimi ve tüm karşılaştırmalar yalnızca **validation** split'iyle yapıldı.
- **Test seti hiçbir deneyde kullanılmadı.** `load_split("test")` çağrısı `PermissionError` verir. Eğitim ve değerlendirme fonksiyonları test split'ini ayrıca reddeder (`assert_not_test_split`).
- Validation 3 dalış sahasından (site) oluşur:

  | Site | Görüntü | Train'de var mı? |
  |---|---|---|
  | site30 | 134 | Evet (train'de 55 görüntü) |
  | site6 | 32 | Hayır |
  | site29 | 4 | Hayır |

  Bu yüzden toplam validation mIoU'su ağırlıklı olarak tek bir görülmüş sahayı ölçer. Sonuçlar site bazında da raporlanır.

---

## Sınıf eşleme ve ön işleme

### 95 → 39 sınıf eşlemesi

Ham maskelerde 1–95 arası fine-grained ID'ler bulunur. Bunlar, veri setinin README'sindeki eşlemeye göre 1–39 arası **legacy** sınıflara indirgenir (`data/raw/metadata/class_mapping.json`, `src/reefseg/data.py`). Eşleme bir lookup table (LUT) ile uygulanır. ID 0 void olarak kalır, tanımsız bir ID görülürse hata verilir.

Model **40 çıkış kanalı** üretir (0–39). Kanal 0 kullanılmaz: CE ve Dice yalnızca 1–39 kanallarında hesaplanır, tahminler de 1–39 aralığından seçilir.

<details>
<summary>39 legacy sınıfın listesi</summary>

crown of thorn, acropora alive, branching bleached, branching dead, algae covered substrate, anemone, background, meandering alive, meandering bleached, meandering dead, branching alive, other coral alive, dark, dead clam, other animal, fish, other coral bleached, other coral dead, massive/meandering dead, clam, hard substrate, human, massive/meandering alive, massive/meandering bleached, millepora, pocillopora alive, rubble, sand, sea cucumber, sea urchin, seagrass, sponge, stylophora alive, table acropora alive, table acropora dead, transect line, transect tools, trash, turbinaria

</details>

### Half-resolution ve crop

| Adım | Uygulama (`src/reefseg/training.py`, `data.py`) |
|---|---|
| Ölçekleme | Görüntü **bilinear**, maske **nearest-neighbor** ile 0.5 ölçeğe küçültülür: 1024×2048 → 512×1024. Maske ham fine ID'lerle küçültülür, LUT sonra uygulanır; nearest yeni ID üretmez. |
| Crop | Her görüntüden 2 adet **512×512** crop (tek satır, sol + sağ). |
| Normalizasyon | Veri setine özgü RGB ortalama/std ile. |
| Validation | Görüntü 0.5 ölçekte, **sliding window** (512 pencere, 256 adım, Gaussian ağırlık) ile tahmin edilir. Olasılıklar bilinear ile orijinal 1024×2048 boyuta büyütülür. Argmax ve metrikler **orijinal çözünürlüklü maskeler** üzerinde hesaplanır. |

Half-resolution eğitim, aynı adım bütçesinde tam çözünürlüğe göre büyük bir kazanç sağladı: 512×512 crop görüntünün dörtte biri yerine yarısını kapsıyor, yani her crop daha fazla bağlam içeriyor (bkz. [Deneyler](#deneyler-ve-sonuçlar)).

---

## Model mimarisi

**GroupNorm U-Net** (`src/reefseg/model.py`, `GroupNormUNet`): 4 seviyeli encoder–decoder, **7.764.328 parametre**.

```mermaid
flowchart LR
    IN["Girdi<br/>3×512×512"] --> E1["enc1<br/>32"] --> E2["enc2<br/>64"] --> E3["enc3<br/>128"] --> E4["enc4<br/>256"] --> B["bottleneck<br/>512"]
    B --> D4["dec4<br/>256"] --> D3["dec3<br/>128"] --> D2["dec2<br/>64"] --> D1["dec1<br/>32"] --> OUT["1×1 conv<br/>40 kanal"]
    E4 -. skip .-> D4
    E3 -. skip .-> D3
    E2 -. skip .-> D2
    E1 -. skip .-> D1
```

| Bileşen | Yapı |
|---|---|
| **DoubleConv** (her blok) | 2 × (3×3 Conv, bias'sız → GroupNorm(8 grup) → ReLU) |
| **Encoder** | 32 → 64 → 128 → 256 kanal; seviyeler arası 2×2 MaxPool |
| **Bottleneck** | MaxPool + DoubleConv(256 → 512); 512 crop için 32×32 uzamsal boyut |
| **Decoder** | 2×2 ConvTranspose ile yukarı örnekleme, skip ile birleştirme (concat), DoubleConv |
| **Skip connections** | Her encoder seviyesinin çıktısı, aynı çözünürlükteki decoder bloğuna aktarılır |
| **Çıkış** | 1×1 Conv, 32 → 40 kanal |

**Neden GroupNorm?** Eğitim batch size 1 ile yapılıyor. BatchNorm'un batch istatistikleri bu durumda kararsızdır. GroupNorm her örneği bağımsız normalize eder ve eğitim ile çıkarımda aynı davranır.

**Kodda bulunan ama nihai model olmayan varyantlar**
- `ShallowIBNorm` (IBN-a, yalnızca enc1'in ilk normunda): eğitildi, anlamlı kazanç vermedi.
- `ResidualASPP` (`architecture="unet_aspp"`): kodu ve testleri var, ancak repoda bu kolun tamamlanmış bir eğitim sonucu yok.

---

## Eğitim stratejisi

Ana deney zinciri: **E14** (half-res, sıfırdan) → **E15** (+ hafif geometrik augmentation) → **E15 epoch 58'den başlayan kontrollü devam deneyleri**. Değerler `configs/*.json` ve `src/reefseg/training.py`'den alınmıştır.

| Ayar | Değer |
|---|---|
| Loss | `0.5 × CrossEntropy + 0.5 × Dice`; Dice, crop'ta bulunan sınıfların ortalaması. Void her ikisinden de çıkarılır. Sınıf ağırlığı yok. |
| Optimizer | Adam, weight decay 1e-5 |
| Learning rate | E14: 1e-4. Devam deneyleri: 5e-5 (E14'te scheduler'ın düşürdüğü değer devralınır) |
| Scheduler | `ReduceLROnPlateau` (validation mIoU, mode=max, factor 0.5, patience 5, min_lr 1e-6) |
| Batch size | 1 (512×512 crop) |
| Hassasiyet | fp16 autocast + GradScaler |
| Sanal epoch | 4 veri geçişi × 3.580 crop = **14.320 optimizer adımı** |
| Augmentation (E15+) | Katmanlı rastgele yatay crop kayması, her sanal epoch'ta görüntü başına 1 tam ızgara geçişi, crop başına yatay flip (p = 0.5) |
| Model seçimi | Validation sliding-window mIoU'sunda kesin artış → `best_model.pth`. Her epoch sonunda `latest_model.pth` (resume için). |
| Tekrarlanabilirlik | Seed 42; crop planı ve flip kararları (seed, epoch, geçiş, görüntü) değerlerinden deterministik üretilir |

**Kontrollü deney tasarımı.** E17–E20 deneyleri aynı checkpoint'ten (E15 epoch 58: model + Adam + scheduler + GradScaler durumu) başlar, epoch 59–90 arası aynı bütçeyle çalışır ve kontrol koşusundan yalnızca **tek bir faktörde** ayrılır. Bu kural testlerde de doğrulanır.

---

## Deneyler ve sonuçlar

> Tüm sonuçlar **validation** setindedir. Farklı protokoller (tam çözünürlük tile vs. half-res sliding window) doğrudan karşılaştırılamaz. **Best** değeri tek bir epoch'un maksimumudur ve iyimser yanlılık taşır. **Son-10**, son 10 tamamlanmış epoch'un ortalamasıdır.

### Erken aşama: tam çözünürlük (8 tile protokolü)

| Deney | Değişiklik | Best mIoU (epoch) | Son-10 | Değerlendirme |
|---|---|---|---|---|
| İlk U-Net prototipi | Validation loss ile seçilen checkpoint | 0.0835 (14) | – | İlk çalışan model; daha eski değerlendirme kodu (39 sınıf), doğrudan karşılaştırılamaz. Dropout (0.0792) ve augmentation (0.0930) varyantları da aynı aşamada denendi. |
| **GroupNorm U-Net (baseline)** | GroupNorm, tam veri, 73 epoch | **0.1647** (62) | 0.1612 | Sonraki deneylerin referansı |
| Class-weighted CE + Dice | Baseline'dan fine-tune, sınıf ağırlıklı CE | 0.1641 (15) | 0.1622 | Kazanç yok |
| Strong aug + AdamW | Baseline'dan fine-tune, güçlü augmentation + AdamW + farklı LR planı | 0.1374 (8) | 0.1289 | Başarısız; çok faktör aynı anda değiştiği için neden ayrıştırılamıyor |
| Sliding window çıkarımı | Aynı baseline modeli; 512/256 Gaussian pencere | 0.1759 | – | +0.011 (paired bootstrap %95 CI [0.008, 0.015]) |
| Full-image çıkarımı | Tek geçişte tam görüntü | 0.1496 | – | −0.015 |

### Ana zincir: half-resolution (0.5 ölçek, sliding window protokolü)

| # | Deney | Başlangıç | Değişen faktör | Epoch | Best mIoU (epoch) | Son-10 | Durum / değerlendirme |
|---|---|---|---|---|---|---|---|
| E14 | Half-resolution | Sıfırdan | Çözünürlük 0.5 | 1–56 | 0.2238 (44) | 0.2118 | Tamamlandı. Tam çözünürlüğe göre büyük sıçrama. |
| E15 | Light geometric aug | E14 ep44 | Hafif geometrik augmentation | 45–60 | 0.2378 (58) | 0.2321 | Tamamlandı. Belirgin kazanç. |
| E16 | Logit adjustment | E15 ep58 | Çıkarımda sınıf öncülü düzeltmesi (τ) | post-hoc | τ=0: 0.2378 | – | Tamamlandı. Her τ > 0 daha kötü (τ = 0.5: −0.003). |
| E17 | **Kontrol (U-Net)** | E15 ep58 | – | 59–90 | **0.2428** (72) | 0.2399 | Tamamlandı. Karşılaştırmaların referansı. |
| E17 | Residual ASPP | E15 ep58 | Bottleneck'e ASPP | – | – | – | Kod ve testler mevcut; repoda sonuç kaydı yok. |
| E18 | Repeat Factor Sampling | E15 ep58 | Nadir sınıf içeren görüntüleri tekrar örnekleme | 59–87 | 0.2440 (73) | 0.2387 | Epoch 87'de durduruldu. Kontrolden farkı anlamlı değil. site6'da kazanç, site30'da kayıp. |
| E19 | Shallow IBN | E15 ep58 (+IBN) | enc1'de IBN-a normalizasyonu | 59–85 | 0.2442 (62) | 0.2417 | Epoch 85'te durduruldu. IBN eklenince eğitimsiz başlangıç 0.2098'e düştü; ilk epoch sonunda 0.2329'a toparlandı. Anlamlı kazanç yok. |
| E20 | **Scale-Jitter** | E15 ep58 | Crop başına ölçek ~ U(0.375, 0.75) | 59– | – | – | **Devam ediyor.** Epoch 59: 0.2247 (kontrol epoch 59: 0.2294). |

Kontrole göre paired bootstrap farkları (best checkpoint'ler, TTA'sız):

| Karşılaştırma | Δ mIoU | %95 CI |
|---|---|---|
| RFS − Kontrol | +0.0012 | [−0.003, +0.005] |
| IBN − Kontrol | +0.0014 | [−0.006, +0.008] |

**Çıkarım.** Aynı başlangıç noktasından yapılan sampler ve normalizasyon değişiklikleri ±0.002 bandında kaldı. Bu, epoch'tan epoch'a oynama (σ ≈ 0.002–0.003) ve tek-seed belirsizliğiyle aynı büyüklükte. Bu yüzden 0.001–0.002 düzeyindeki farklar iyileşme olarak yorumlanmamıştır.

### Scale-Jitter deneyi (E20, devam ediyor)

- **Hipotez:** Model 0.5 ölçeğine özelleşmiş. Tek ölçekte 0.375 / 0.625 / 0.75 sonuçları daha kötü, ama ölçeklerin birleşimi belirgin şekilde daha iyi. Eğitimde ölçek çeşitliliği bu tamamlayıcılığı modele kazandırabilir.
- **Tek fark:** Her 512×512 crop kendi ölçeğiyle (U(0.375, 0.75)) orijinal görüntüden üretilir. Flip ve göreli konum kontrol planıyla aynıdır. s < 0.5'te görüntü alttan reflect ile, maske void ile doldurulur.
- **Önceden belirlenen başarı kriteri:** Epoch 90 checkpoint'inde, sabit TTA protokolüyle (`ms_flip`), kontrolün epoch 90 değerine (0.2684) göre **Δ ≥ +0.005** ve paired bootstrap CI > 0. Ayrıca site30'da anlamlı düşüş olmamalı ve tek-ölçek son-10 ortalaması raporlanmalı. Kriter karşılanırsa seed 43 ile tekrar edilecek (`configs/half_res_scale_jitter_seed43.json`).

---

## Test-time augmentation (TTA) sonuçları

Eğitim değil, yalnızca çıkarım yöntemi değişir. Sonuçlar **validation** setinde ölçülmüştür ve bağımsız test performansı değildir. Protokol, üç farklı modelde tutarlı olduğu için seçilmiştir. Yine de validation üzerinde seçildiğinden hafif seçim yanlılığı taşıyabilir.

Birleştirme yöntemi: softmax olasılık ortalaması. Her ölçekte sliding window uygulanır; flip tahmini argmax'tan önce geri çevrilir. Tüm görünümler 1024×2048'e bilinear taşınır ve eşit ağırlıkla ortalanır (`src/reefseg/tta.py`).

| Varyant | Kontrol (ep72) | RFS (ep73) | IBN (ep62) |
|---|---|---|---|
| Tek ölçek 0.5 (TTA yok) | 0.2428 | 0.2440 | 0.2442 |
| 0.5 + yatay flip | 0.2517 | 0.2524 | 0.2514 |
| Multi-scale 0.375 + 0.5 + 0.75 | 0.2587 | 0.2596 | 0.2543 |
| **Multi-scale + flip (`ms_flip`)** | **0.2668** | **0.2668** | **0.2610** |
| `ms_flip` − tek ölçek, %95 CI | +0.024 [0.018, 0.032] | +0.023 [0.017, 0.032] | +0.017 [0.012, 0.024] |

Kontrol modelinin `ms_flip` sonuçları:

| Metrik | Değer |
|---|---|
| mIoU | 0.2668 |
| Mean Dice | 0.3662 |
| Pixel Accuracy | 0.7175 |
| Robust mIoU | 0.3070 |
| site30 / site6 / site29 mIoU | 0.2934 / 0.1959 / 0.2713 |

- Kazanç ağırlıklı olarak site30'dan geliyor (+0.028).
- Görülmemiş site6'daki artış istatistiksel olarak anlamlı değil.
- Sabit protokolde RFS kontrolle eşit (Δ 0.0000), IBN'in farkı anlamlı değil (−0.006).

---

## Veri denetimi bulguları

`scripts/data_audit.py` ile yapılan görsel inceleme ve sınıf/site analizi:

| Bulgu | Durum |
|---|---|
| Ölü mercan sınıflarının (5 "dead" sınıfı) piksellerinin %45.7'si hard substrate veya algae covered substrate olarak tahmin ediliyor (kontrol modeli, tek ölçek) | Doğrulandı (confusion matrix) |
| Validation'daki `other coral dead` piksellerinin %94.6'sı site6'da ve orada piksellerin %12.3'ünü kaplıyor; hiçbir train sitesinde %1.7'yi geçmiyor. Kontrol modelinde IoU ≈ 0.009. | Doğrulandı |
| site6'da `other coral dead`, `algae covered substrate` ve `hard substrate` yamaları gözle ayırt edilemiyor; train'deki aynı sınıflar farklı görünüyor (ör. train'de makroalg, validation'da turf) | Güçlü hipotez: sınıf tanımı siteler arasında farklı uygulanmış olabilir. Anotasyon hatası olduğu kanıtlanmadı. |
| Dosya adında kare numarası yakın 12 site30 train/validation çifti | Görsel olarak farklı sahneler (farklı video sekansları). Near-duplicate sızıntısı bulunmadı. |
| Küçük nesneler | Görüntüde %0.1'den az alan kaplayan sınıflarda piksel recall'u 0.32, %20'den fazla alan kaplayanlarda 0.76 |

---

## Değerlendirme metrikleri

Tüm metrikler, validation görüntülerinin 39×39 confusion matrix'lerinin **toplamından** (dataset düzeyinde) hesaplanır. Void (ID 0) pikselleri hiçbir metriğe girmez (`src/reefseg/metrics.py`).

| Metrik | Tanım |
|---|---|
| **IoU** (sınıf başına) | TP / (TP + FP + FN) |
| **mIoU** | Validation'da gerçek maskede en az bir pikseli olan sınıfların IoU ortalaması (37 sınıf; seagrass ve turbinaria validation'da yok) |
| **Dice** | 2·TP / (2·TP + FP + FN); **Mean Dice** aynı sınıflar üzerinden ortalanır |
| **Pixel Accuracy** | Doğru sınıflanan geçerli piksel / tüm geçerli pikseller |
| **Robust mIoU** (ikincil) | Validation'da ≤ 3 görüntüde bulunan sınıflar çıkarılarak hesaplanan mIoU (32 sınıf). Çıkarılanlar: crown of thorn, anemone, other animal, sea urchin, trash. |
| **Site mIoU** | Aynı tanım, yalnızca o sitenin görüntüleriyle |
| **Paired bootstrap** | Görüntüler yerine koyarak 2000 kez yeniden örneklenir. İki model aynı örneklemlerde karşılaştırılır ve farkın %95 güven aralığı raporlanır. |

---

## Görselleştirmeler

Görseller, notebook'lar ve script'ler tarafından yerelde `outputs/` altına üretilir. Boyutları nedeniyle `outputs/` klasörü repoya dahil değildir (`.gitignore`). Bu yüzden görseller burada gömülü değildir. Kodu çalıştırdıktan sonra aşağıdaki yollarda oluşurlar:

| Dosya (yerel) | İçerik | Üreten |
|---|---|---|
| `outputs/visualizations/dataset_samples.png` | Örnek görüntüler ve maskeler | `notebooks/01_dataset_inspection.ipynb` |
| `outputs/inference_comparison/prediction_examples.png` | Görüntü / ground truth / tahmin karşılaştırması (tam çözünürlük baseline) | `notebooks/13_inference_comparison.ipynb` |
| `outputs/inference_comparison/inference_comparison.png` | Çıkarım yöntemlerinin karşılaştırması | `notebooks/13_inference_comparison.ipynb` |
| `outputs/half_res_geo_aug/training_curves.png` | E15 eğitim eğrileri | `notebooks/15_half_res_light_geo_aug.ipynb` |
| `outputs/experiment_16_logit_adjustment/*.png` | Logit adjustment τ taraması, sınıf bazlı ΔIoU | `notebooks/16_logit_adjustment.ipynb` |
| `outputs/data_audit/site6_overview_*.png` | site6: görüntü / GT / kontrol modeli tahmini (odak sınıflar renkli) | `scripts/data_audit.py` |
| `outputs/data_audit/class_patches_site6_vs_site30_vs_train.png` | Saf sınıf yamaları: site6, site30 ve train karşılaştırması | `scripts/data_audit.py` |
| `outputs/data_audit/site30_near_frames_*.png` | Yakın kare numaralı train/validation çiftleri | `scripts/data_audit.py` |

---

## Kurulum

Aşağıdaki adımlar Windows 11 + PowerShell içindir. Proje Python 3.11.9 ile geliştirildi.

```powershell
# 1) Repository'yi klonla
git clone https://github.com/Huseyinyagmur/reefseg.git
cd reefseg

# 2) Sanal ortam oluştur ve etkinleştir
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 3) PyTorch'u CUDA sürümüne uygun komutla kur (https://pytorch.org/get-started/locally/)
#    requirements.txt PyTorch'u içermez. Bu proje torch 2.14.1+cu130 ile çalıştırıldı.

# 4) Diğer bağımlılıklar
pip install -r requirements.txt

# 5) CUDA kontrolü
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

**Veri**
- Veri seti, ilk `load_split(...)` çağrısında Hugging Face'ten `data/raw/hf_cache/` altına indirilir.
- Sınıf eşleme dosyası `data/raw/metadata/class_mapping.json` konumunda beklenir. `data/raw/` repoya dahil değildir. Dosya, CoralscapesV2 README'sindeki 95 → 39 eşlemesini (`fine_to_legacy`) ve legacy sınıf adlarını içerir.

---

## Eğitim ve değerlendirme komutları

Tüm komutlar proje kökünden çalıştırılır. Eğitim komutları CUDA gerektirir ve hedef klasörde checkpoint varsa `--resume` olmadan çalışmaz; böylece mevcut sonuçların üzerine yazılmaz.

**Testler** (CPU, sentetik veri; her dosya bağımsız çalışır):

```powershell
.venv\Scripts\python.exe tests\test_scale_jitter.py
.venv\Scripts\python.exe tests\test_tta_robust_metrics.py
```

**Eğitim / devam ettirme:**

```powershell
# Bir deneyi config'ten başlat
.venv\Scripts\python.exe -u scripts\train.py --config configs\half_res_scale_jitter.json

# Kesilen eğitimi latest_model.pth'den devam ettir
# (model, optimizer, scheduler, RNG ve sampler durumu geri yüklenir)
.venv\Scripts\python.exe -u scripts\train.py --config configs\half_res_scale_jitter.json --resume
```

Notebook ile devam ettirme: `notebooks/20_scale_jitter_training.ipynb`. Bölüm 1–5 checkpoint ve resume kontrollerini yapar. Eğitim yalnızca Bölüm 6'daki manuel hücrede `START_TRAINING = True` ile başlar.

**Değerlendirme (validation, TTA varyantları ve paired bootstrap):**

```powershell
# --out yeni bir klasör olmalı; içinde summary.csv varsa script üzerine yazmayı reddeder
.venv\Scripts\python.exe scripts\eval_tta.py --out outputs\tta_eval_yeni `
    --model control=checkpoints_half_res_aspp_control/best_model.pth:gn:outputs/half_res_aspp_control `
    --model rfs=checkpoints_half_res_rfs/best_model.pth:gn:outputs/half_res_rfs `
    --model ibn=checkpoints_half_res_ibn/best_model.pth:ibn:outputs/half_res_ibn
```

Çıktılar: model × varyant `summary.csv`, paired bootstrap tabloları, sınıf ve site bazlı IoU, `run_meta.json`. Checkpoint SHA-256 değerleri ve kayıtlı validation sonucuyla eşleşme kontrolü de bu çıktılara yazılır.

**Diğer araçlar:**

| Script | Görev |
|---|---|
| `scripts/compare_experiment.py` | Bir deneyi kontrolle, önceden belirlenen başarı kriterlerine göre karşılaştırır |
| `scripts/data_audit.py` | site6 etiket incelemesi ve site30 yakın kare denetimi görsellerini üretir |

---

## Proje klasör yapısı

```text
reefseg/
├── configs/                 # Deney konfigürasyonları (JSON)
│   ├── half_resolution.json         # E14
│   ├── half_res_geo_aug.json        # E15
│   ├── half_res_aspp*.json          # E17 (ASPP ve kontrol)
│   ├── half_res_rfs.json            # E18
│   ├── half_res_ibn*.json           # E19
│   └── half_res_scale_jitter*.json  # E20 (seed 42 ve seed 43)
├── notebooks/               # 01–20: veri inceleme, ön işleme, eğitim ve deney notebook'ları
├── scripts/
│   ├── train.py             # Config'ten eğitim / resume
│   ├── eval_tta.py          # TTA değerlendirmesi ve paired bootstrap
│   ├── compare_experiment.py
│   └── data_audit.py
├── src/reefseg/
│   ├── config.py            # Sabitler, yollar, korunan klasörler
│   ├── data.py              # Veri yükleme, 95→39 eşleme, yeniden boyutlandırma
│   ├── model.py             # GroupNorm U-Net, ShallowIBNorm, ResidualASPP
│   ├── losses.py            # 0.5 CE + 0.5 Dice
│   ├── training.py          # Crop planları, dataset, sampler, eğitim döngüsü, checkpoint/resume
│   ├── sampling.py          # Repeat Factor Sampling
│   ├── inference.py         # Tile / sliding window / full-image çıkarım
│   ├── tta.py               # Multi-scale + flip TTA
│   ├── evaluation.py        # Validation değerlendirmesi, site metrikleri
│   ├── metrics.py           # Confusion matrix, mIoU, Dice, robust mIoU, bootstrap
│   └── logit_adjustment.py
├── tests/                   # CPU testleri (sentetik veri)
├── requirements.txt
└── README.md
```

Yerelde oluşan ve repoya dahil olmayan klasörler: `data/` (veri ve eşleme dosyası), `outputs/` (sonuçlar, grafikler), `checkpoints_*/` (model ağırlıkları).

---

## Gelecek çalışmalar

Aşağıdakiler henüz yapılmamıştır:

- **Scale-Jitter sonucunun değerlendirilmesi.** Kriter karşılanırsa seed 43 ile tekrar edilecek.
- **Sıfırdan eğitim.** En iyi tarifle (half-res + augmentation + gerekirse scale jitter), ReduceLROnPlateau yerine sabit bir LR planıyla. Gürültülü validation'a bağlı LR düşüşleri ortadan kalkar.
- **Seed tekrarları ve model ensemble'ı.** Validation'da üç modelin olasılık ortalaması tek modele göre +0.009 verdi.
- **Loss iyileştirmesi.** Crop'ta bulunmayan sınıflara verilen yanlış pozitifleri de cezalandıran bir Dice/CE varyantı.
- **site6 etiket incelemesi.** Ölü mercan / alg kaplı zemin / sert zemin sınırları için uzman görüşü.
- **Nihai test değerlendirmesi.** Model ve çıkarım protokolü kesinleştikten sonra, test setinde **tek bir kez**.

---

## Proje bilgileri

| | |
|---|---|
| Ders | YZM393 Yapay Sinir Ağları (dönem projesi) |
| Geliştirici | Huseyin Yagmur ([@Huseyinyagmur](https://github.com/Huseyinyagmur)) |
| Repository | <https://github.com/Huseyinyagmur/reefseg> |
| Veri seti | [CoralscapesV2](https://huggingface.co/datasets/josauder/coralscapesV2) (Hugging Face: `josauder/coralscapesV2`) |

Veri setinin kullanım koşulları için veri setinin Hugging Face sayfasına bakınız. Repoda bir lisans dosyası bulunmamaktadır.
