# E18 RFS ön analizi (2026-12-08)

Bu klasördeki tablolar, E18 Repeat Factor Sampling deneyinin dayandığı veri analizidir.

- **Yalnızca train ve validation** maskeleri okundu. Test split'i yüklenmedi.
- RFS hesabı yalnızca **train** sayımlarını kullanır. Validation sayımları sadece train/val dağılım kaymasını tanımlamak için var.

## Dosyalar
| Dosya | İçerik |
|---|---|
| `train_val_class_pixel_counts.npz` | Görüntü × sınıf (0..39) piksel sayıları: `train_full`, `train_half`, `val_full`, `val_half`, `names`. Yarım çözünürlüklü maskeler eğitimdeki gibi nearest ile küçültüldü (`data.resize_mask`). |
| `train_val_stem_site.csv` | HF `josauder/coralscapesV2` `instances` config'inden yalnızca `stem`/`site` sütunları. Satır sırası `default` config ile aynı (label PNG byte hash'leri: validation 170/170, train 3 shard'dan 105/105 eşleşti). |
| `image_level_frequency.csv` | Sınıf başına train görüntü sayısı, f_img, piksel frekansı, site sayısı, val görüntü sayısı, val/train piksel oranı. Presence: yarım çözünürlükte ≥1 piksel. |
| `focus_class_site_distribution.csv` | Odak sınıfların split × site dağılımı. |
| `rfs_threshold_comparison.csv` | t ∈ {0.05, 0.1, 0.2, 0.3} ve birleştirme kuralı ∈ {max, mean_present, prod} için özet maruziyet istatistikleri. |
| `rfs_per_class_exposure.csv` | agg=max için sınıf başına r_c, görüntü maruziyet kazancı ve piksel payı. |
| `scripts/` | Tabloları üreten script'ler; ilk çalıştırma scratchpad'den yapıldı. |

**Not:** `rfs_threshold_comparison.csv` içindeki `head_img_prob_unseen_per_pass` ve `unique_images_per_pass_pct` sütunları with-replacement (Poisson) çekim varsayımıyla hesaplandı. E18 ise systematic resampling kullanıyor; orada bir görüntünün pass'te görülme olasılığı `min(λ_i, 1)`. t=0.1 için:
- Pass başına görülen görüntü %88.1.
- r=1 olan bir görüntünün bir pass'te görülme olasılığı 0.80.
- r=1 olan bir görüntünün bir sanal epoch'un 4 pass'inde hiç görülmeme olasılığı yaklaşık %0.16.

## Ana bulgular
- Validation 3 site'tan oluşuyor: site30 (134 görüntü, train'de de var), site6 (32, **train'de yok**), site29 (4, **train'de yok**). Train'de 34 site var.
- `other coral dead`: validation pikselinin %94.6'sı site6'da ve orada pikselin %12.3'ünü kaplıyor. Hiçbir train site'ında %1.6'yı geçmiyor. 259 train görüntüsünde geçiyor (f_img 0.145), yani bu bir site kayması; RFS bu sınıfı hedeflemiyor.
- `branching alive`: f_img 0.43; görüntü düzeyinde nadir değil, piksel düzeyinde küçük.
- Validation'da ≤3 görüntüde bulunan sınıflar: sea urchin 1, anemone 2, trash 2, crown of thorn 3, other animal 3, seagrass 0, turbinaria 0.
- Seçilen ayar t=0.1, agg=max:
  - 15 sınıf r>1, görüntülerin %47.7'si r>1, r_max 3.24.
  - En nadir 13 sınıfta görüntü maruziyeti ×1.51.
  - Baskın sınıfların piksel payı yaklaşık değişmiyor (×0.999).
