"""ReefSeg ortak kod paketi.

Modüller:
- config: yollar, sınıf sayıları, normalizasyon değerleri, referans sonuçlar
- data: sınıf eşlemesi (95 -> 39), maske dönüşümü, görüntü ön işleme
- model: GroupNorm U-Net (12. notebook ile birebir aynı katman adları)
- inference: 8 tile, sliding window, tam görüntü ve yatay flip TTA çıkarımı
- metrics: global confusion matrix metrikleri, bootstrap güven aralıkları
- evaluation: validation değerlendirme döngüsü, sonuçların kaydı ve yüklenmesi
"""
