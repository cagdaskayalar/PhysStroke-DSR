# PhysStroke-DSR: Physics-Guided Illumination & Stroke-Preserving Document Shadow Removal

> **Proje Türü:** Algoritmik Yenilik Odaklı Derin Öğrenme / Bilgisayarlı Görü Araştırması  
> **Hedef Yayın Düzeyi:** SCI-E (Q2–Q4) / ESCI / Scopus Uluslararası Dergi  
> **Önerilen GitHub Repo Adı:** `PhysStroke-DSR`  
> **Durum:** Faz 0 — Mimari & Deneysel Tasarım Onayı  

---

## 1. Araştırma Problemi ve Literatür Boşluğu

Belge gölge kaldırma (*document shadow removal*) alanında son yıllarda önerilen derin öğrenme modelleri (**BEDSR-Net**, **BGShadowNet**, **FSENet/DocShadow**, **DocDeshadower**, **DocDUR-Net**) yüksek çözünürlüklü veri setlerinde (özellikle **SD7K**) güçlü PSNR/SSIM skorlarına ulaşmıştır. Ancak güncel literatürde üç önemli pratik ve algoritmik boşluk sürmektedir:

1. **Doğrudan Piksel Yeniden Üretiminin Metin Erozyonu Riski:** Çoğu derin ağ, gölgesiz RGB görüntüyü baştan üretmeye çalışır; bu durum keskin gölge sınırlarında ince karakter vuruşlarının (*strokes*) bulanıklaşmasına veya silinmesine yol açar.
2. **Gölge/Metin Maskesi Bağımlılığı:** Yakın tarihli metin-öncüllü (*text-prior*) veya maske güdümlü yöntemler eğitim aşamasında ek gölge/metin maskesi gerektirir; gerçek dünya belgelerinde bu maskeler ya yoktur ya da gürültülü eşiklemeyle üretilir.
3. **Görsel Kalite – OCR Uyumsuzluğu ve Genelleme Eksikliği:** Birçok çalışma yalnızca PSNR/SSIM raporlar; farklı kamera/ışık dağılımlarına **sıfır-atış (zero-shot) çapraz veri seti genellemesi** ve **downstream OCR (CER/WER)** performansı sistematik ve istatistiksel testlerle birlikte ölçülmez.

---

## 2. Önerilen Algoritmik Yenilik: `PhysStroke-DSR`

**Temel Fikir:** Görüntüyü sıfırdan yeniden üretmek yerine, belge görüntüsünü fiziksel aydınlatma modeli ($I_{\text{shadow}} = R_{\text{clean}} \odot L_{\text{illumination}}$) doğrultusunda **maskesiz (mask-free)** olarak ayrıştıran ve metin kenar polaritesini koruyan iki-dallı bir hibrit ağ tasarlamak.

### 2.1 Mimari Bileşenler
1. **Ön-Aydınlatma Öncülü (Lightweight Multi-Scale Illumination Prior):** Girdi görüntüsünden düşük maliyetli çok ölçekli arka plan/aydınlatma haritası çıkarılarak ağa fiziksel başlangıç kılavuzu verilir.
2. **Düşük Frekanslı Log-Aydınlatma Alanı Dalı (Illumination-Field Branch):** Hafif bir NAFNet / U-Net benzeri omurga, piksel değerlerini doğrudan tahmin etmek yerine düzgün bir **çarpımsal aydınlatma düzeltme alanı** ($\hat{M}$) tahmin eder. Böylece kâğıt arka planı homojenleşirken metin dokusu bozulmaz.
3. **Kapılı Yüksek Frekanslı Karakter-Vuruşu Dalı (Gated Stroke-Residual Branch):** Yalnızca yüksek gradyanlı karakter/tablo kenarlarında aktif olan bir kapılama (*gating*) mekanizmasıyla ince metin detaylarını geri kazanır, temiz kâğıt arka planına gereksiz gürültü enjekte etmez.

### 2.2 Maskesiz Bileşik Kayıp Fonksiyonu
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Charbonnier}} + \lambda_1 \mathcal{L}_{\text{SSIM}} + \lambda_2 \mathcal{L}_{\text{Freq}} + \lambda_3 \mathcal{L}_{\text{StrokePol}}$$

- **$\mathcal{L}_{\text{Charbonnier}}$ & $\mathcal{L}_{\text{SSIM}}$:** Piksel ve yapısal sadakat.
- **$\mathcal{L}_{\text{Freq}}$ (FFT Genlik/Faz Kaybı):** Yüksek frekanslı karakter keskinliğini koruma.
- **$\mathcal{L}_{\text{StrokePol}}$ (İşaretli Kenar/Polarite Kaybı — Özgün Katkı):** Sobel/Laplacian yanıtlarının yalnızca büyüklüğünü değil **işaretini (koyu mürekkep – açık kâğıt polaritesini)** koruyarak gölge sınırındaki halo ve harf erimesini ek maske olmadan cezalandırır.

---

## 3. Hazır Veri Setleri ve Deney Protokolü

| Veri Seti | Rol | Çift Sayısı | Özellikler | Kaynak |
| :--- | :--- | :---: | :--- | :--- |
| **SD7K** (2K Sıkıştırılmış, ~9 GB) | Eğitim & Ana Test | 7.620 *(6.479 eğitim / 760 test)* | >350 belge, >30 gölgeleyici, 3 ışık kaynağı (güneş, 3000K, 6000K) | [CXH-Research/DocShadow-SD7K](https://github.com/CXH-Research/DocShadow-SD7K) |
| **Kligler** | Sıfır-Atış (Zero-Shot) Genelleme | 300 | Koyu gölgeler, karmaşık içerik | DocShadow-SD7K bağlantıları |
| **Jung** | Sıfır-Atış (Zero-Shot) Genelleme | 87 | Çoklu döküm (*multicast*) gölgeler | DocShadow-SD7K bağlantıları |
| **OSR** *(opsiyonel)* | Sıfır-Atış (Zero-Shot) Genelleme | 237 | Renkli gölgeler, metin ağırlıklı | Literatür benchmark |
| **Matched Smartphone OCR Set** *(Önceki Makale)* | Sıfır-Atış OCR Stres Testi | 30 *(10 sayfa × 3 ışık)* | Doğrulanmış ground-truth metin ile kesin CER/WER ölçümü | [cagdaskayalar/EffectofIlluminationCorrection](https://github.com/cagdaskayalar/EffectofIlluminationCorrection) |

> **Veri Sızıntısı Kuralı:** Eğitim yalnızca SD7K eğitim bölümü üzerinde yapılır; Kligler, Jung ve OCR test setleri eğitimde kesinlikle görülmez.

---

## 4. Kıyaslanacak Yöntemler (Baselines) ve Değerlendirme Metrikleri

### 4.1 Kıyaslama Yöntemleri
- **Klasik Yöntemler:** Gauss Aydınlatma Düzeltmesi (Önceki çalışma), Jung (Water-Filling), Kligler (3D Visibility)
- **Derin Öğrenme SOTA Modelleri:** BEDSR-Net, BGShadowNet, FSENet (DocShadow), standart NAFNet / U-Net taban modeli

### 4.2 Değerlendirme Metrikleri
- **Görsel Sadakat:** PSNR (↑), SSIM (↑), RMSE (↓), LPIPS (↓)
- **Downstream OCR:** Karakter Hata Oranı — CER (↓), Kelime Hata Oranı — WER (↓) *(Tesseract 5.4.0, sözlük kapalı + standart)*
- **Verimlilik:** Parametre sayısı (M), FLOPs (G), çıkarım süresi (ms/görüntü), tepe VRAM (GB)
- **İstatistiksel Doğrulama:** Eşleştirilmiş iki yönlü Wilcoxon işaretli sıra testi + %95 Bootstrap güven aralığı (en az 3 farklı rastgele tohum *seed* ortalaması)

---

## 5. Ablation (Çıkarma) Deney Matrisi

| Deney Kodu | Yapılandırma | Ölçülen Katkı |
| :---: | :--- | :--- |
| **A0** | Standart NAFNet/U-Net (doğrudan RGB tahmini + L1) | Ham derin öğrenme tabanı |
| **A1** | A0 + Log-Aydınlatma Çarpımsal Alan Dalı | Fiziksel aydınlatma formülasyonunun etkisi |
| **A2** | A1 + Kapılı Yüksek Frekanslı Karakter Dalı | Metin kenarı geri kazanımının etkisi |
| **A3** | A2 + $\mathcal{L}_{\text{Freq}}$ (FFT Kaybı) | Frekans tutarlılığının etkisi |
| **A4 (Tam Model)** | A3 + $\mathcal{L}_{\text{StrokePol}}$ (İşaretli Polarite Kaybı) | Maskesiz kenar polarite kaybının net katkısı |

---

## 6. Önerilen Depo (Repository) Dizin Yapısı

```text
PhysStroke-DSR/
├── README.md                  # Kurulum, veri indirme ve sonuç özeti
├── RESEARCH_PLAN.md           # Bu tasarım ve ilerleme belgesi
├── requirements.txt           # Sabitlenmiş PyTorch, OpenCV, Tesseract, LPIPS sürümleri
├── configs/
│   ├── base_sd7k.yaml         # Hiperparametreler, kırpma boyutu, seed, optimizer
│   └── ablation_matrix.yaml   # A0–A4 deney tanımları
├── data/                      # .gitignore içinde (veri setleri repoya commit edilmez)
│   ├── sd7k/
│   ├── kligler/
│   ├── jung/
│   └── ocr_stress_30/
├── src/
│   ├── datasets/              # PyTorch Dataset & senkronize augmentation
│   ├── models/                # Backbone, IllumFieldBranch, GatedStrokeBranch, PhysStrokeDSR
│   ├── losses/                # Charbonnier, SSIM, FFT, StrokePolarityLoss
│   └── metrics/               # PSNR, SSIM, RMSE, LPIPS, Tesseract CER/WER, Wilcoxon
├── scripts/
│   ├── 01_verify_datasets.py  # Dosya eşleşme, çözünürlük ve bozuk görüntü kontrolü
│   ├── 02_train.py            # Çoklu-seed, mixed-precision (AMP), checkpoint & W&B/CSV log
│   ├── 03_eval_visual.py      # SD7K + Kligler + Jung görsel metrik değerlendirmesi
│   ├── 04_eval_ocr.py         # Downstream OCR (CER/WER) değerlendirmesi
│   ├── 05_benchmark_speed.py  # FLOPs, parametre, ms/sayfa ve VRAM ölçümü
│   └── 06_make_figures.py     # Makale tabloları ve 300 DPI görsel karşılaştırma panelleri
└── results/                   # CSV çıktıları, istatistiksel testler ve makale figürleri
```

---

## 7. Aşamalı İlerleme Takvimi (Execution Roadmap)

### Tamamlanan Fazlar
- [x] **Faz 0 — Repo & Ortam Kurulumu:** `.venv`, PyTorch `2.14.1+cu130` (RTX 5080), `.gitignore`, GitHub reposu ve Tesseract CLI kuruldu.
- [x] **Faz 1 — Veri Seti Organizasyonu:** SD7K (`6.478` train / `760` test + `1024px` önbellek), Kligler (`300` çift) ve Jung (`87` çift) doğrulandı.
- [x] **Faz 2 — Taban Model (`A0`) & Doğrulama:** `A0_seed42` (50 epoch) tamamlandı (`31.26 dB` PSNR / `0.9711` SSIM / `7.22` RMSE / `0.0170` LPIPS).

### Aktif ve Kalan Fazlar

#### Faz 3 — Önerilen Mimari (`PhysStroke-DSR`) & Ablasyon
- [x] **Adım 3.0 — Mimari Kilit & İlk Kanıt:** `log_gain = 3.0` fiziksel kazanç tavanı doğrulandı (`A4_v4_ft_seed42` ile SD7K + Kligler + Jung'da `%99.83` SSIM galibiyeti ve Kligler OCR'da $p = 4.97 \times 10^{-4}$).
- [x] **Adım 3.1 — Temiz 50-Epoch `A4` Eğitimi (`A4_clean_seed42`):** `A0` ile birebir adil (50 vs 50 epoch) kıyaslama için sıfırdan eğitim (~2.7 saat).
  - *B Planı:* Sıfırdan 50 epoch `31.38 dB`'nin hafif altında kalırsa, `A0`'a da aynı 15 epochluk ince ayar (`lr=1e-4`) uygulanır ve makalede ana kıyaslama **65 vs 65 epoch** olarak eşitlenir.
- [x] **Adım 3.2 — Ablasyon Serisi (`A1`, `A2`, `A3` — her biri 50 epoch):** Her bileşenin tekil katkısını ölçme (~2.7 saat × 3 ≈ 8 saat; tek komutla gece kuyruğuna konulabilir).
  - *B Planı:* Herhangi bir ara modül (ör. `A3` FFT) tek başına küçük veya nötr etki gösterirse gizlenmez; makalede `StrokePolarity` ile oluşturduğu sinerji şeffafça raporlanır.
- [x] **Adım 3.3 — Nihai 50-Epoch `A4` ile Tam Görsel Kıyaslama:** SD7K (`760`), Kligler (`300`) ve Jung (`87`) üzerinde `03_eval_compare.py` (~6 dk).
- [x] **Adım 3.4 — Çoklu Tohum Doğrulaması *(İsteğe bağlı Q2 güçlendirici)*:** `A0` ve `A4` için `seed=123` ve `seed=2026` (~10.5 saat).
  - *B Planı:* Süre kısıtlıysa `seed=42` + `1.147` görüntülük eşleştirilmiş Wilcoxon testi ve `%95` Bootstrap CI ile devam edilir.

#### Faz 4 — SOTA Kıyaslama, OCR & Verimlilik
- [x] **Adım 4.0 — OCR Boru Hattı (`04_eval_ocr.py`):** SD7K (`N=325`), Kligler (`N=114`) ve Jung (`N=9`) test edildi.
- [x] **Adım 4.1 — Hız, Bellek ve FLOPs Testi (`05_benchmark_speed.py`):** RTX 5080'de `1024px` ms/görüntü, tepe VRAM (MB), Parametre (`2.17M`) ve GMACs (~30 sn).
- [x] **Adım 4.2 — Literatür SOTA Tablosu:** FSENet, BGShadowNet, BEDSR-Net, ShadowFormer vb. yöntemlerin yayınlanmış SD7K / Kligler / Jung skorlarının ve parametre sayılarının doğrulanarak tabloya alınması.
  - *B Planı:* Farklı çözünürlük veya maske gereksinimiyle raporlanan yöntemler tabloda açık dipnotla ayrılır.
- [x] **Adım 4.3 — Nihai `A4` ile Final OCR Tablosu:** Tek adil checkpoint ile SD7K + Kligler (`300`) OCR özetini kilitleme (~12 dk). *(Opsiyonel bonus: 1. makaledeki 30 sayfalık gerçek akıllı telefon setinde zero-shot stres testi.)*

#### Faz 5 — Makale Yazımı & Yayın Paketleme
- [ ] **Adım 5.1 — 300 DPI Yayın Figürleri (`06_make_figures.py`):** Mimari şema, SD7K/Kligler/Jung görsel panelleri + yakınlaştırılmış metin kesitleri, öğrenilmiş `log_gain` ve `stroke gate` fiziksel haritaları.
- [ ] **Adım 5.2 — İngilizce IMRaD Makale Taslağı (Word `.docx` / LaTeX):** Denklemler, tablolar, ablasyon yorumları ve dürüst kısıtlar (*Limitations*) bölümü.
- [ ] **Adım 5.3 — Kapak Mektubu, Highlights ve GitHub `v1.0` Yayın Etiketi.**