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

- [ ] **Faz 0 — Repo & Ortam Kurulumu:** `PhysStroke-DSR` reposunu oluşturma, `.gitignore` + `requirements.txt` + `RESEARCH_PLAN.md` commit etme, GPU/CUDA/PyTorch ortamını doğrulama.
- [ ] **Faz 1 — Veri Seti Organizasyonu:** SD7K (9 GB sıkıştırılmış 2K sürümü), Kligler ve Jung veri setlerini indirme; `01_verify_datasets.py` ile eşleşmeleri ve bölünmeleri doğrulama.
- [ ] **Faz 2 — Taban Model (A0) & Hızlı Doğrulama:** Küçük bir alt kümede (ör. 200 görüntü) pipeline'ı aşırı uydurma (*overfit*) testiyle doğrulayıp tam SD7K üzerinde **A0** taban skorlarını alma.
- [ ] **Faz 3 — Önerilen Mimari (`PhysStroke-DSR`) & Ablation (A1–A4):** Her modülü kontrollü olarak ekleyip SD7K test + Jung/Kligler üzerinde kazanımı ölçme.
- [ ] **Faz 4 — SOTA Kıyaslama, OCR & İstatistik:** FSENet / BGShadowNet / BEDSR-Net çıktılarıyla görsel + OCR + hız + Wilcoxon istatistik tablosunu üretme.
- [ ] **Faz 5 — Makale Yazımı & Paketleme:** 300 DPI figürler, LaTeX/Word taslağı, kapak mektubu ve açık kaynak sürüm etiketi (`v1.0`).
