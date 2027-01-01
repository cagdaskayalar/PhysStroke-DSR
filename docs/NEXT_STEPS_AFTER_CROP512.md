# GPU (-Crop512Only) Bittikten Sonra Sıralı İşlem Rehberi

Bu rehber, `run_phase2_3_4.ps1 -Crop512Only` tamamlandıktan sonra tüm kalan deneyleri (Faz 3.1 + Faz 2.3) en verimli ve hatasız sırayla çalıştırmak için hazırlanmıştır.

## Adım 1 — Faz 2.4 (`512px`) Çıktısını Kontrol Et ve Commit At
`-Crop512Only` bittiğinde konsoldaki `PHASE 2.3 + 2.4 SUMMARY` bloğunu kopyalayıp sohbete yapıştır, ardından sonuçları GitHub'a yedekle:

```powershell
git add scripts/02_train.py scripts/23_eval_phase2_isolation.py scripts/24_eval_phase2_stage2_and_crop.py `
        configs/v2_phase2_512.yaml run_phase2_3_4.ps1 results/runs_v2/*/history.csv
git add -f results/eval_v2/*.json
git commit -m "v2.0 Phase 2.4 512px crop-scale ablation and Clean-461 eval"
git push origin main
```

## Adım 2 — Faz 3.1a: Klasik Harici Rakipler (`Jung Water-Filling` + `Bako BG Division`) (~2–3 dk)
GPU artık boş olduğu için LPIPS hesaplamasını `cuda` üzerinde çok hızlı çalıştırabilirsin:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_phase3_1_baselines.ps1 -ClassicalOnly -Device cuda
```
Çıktı dosyası: `results/eval_v2/phase3_classical_baselines.json`

## Adım 3 — Faz 3.1b: Açık Kaynak Derin Rakip (`DocRes`, CVPR 2024, `15.2M`) (~15–20 dk)
1. Resmi DocRes reposunu klonla ve README'deki resmi `docres.pkl` ağırlığını `external_baselines/DocRes/checkpoints/docres.pkl` konumuna indir:
```powershell
git clone https://github.com/ZZZHANG-jx/DocRes external_baselines/DocRes
```
2. Tüm 5 split üzerinde DocRes deshadowing çıkarımını çalıştır:
```powershell
foreach ($pair in @(
    @("sd7k_test",     "data/sd7k_1024/test/input"),
    @("kligler_test",  "data/kligler/test/input"),
    @("kligler_train", "data/kligler/train/input"),
    @("jung_test",     "data/jung/test/input"),
    @("jung_train",    "data/jung/train/input")
)) {
    $slug = $pair[0]; $inDir = $pair[1]
    $outDir = "results/external_preds/DocRes/$slug"
    New-Item -ItemType Directory -Force -Path $outDir | Out-Null
    python external_baselines/DocRes/inference.py --task deshadowing --im_path $inDir --out_folder $outDir
}
```
3. Aynı `[0, 1]` RGB 1024px + 461 sayfalık sızıntısız SD7K protokolünde değerlendir:
```powershell
powershell -ExecutionPolicy Bypass -File .\run_phase3_1_baselines.ps1 -EvalExternalDir -Device cuda
```
Çıktı dosyası: `results/eval_v2/phase3_external_deep_summary.json`

## Adım 4 — Faz 2.3: Stage-2 Çoklu-Seed İzolasyonu (`A2`, `A3`, `A2_pol_only` × 3 seed) (Gece Koşusu, ~14–15 saat)
`A4_seed42` zaten Adım 1'de bittiği için betik onu otomatik atlar; yalnızca `A2`, `A3` ve `A2_pol_only` (3 seed = 9 koşu) eğitilir ve `scripts/24` yeniden değerlendirilir:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_phase2_3_4.ps1 -Stage2Only
```
Çıktı dosyası: `results/eval_v2/phase2_3_4_summary.json`

## Adım 5 — Final Deney Commit & Faz 4 (Makale Revizyonu)
```powershell
git add scripts/25_eval_classical_baselines.py scripts/26_eval_external_preds.py `
        run_phase3_1_baselines.ps1 docs/PHASE3_1_LITERATURE_SD7K_TABLE.md results/runs_v2/*/history.csv
git add -f results/eval_v2/*.json
git commit -m "v2.0 Phase 2.3 Stage-2 isolation & Phase 3.1 external baselines"
git push origin main
```
Sonrasında tüm JSON özetlerini paylaştığında doğrudan **Faz 4 (makale yeniden çerçeveleme + figürler)**, **Faz 5 (Zenodo `v2.0.0`)** ve **Faz 6 (Hakem Yanıt Mektubu + final `.docx`)** aşamalarına geçeceğiz.
