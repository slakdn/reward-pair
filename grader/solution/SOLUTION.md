# Reference Solution

`task-repo` içinde `reference-solution` dalı olarak duruyor; `reference-solution.patch`
`main` üzerine temiz uygulanır.

```bash
git checkout main && git apply solution/reference-solution.patch
```

## Değişiklik özeti — 706 satır / 10 dosya

| Dosya | Ne | Satır |
|---|---|---|
| `metrics/calibration.py` | **Yeni.** Beş public fonksiyon + `calibration_bins` yardımcısı | +362 |
| `tests/test_metrics_calibration.py` | **Yeni.** 31 test | +268 |
| `metrics/binary.py` | `n_bins` keyword-only + 5 yeni çıktı anahtarı | +35/-6 |
| `metrics/__init__.py` | Re-export | +18 |
| `exports/summary.py` | CSV fieldnames + XLSX header + XLSX satır değerleri | +9 |
| `reports/summary.py` | HTML kolonları + `cols` colspan 13→16 | +8 |
| `cli/main.py` | `AVAILABLE_METRICS` | +3 |
| `config/loading.py` | Import döngüsü kök çözümü | +7/-1 |
| `config/models.py` | `calibration_bins` knob'u | +1 |
| `execution/runner.py` | Knob'u metriklere threading | +1 |

## Üç önemli teknik nokta

### 1. Import döngüsü — tek satırlık kök çözüm

`config/loading.py` modül seviyesinde `models.catalog`'u import ediyordu; bu
`schemas → config → models → schemas` döngüsünü kapatıyor ve
`guard_eval_harness.schemas`'ı (dolayısıyla `metrics`'i) taze bir yorumlayıcıda ilk
import edilen modül olarak kullanılamaz kılıyordu. Import'u kullanıldığı fonksiyonun
gövdesine taşımak yetti. Yan fayda: `pytest tests/test_metrics_binary.py` artık izole
koşuda geçiyor (önceden collection error veriyordu).

`binary.py` ↔ `calibration.py` arasında yeni bir döngü doğuyor (calibration, binary'nin
yardımcılarını kullanıyor; binary, calibration'ın sonuçlarını gömüyor). Bunu
`compute_binary_metrics` gövdesinde lazy import ile çözdüm.

### 2. Bin sınırlarında float tuzağı

Spec bin'leri `(i/n, (i+1)/n]` olarak tanımlıyor. Naif `int(score * n_bins)` iki
şekilde yanlış: semantiği sol-kapalı yapar ve `score=1.0`'da taşar. Doğru form
`ceil(score * n_bins) - 1`, ama ikili kayan noktada `0.7 * 10 = 7.000000000000001`
ve `0.3 * 10 = 2.9999999999999996` — yani 0.7 bir üst bin'e kaçar. Çarpımı 12 basamağa
yuvarlamak sınırları geri getiriyor. Testlerde açıkça kilitlendi.

### 3. Beraberlik kuralı bedava geldi

`_sweep_points` eşikleri azalan sırada üretiyor, bu yüzden karşılaştırmayı `>=` yapmak
beraberlikte **en son**, yani en küçük eşiği tutuyor. Ayrı bir tie-break koduna gerek
kalmadı.

## Doğrulama

| Kontrol | Sonuç |
|---|---|
| `pytest tests/test_metrics_calibration.py` (izole) | 31 passed |
| Regression alt kümesi (14 dosya) | 162 passed, 31 subtests |
| | + baseline'daki 2 Windows hatası (değişmedi) |
| `import guard_eval_harness.metrics.calibration` (taze yorumlayıcı) | OK |
| ruff delta | **0** (326 → 326) |
| `geh run` → `summary.json` | ece/mce/brier_score/calibration_bins/optimal_threshold var |
| `geh list metrics` | brier_score, ece, mce listeleniyor |
| CSV / XLSX / HTML export | üçünde de yeni kolonlar |
| `execution.calibration_bins: 5` | 5 bin üretiyor |
| `json.dumps(..., allow_nan=False)` | geçiyor |

## Faz 3'te bulunan iki spec kusuru (düzeltildi, `main`'e alındı)

1. **`ruff check .` imkânsız bir şarttı.** Baseline zaten 326 hata veriyor (CI eski bir
   ruff pinliyor, ben 0.16.2 kullanıyorum). Şart "baseline'a göre **yeni** hata
   eklememek" olarak değiştirildi. Evaluator ruff sürümünü pinleyip delta ölçecek.
2. **Tanımsız oranların objective karşılaştırmasındaki davranışı belirsizdi.**
   `fpr_at_most` kısıtı, negatif örnek yokken tanımsız olan FPR'ı nasıl ele almalı?
   Kural netleştirildi: karşılaştırma ve kısıt kontrolünde tanımsız oran `0.0` sayılır,
   ama döndürülen metrik alanları yine `None` raporlar.

## Faz 4 için not

`examples/run-mock-jsonl.yaml` fixture'ı mükemmel sınıflandırıcı üretiyor (ECE 0.10,
Brier 0.01, accuracy 1.0). Mock adapter'ın iki stratejisi de (`label_echo`, keyword)
yalnızca iki farklı skor üretebiliyor (`safe_score` / `unsafe_score`), yani zengin bir
skor dağılımı mock üzerinden mümkün değil. E2E assertion'ları için **keyword stratejisi
+ kasten yanlış etiketlenmiş örnekler** içeren bir fixture yeterli: fp/fn > 0 olur,
ECE/MCE anlamlı değerler alır. Evaluator beklenen değerleri zaten `predictions.jsonl`
üzerinden oracle ile yeniden hesaplayacağı için fixture'ın dejenere olmaması yeterli.
