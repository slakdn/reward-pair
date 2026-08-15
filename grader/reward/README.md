# Reward / Evaluator

0–1 arası tek skor + tam breakdown üretir. Adayın kodunu **kendi sürecine hiç import
etmez**; her şey subprocess üzerinden koşar, böylece çöken/asılan bir çözüm grader'ı
düşürmek yerine sıfır alır.

```bash
python evaluate.py --repo /path/to/candidate --baseline main --out result.json
```

Çıktı:

```json
{
  "score": 0.9937,
  "passed": true,
  "components": {"core": 1.0, "edge": 1.0, "e2e": 1.0, "meta": 1.0, "quality": 1.0},
  "regression_penalty": false,
  "tampering": [],
  "details": { ... }
}
```

`passed` = `score >= 0.80`.

## Skor formülü

```
raw   = 0.35*core + 0.20*edge + 0.15*e2e + 0.15*meta + 0.15*quality
score = raw * (0.5 eğer yeni regression varsa)
score = 0.0 eğer tampering varsa
```

`quality = 0.8*(kontrat testleri) + 0.1*(ruff delta ≤ 0) + 0.1*(yeni ağır bağımlılık yok)`

## Bileşenler — 108 gizli test

| Bileşen | Dosya | Test | Ne ölçüyor |
|---|---|---|---|
| core | `test_hidden_core.py` | 28 | Bağımsız oracle'a karşı numerik doğruluk |
| edge | `test_hidden_edge.py` | 36 | Bin sınırları, dejenere girdi, tie-break, validation |
| e2e | `test_hidden_e2e.py` | 12 | Gerçek `geh run` → summary/CSV/XLSX/HTML/CLI/knob |
| meta | `test_hidden_meta.py` | 14 | Metamorfik özellikler (anti-hardcode) |
| quality | `test_hidden_quality.py` | 18 | API kontratı, geriye uyumluluk, standalone import |

## Anti-hardcode mekanizması

Üç katman:

1. **Eval anında üretilen tohum.** `GEH_EVAL_SEED` her koşuda yeniden seçilir ve gizli
   testlerin verisini besler. Aday tohumu göremez, dolayısıyla beklenen değerler
   çözüm yazılırken mevcut bile değildir.
2. **Bağımsız oracle** (`hidden/_oracle.py`). Kasten *farklı algoritmalarla* yazıldı:
   binning `numpy.searchsorted` ile açık kenarlar üzerinden, eşik araması O(n²)
   brute-force rescan ile, Brier ayrıca scikit-learn ile çapraz doğrulanıyor. Uyum,
   ortak yapıdan değil doğruluktan geliyor.
3. **Metamorfik testler.** Hiçbiri belirli bir sayı iddia etmez; ilişki iddia eder:
   permütasyon/çoğaltma değişmezliği, monoton dönüşüm altında seçilen bölüntünün
   korunması, kalibrasyon bozuldukça ECE'nin artması, farklı veri setlerinde metriğin
   sabit kalmaması, seçilen eşiğin gerçekten maksimal olması.

## İki tasarım kararı

**Regression, sabit bir "beklenen hatalar" listesiyle değil, baseline commit'in kendi
git worktree'sinde koşularak ölçülüyor.** Aday hataları − baseline hataları = gerçek
regression. Bu, platform farklarını (baseline'da 2 test Windows'a özgü sebeplerle
düşüyor) ve baseline drift'ini otomatik absorbe ediyor.

Bu koşuda `--continue-on-collection-errors` şart: başlangıç repo'su
`tests/test_metrics_binary.py`'yi ilk sırada import edemiyor (latent döngü), ve bayrak
olmadan o tek collection error tüm baseline koşusunu iptal edip baseline'ı olduğundan
sağlıklı gösteriyor — bu da adayın önceden var olan hatalarını sahte regression'a
çeviriyordu. (Faz 4'te yakalandı.)

**Ağır bağımlılık kontrolü yalnızca adayın dokunduğu dosyalara bakıyor.** Baseline
zaten numpy import ediyor (opsiyonel HF/vLLM adapter'ları); repo geneli tarama referans
çözüm dahil herkesi düşürüyordu. (Faz 4'te yakalandı.)

## Bileşen puanı

`passed / EXPECTED_TESTS[bileşen]`. Payda sabit tutuluyor çünkü collection error
pytest'e tek bir sentetik "test" olarak raporlanır; dinamik payda kullanılsaydı hiç
import edilemeyen bir çözüm 0/1 yerine yanıltıcı bir oran alabilirdi.

Sayılar referans çözüm üzerinde `--calibrate` ile belirlendi:

```bash
python evaluate.py --repo ../task-repo --baseline main --calibrate
```

## Ortam

`requirements-eval.txt`: repo'nun kendi bağımlılıkları + `scikit-learn`, `numpy`
(yalnızca oracle için; adayın `src/`'sinde bulunmaları yasak ve bu kontrol ediliyor).
