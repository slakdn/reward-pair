# Faz 0–1 — Ortam ve Baseline Raporu

Tarih: 2026-08-13

## 1. Provenance

| Alan | Değer |
|---|---|
| Upstream | `https://github.com/Virtue-Research/guard-eval-harness` |
| Pinlenen commit | `f0c8575dfad2c5f2eaec169b59249609fa97697a` (2026-06-26) |
| Lisans | MIT |
| Referans klon | `llm/guard-eval-harness/` (dokunulmaz, upstream history ile) |
| Task repo | `llm/task/task-repo/` (temiz history, tek commit `4669ced`, 372 dosya) |

Task repo'nun git geçmişi kasten sıfırlandı: agent `git log` ile upstream'e ulaşamasın ve
evaluator `git diff` ile agent'ın değişikliğini pürüzsüz alabilsin diye.

## 2. Ortam

- Python **3.11.9** (`llm/.venv`) — repo 3.10+ istiyor, sistemdeki 3.9 yetersizdi.
- Kurulum: `pip install -e ".[dev,report]"` → pytest 9.1.1, ruff 0.16.2, pydantic 2.13.4,
  jinja2, pandas, datasets 5.0.1. Ağır extra'lar (`hf`, `vllm`) **kurulmadı, gerekmiyor**.
- Editable install şu an `task-repo`'yu gösteriyor.

## 3. Baseline test sağlığı

Çekirdek alt küme (evaluator'ın kullanacağı dosyalar) — **74 test, 1.94 s**. Hızlı ve offline.

| Dosya | Süre | Sonuç |
|---|---|---|
| test_runner.py | 1.8s | 30 passed |
| test_schemas.py | 0.8s | 31 passed |
| test_cli.py | 1.7s | 2 passed |
| test_cli_commands.py | 12.2s | 9 passed |
| test_exports_summary.py | 0.6s | 1 passed |
| test_registry.py | 0.9s | 3 passed |
| test_packs.py | 3.0s | 25 passed |
| test_templates.py | 0.8s | 15 passed |
| test_datasets_local_{jsonl,csv}.py | 0.9s | 12 passed |

### Bilinen sapmalar (hepsi teşhis edildi)

1. **Windows'a özgü, gerçek bug değil** — Linux'ta geçer:
   - `test_config.py::test_load_config_resolves_models` → POSIX mutlak yol (`/tmp/...`)
     Windows'ta `C:/tmp/...` olarak çözülüyor.
   - `test_benchmark_presets.py::test_run_preset_skip_existing_resolves_tilde_and_env_vars`
     → `~` HOME expansion farkı.
2. **Windows'ta import edilemiyor** — `vibecoding/oracles/secrepobench.py` POSIX-only `fcntl`
   kullanıyor; 2 test dosyası collect olmuyor. Task bu alt sisteme dokunmayacak.
3. **Vibecoding testleri yavaş/asılı** — tam suite 10+ dk sürüp takıldı (subprocess/venv
   kuruyorlar). Evaluator bunları **koşmayacak**.

➜ **Karar: evaluator Linux container'da (`python:3.11-slim`) koşacak ve sadece tanımlı
çekirdek alt kümeyi çalıştıracak.** Windows sadece geliştirme ortamı.

## 4. Kritik bulgu — latent circular import

Repo'da HEAD'de gerçek, platformdan bağımsız bir import döngüsü var:

```
schemas/__init__ → config.models → config/__init__ → config.loading
                 → models.catalog → models/__init__ → models.base → schemas  ⟲
```

`guard_eval_harness.schemas` **ilk** import edilen modül olduğunda `ImportError:
cannot import name 'AdapterCapabilities' from partially initialized module` ile patlıyor.
Tam suite alfabetik koştuğu için (`test_cli.py` önce gelip döngüyü çalışan sırada çözüyor)
bu hata normalde gizli kalıyor. İzole koşuda ortaya çıkıyor:

```
pytest tests/test_metrics_binary.py      # FAIL (collection error)
pytest tests/test_runner.py tests/test_metrics_binary.py   # PASS
```

### Task açısından anlamı

Yeni `metrics/calibration.py` de `schemas`'ı import edecek. Yani:

- Gizli testler **izole** koşulursa (`pytest tests/test_metrics_calibration.py`), naif bir
  top-level import yazan agent çöker; döngüyü fark edip lazy/TYPE_CHECKING import ya da
  doğrudan `schemas.core` kullanan agent geçer.
- Bu **yapay olmayan, doğal bir ayırıcı**: güçlü modelin fark edeceği, zayıf modelin
  göremeyeceği türden bir tuzak. Faz 2'de task spec'ine dahil edilecek.
- Reference solution bu tuzağı çözmek zorunda; Faz 3'te doğrulanacak.

## 5. E2E hermetik koşu — doğrulandı

```
python -m guard_eval_harness run --config examples/run-mock-jsonl.yaml
```

16 örnek, **ağ erişimi yok**, saniyeler içinde şunları üretiyor:
`manifest.json, summary.json, report.html, resolved-config.json, resume-signature.json,
datasets/mock_jsonl/{predictions.jsonl,metrics.json,dataset-manifest.json}`

`summary.json` içindeki `datasets[].metrics` bloğu bugün şunu içeriyor:
`count, tp, tn, fp, fn, accuracy, precision, recall, f1, fpr, fnr, auroc, auprc,
threshold_sweep[]` — yeni kalibrasyon alanlarının ekleneceği yer burası.

⚠️ **Uyarı (Faz 4 için):** mevcut mock fixture mükemmel sınıflandırıcı üretiyor
(accuracy/auroc/auprc = 1.0). Kalibrasyon metrikleri bunun üzerinde dejenere olur.
E2E assertion'ları için skorları yayılmış, kasten kusurlu kendi fixture'ımı yazmalıyım.

## 6. Faz 0–1 durum

- [x] Python 3.11 venv, bağımlılıklar kurulu
- [x] Baseline test sağlığı ölçüldü, tüm sapmalar teşhis edildi
- [x] Çekirdek alt küme hızlı (<30 s) ve offline olduğu doğrulandı
- [x] E2E hermetik koşu doğrulandı
- [x] `task/` workspace iskeleti + temiz history'li `task-repo`
- [ ] Faz 2: TASK.md + PROMPT.md (sırada)
