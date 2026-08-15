# SAI Task — Coding Task/Reward Pair

`guard-eval-harness` üzerinde bir coding agent task'i + otomatik reward'ı.

## Workspace

```
llm/
  SAI_TASK.pdf              ödev tanımı
  guard-eval-harness/       upstream referans klon (DOKUNMA — provenance için)
  .venv/                    Python 3.11 geliştirme ortamı
  task/
    task-repo/              ► DELIVERABLE: agent'a verilecek başlangıç repo'su
    solution/               ► DELIVERABLE: reference solution (Faz 3)
    reward/                 ► DELIVERABLE: evaluator (Faz 4)
    runs/                   model koşu logları + skorlar (Faz 6)
    task-repo/TASK.md       ► DELIVERABLE: task gereksinimleri (agent-facing spec)
    docs/
      BASELINE.md           Faz 0-1 ortam & baseline raporu
      PROMPT.md             ► DELIVERABLE: agent'a verilecek prompt
      RUBRIC.md             spec → reward puan eşlemesi
      CALIBRATION.md        Faz 5: sentetik çözüm ölçümleri + evaluator düzeltmeleri
      REPORT.md             ► DELIVERABLE: kısa & öz rapor (Faz 9)
```

## Task varyantı: A — Calibration & threshold-optimization metrics

`metrics/` alt sistemine kalibrasyon metrikleri (ECE/MCE/Brier) ve eşik optimizasyonu
eklenmesi + bunun config → runner → summary → CLI → report katmanlarına wire edilmesi.

## Ortam

```powershell
# geliştirme (Windows)
C:\Users\User\Desktop\llm\.venv\Scripts\python.exe -m pytest -q tests/test_runner.py ...

# evaluator hedefi: Linux, python:3.11-slim, offline
```

Baseline sağlığı, bilinen platform sapmaları ve latent circular import bulgusu için
`docs/BASELINE.md`'ye bak.

## İlerleme

- [x] Faz 0 — Ortam
- [x] Faz 1 — Baseline repo
- [x] Faz 2 — Spec + prompt
- [x] Faz 3 — Reference solution
- [x] Faz 4 — Evaluator
- [x] Faz 5 — Kalibrasyon (sentetik çözümler)
- [x] Faz 6 — Model koşuları (3 tier × 10)
- [x] Faz 7 — Analiz
- [x] Faz 8 — Ayar (main-hard koşuldu; hipotez yanlışlandı, REPORT.md §6)
- [x] Faz 9 — Rapor
