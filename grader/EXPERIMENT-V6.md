# V6 — dokuz gereksinim, on bileşen, kapısız ölçüm

## Neden

v5 sonucu: cold Opus, beş bağımsız failure surface'li eşzamanlılık task'ini 13 dakikada
çözdü, 96/96, **1.0000**. Beşinci eksende de tavan.

v5'in kalibrasyonu ayrıca reward tarafında bir zaafı gösterdi:

| v5 çözümü | score | raw | ne oldu |
|---|---|---|---|
| `reference-v5` | 1.0000 | 1.000 | — |
| `synth-v5/caches-failures` | 0.8091 | 0.852 | core/consistency'den kayıp |
| `synth-v5/minimal` | 0.4216 | 0.888 | **raw 0.89**, sonra unsafe kapısı ×0.5 |
| `synth-v5/global-lock` | 0.3675 | 0.817 | edge 0.00 (re-entrancy deadlock) + kapı |

`minimal` — yeni parametreleri ekleyip koordinasyona hiç dokunmayan çözüm — ham puanın
**0.89**'unu alıyordu. Ayrımı yapan şey ağırlıklı toplam değil, tek bir ikili kapıydı.
İstenen "çok boyutlu küçük farklar" tablosu böyle çıkmaz.

## Ne değişti

**Task**: v5'in tamamı korunuyor, üstüne birbiriyle çatışan dört katman:

| | gereksinim | neden çatışıyor |
|---|---|---|
| §4 | process'ler arası tek fetch, ölen sahibi kurtarma | in-process lock yetmez; O_EXCL + heartbeat + stale reclaim gerekir, ve bağımlılık eklenemez |
| §5 | ttl + stale-while-revalidate, restart'tan sağ çıkan tazelik | tazelik diske yazılmalı, ama §10 hit path'i tek `stat` tutuyor |
| §8 | LRU bütçe, recency restart'tan sağ çıkmalı | her hit'te recency yazmak hit path'i öldürür; 0.1 s çözünürlük payı bunun için |
| §9 | eşzamanlılık altında **tam** sayaçlar | coalesced/miss ayrımı yarış içinde doğru sayılmalı |

**Reward**: on bileşen, **kapı yok** (tampering → 0 ve regression → ×0.5 dışında).

| bileşen | ağırlık | test | ölçtüğü |
|---|---|---|---|
| core | 0.10 | 34 | §2, §6, §7 tek thread |
| compat | 0.07 | 17 | §7 imza, seam, çağıranlar |
| concurrency | 0.12 | 16 | §3 in-process |
| consistency | 0.08 | 9 | §3.3 atomiklik |
| crossproc | 0.16 | 13 | §4 |
| freshness | 0.16 | 17 | §5 |
| budget | 0.13 | 17 | §8 |
| counters | 0.08 | 14 | §9 |
| edge | 0.05 | 12 | köşeler |
| perf | 0.05 | 8 | §10 |

Toplam **157 gizli test**. Hiçbiri implementasyona bakmıyor: her şey §1'in public
yüzeyinden ve §7.2'nin sabitlediği iki modül attribute'undan sürülüyor. Alt süreç
testleri bile yalnızca `cached_download`'ı çağırıp ne aldıklarını bildiriyor — lock
dosyasının adı, formatı, hatta varlığı hakkında hiçbir varsayım yok.

```
score = Σ ağırlık × bileşen
      × hygiene (ruff / yeni bağımlılık / kendi testini yazmamış: her biri ×0.95)
      × 0.5  mevcut testlerden biri regresyona uğradıysa
      → 0    mevcut testler veya grading ağacı düzenlendiyse
```

## Geçerlilik: neyi bilerek yapmadık

Rapordaki duruş korunuyor. Zorluk **iş hacmi ve etkileşim** olarak eklendi, bilgi
saklayarak değil:

- Gizli gereksinim yok: §1–§10 TASK.md'de yazılı, semptomlar `docs/datasets/
  download-cache.md`'de, hepsi `scripts/bench_download_cache.py` ile ağsız üretilebilir.
- Platform kurnazlığı yok: Windows'un `os.replace` semantiği (açık dosyanın üzerine
  rename → `PermissionError`) v5'te Opus'u 0.48'e düşürmüştü; bu bir capability farkı
  değil platform bilgisi olduğu için testler artık writer'ın yarışı kaybetmesine izin
  veriyor, yalnızca **yarım içerik görülmesini** sayıyor.
- Kırılgan tek test yok: her gereksinimin arkasında 8–17 test var, bir tanesi kaçarsa
  bileşen kısmi kredi alıyor.

## Kalibrasyon (seed 4242)

| çözüm | score | core | compat | conc | cons | crossproc | fresh | budget | counters | edge | perf |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `reference-v6` | **1.0000** | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| `synth-v6/v5-level` | **0.6148** | 1.00 | 1.00 | 1.00 | 1.00 | 0.85 | 0.06 | 0.00 | 0.00 | 1.00 | 1.00 |
| `synth-v5/minimal` | **0.5150** | 1.00 | 1.00 | 0.63 | 0.89 | 0.85 | 0.06 | 0.00 | 0.00 | 0.75 | 0.88 |

`v5-level` satırı v6'nın ne yaptığını tam olarak gösteriyor: v5'in **kusursuz** çözümü —
v5 evaluator'ında 1.0000 alan kod — burada 0.61. Kaybı tek bir kapıdan değil, üç
bileşenin sıfıra yakın olmasından geliyor. `minimal` ile arasındaki 0.10'luk fark da
gerçek: eşzamanlılık ve köşe davranışları.

Karşılaştırma için v5'te aynı iki çözüm 1.0000 ve 0.4216 alıyordu; aradaki her şey
kapının açık/kapalı olmasıydı.

## Koşu planı

```bash
py -3.11 task/runs/setup_candidates_v6.py         # tier başına 2 kopya
# her agent'a task/docs/PROMPT-v6.md, {WORKDIR} = task/runs/candidates-v6/<tier>-<n>
py -3.11 task/runs/evaluate_all_v6.py             # -> task/runs/results-v6/
```
