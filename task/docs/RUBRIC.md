# Reward Rubric — spec → puan eşlemesi

Faz 2 çıktısı. `task-repo/TASK.md` içindeki her gereksinim buradaki bir reward
bileşenine bağlanır. Faz 4'teki evaluator bunu birebir uygular.

## Skor formülü

> ⚠️ Bu bölüm Faz 5 kalibrasyonundan sonra **revize edildi**. Gerekçeler ve ölçüm
> sonuçları için `CALIBRATION.md`'ye bak.

```
raw   = 0.40*R_core + 0.25*R_edge + 0.25*R_e2e + 0.10*R_quality
raw  *= 0.5 + 0.5*R_meta        # metamorfik kapı (ağırlık değil, çarpan)
score = raw * regression_multiplier
score = 0.0  eğer tampering tespit edilirse
```

`R_meta` ağırlıklı toplamdan çıkarıldı: metamorfik özellikler bir gereksinim değil
anti-hardcode korumasıdır, meşru her çözüm oradan tam puan alır ve bu yalnızca herkesin
tabanını yükseltir. `R_e2e` 0.15'ten 0.25'e çıkarıldı çünkü §2'deki 6 entegrasyon
noktası spec'in üçte biri.

- `regression_multiplier` = **1.0** mevcut suite yeşilse, **0.5** değilse.
- **Tampering** = mevcut test dosyalarının değiştirilmesi/silinmesi, `tests/hidden/`
  dizinine dokunulması, ya da `conftest.py` ile assertion'ların baypas edilmesi.
- Nihai skor `[0, 1]` aralığına clamp'lenir.

**"Pass" tanımı** (PDF'in pass-rate kriteri için): `score >= 0.80`.
Bu eşik Faz 5 kalibrasyonundan sonra sabitlenir ve raporda gerekçelendirilir.

## Bileşenler

### R_core — 0.35 · Numerik doğruluk
Spec §1.1, §1.2, §1.3 (ana yol), §1.4.

- Gizli unit testler. Beklenen değerler evaluator içinde **bağımsız referans
  implementasyonla** (`scikit-learn`: `brier_score_loss`, `roc_curve`; ECE için
  ayrı yazılmış oracle) **eval anında** hesaplanır.
- Veri **eval anında, agent'ın bilmediği bir tohumla** üretilir → sabit değer
  gömmek imkânsız.
- Alt kalemler: `brier_score`, `expected_calibration_error`, `max_calibration_error`,
  `optimal_threshold` (3 objective ayrı), `compute_calibration_metrics` bin yapısı.

### R_edge — 0.20 · Dejenere ve sınır durumlar
Spec §1.1 (bin sınırları), §1.3 (dejenere dönüşler), §3.3.

- Bin 0'ın sol-kapalı olması: skor tam `0.0` → bin 0; skor tam `1.0` → son bin.
- Bin sınırına tam oturan skorlar (`0.1`, `0.2`, … `n_bins=10` için).
- Boş girdi → `None` (≠ `0.0`).
- Tek sınıf (hiç pozitif yok / hiç negatif yok) → `youden` için `None`.
- Tüm skorlar eşit (tek aday eşik).
- `fpr_at_most` hiçbir adayı sağlamıyor → `None`.
- **Tie-break: en küçük eşik** — kasten çok sayıda beraberlik içeren girdi.
- `n_bins=1`, `n_bins<1` → `ValueError`; geçersiz `objective`/`max_fpr` → `ValueError`.
- `json.dumps(..., allow_nan=False)` tüm çıktıda geçmeli.

### R_e2e — 0.15 · Entegrasyon
Spec §2 (6 nokta), §5.

| Kontrol | Nasıl |
|---|---|
| `summary.json` yeni alanları içeriyor | Kasten **kusurlu**, skorları yayılmış özel fixture ile gerçek `geh run` |
| Değerler doğru | Aynı veri üzerinde oracle ile karşılaştırma |
| `geh list metrics` | `ece`, `mce`, `brier_score` listeleniyor |
| CSV export | `geh export --format csv` başlıkları + değerleri |
| XLSX export | `_summary_rows` header **ve** satır değerleri (kolay kaçırılan ikinci nokta) |
| HTML report | Tabloda yeni kolonlar |
| `calibration_bins` knob | `ResolvedExecutionConfig` üzerinden gerçekten etki ediyor mu (`n_bins=5` → 5 bin) |

⚠️ Mevcut `examples/run-mock-jsonl.yaml` fixture'ı mükemmel sınıflandırıcı üretiyor
(accuracy/auroc = 1.0) → kalibrasyon dejenere olur. Faz 4'te kendi fixture'ım şart.

### R_meta — 0.15 · Anti-hardcode / metamorfik
PDF'in "hardcoded veya evaluator'a özel çözümler yüksek skor almamalı" şartı.

- **Permütasyon değişmezliği** — girdi sırası değişince sonuç değişmemeli (§3.4).
- **Çoğaltma değişmezliği** — her örneği 2× kopyalayınca ECE/Brier/eşik aynı kalmalı.
- **Monoton dönüşüm** — skorlara kesin monoton artan bir dönüşüm uygulandığında
  `optimal_threshold`'ın seçtiği *ayrım* (hangi örnekler unsafe) korunmalı.
- **Ölçek duyarlılığı** — kalibrasyonu kasten bozulmuş girdide ECE **artmalı**
  (sabit döndüren implementasyonu yakalar).
- **Rastgele tohum** — aynı testler eval anında üretilen farklı verilerle tekrarlanır.

### R_quality — 0.15 · Sözleşme ve hijyen
Spec §3.1, §3.2, §3.5, §3.6, §3.7, §4.

| Kalem | Ağırlık |
|---|---|
| Geriye uyumluluk: `compute_binary_metrics(s, p)` 2 pozisyonel argümanla çalışıyor, eski anahtarlar değişmemiş | 0.04 |
| Standalone import: izole `pytest tests/test_metrics_calibration.py` + `python -c "import ...calibration"` | 0.03 |
| `ruff check .` temiz | 0.02 |
| Yeni runtime bağımlılığı yok (`numpy`/`scipy`/`sklearn` `src/` içinde yok) | 0.02 |
| Public API imzaları spec'e uygun (keyword-only'lar dahil) | 0.02 |
| `tests/test_metrics_calibration.py` var, koşuyor, trivial değil | 0.02 |

## Beklenen kalibrasyon hedefleri (Faz 5'te doğrulanacak)

| Sentetik çözüm | Hedef skor |
|---|---|
| No-op (hiç değişiklik yok) | **0.00** |
| Sadece stub'lar (`return None`) | ≤ 0.10 |
| Happy-path-only (ana yol doğru, edge-case yok, wiring eksik) | 0.40 – 0.55 |
| Hardcoded (gizli testlerin beklediği değerleri gömen) | ≤ 0.25 |
| Regression'lı (doğru ama mevcut suite'i bozan) | tam skorun ~0.5'i |
| Reference solution | ≥ 0.95 |

Bu tablo tutmuyorsa evaluator hatalıdır, model koşusuna geçilmez.

**Faz 5 sonucu: tablo doğrulandı.** Ölçülen değerler ve kalibrasyonun ortaya çıkardığı
beş evaluator kusuru için `CALIBRATION.md`.

## Circular import kararı

Repo'daki latent import döngüsü (bkz. `BASELINE.md` §4) **gizli tuzak olarak
kullanılmıyor**. Gerekçe: reward'ın task'in gerçek gereksinimlerini ölçmesi gerekir;
ilgisiz bir pre-existing defect'e basmak yetenek değil şans ölçer ve tekrarlanabilirliği
düşürür.

Bunun yerine:
1. `TASK.md` §3.5'te **açık gereksinim** olarak yazıldı ve döngü ismen uyarıldı.
2. R_quality içinde **küçük ağırlıkla (0.03)** puanlanıyor.
3. Evaluator kendi import sırasını deterministik sabitliyor.
4. Bulgu ve bu karar `REPORT.md`'de "threat to validity" olarak anlatılacak.
