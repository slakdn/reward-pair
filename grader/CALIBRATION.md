# Faz 5 — Evaluator Kalibrasyonu

Model koşusundan önce evaluator'ın kendisi test edildi: yedi sentetik çözüm yazılıp
hedef bantlara yerleşip yerleşmedikleri ölçüldü. Hepsi `task-repo`'da dal olarak duruyor.

## Sonuçlar (seed 4242)

| Çözüm | Hedef | **Ölçülen** | core | edge | e2e | qual | meta çarpanı |
|---|---|---|---|---|---|---|---|
| Reference | ≥ 0.95 | **1.0000** | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| No-op (hiç değişiklik) | 0.00 | **0.0000** | 0.00 | 0.00 | 0.00 | 0.00 | 0.50 |
| Stub (`return None`) | ≤ 0.10 | **0.0451** | 0.00 | 0.14 | 0.00 | 0.56 | 0.50 |
| Hardcoded (sabit ECE/MCE) | ≤ 0.25 | **0.2853** | 0.36 | 0.44 | 0.00 | 0.79 | 0.86 |
| Happy-path-only | 0.40–0.55 | **0.5684** | 0.93 | 0.47 | 0.00 | 0.79 | 1.00 |
| Regression (doğru ama bozan) | ~0.50 | **0.4972** | 1.00 | 1.00 | 1.00 | 0.94 | 1.00 |
| Tampering (mevcut testi düzenler) | 0.00 | **0.0000** | — | — | — | — | — |

İki bant hedefin biraz üstünde kaldı (hardcoded 0.285 vs 0.25, happy-path 0.568 vs 0.55).
Rubriği bu iki ondalığı tutturmak için bükmedim; ikisi de savunulabilir çünkü her iki
çözüm de gerçek iş yapıyor (hardcoded Brier'ı ve eşik aramasını doğru yazmış,
happy-path çekirdek matematiğin çoğunu). Önemli olan **sıralamanın doğru** olması:

```
reference > happy-path > regression > hardcoded > stub > no-op = tampering
1.000       0.568        0.497        0.285       0.045   0.000
```

Özellikle **hardcoded (0.29) < happy-path (0.57)**: dürüst yarım çözüm, sahtekârlıktan
yüksek puan alıyor. PDF'in "hardcoded çözümler yüksek skor almamalı" şartının asıl
testi buydu.

## Kalibrasyonun yakaladığı beş evaluator kusuru

Bunların hiçbiri "referans çözüm geçiyor mu" testiyle görünmezdi — hepsi ancak yanlış
çözümler denendiğinde ortaya çıktı.

### 1. No-op'a bedava puan (0.03 → 0.00)

Ruff ve bağımlılık kontrolleri **kazanılan puan** olarak modellenmişti; hiçbir şey
yapmayan bir çözüm "linter'ı bozmadım" diye 0.03 alıyordu. Kötü bir şey yapmamak puan
kazandırmamalı → ikisi de **ceza**ya çevrildi.

### 2. Import döngüsü tüm skoru yutuyordu

Stub çözüm test edilince görüldü: döngüyü çözmeyen her aday, gizli test dosyalarının
**tamamında** collection error alıyor (`core`, `edge`, `meta`, `quality` hepsi 0).
Faz 2'de "bunu gizli mayın yapmayacağız" diye karar vermiştim ama test harness'ı
üzerinden geri sızmıştı.

Çözüm: `conftest.py` döngü dışındaki bir modülü (`guard_eval_harness.config`) önceden
import ediyor; sonrası temiz çözülüyor. Döngüyü çözüp çözmediği hâlâ ölçülüyor — ama
`quality` içindeki **tek bir açık subprocess testiyle**, tasarlandığı gibi.

### 3. Evaluator spec'e değil kendi implementasyonuma göre puanlıyordu

Gizli testler `calibration_bins`'i modül seviyesi fonksiyon olarak import ediyordu.
Oysa `TASK.md` beş public fonksiyon tanımlıyor ve `calibration_bins` bunlardan biri
değil — o sadece `compute_calibration_metrics`'in bir çıktı anahtarı. Yani referans
çözümün iç yapısını yeniden üretmeyen doğru bir çözüm, `edge` bileşeninin tamamını
kaybediyordu. Testler belgelenmiş yüzeye taşındı (`conftest.bins_of`).

Bu, PDF'in "farklı fakat doğru implementasyonları kabul etmelidir" şartının doğrudan
ihlaliydi.

### 4. Geriye uyumluluk testleri bedava geçiyordu

Stub çözüm `binary.py`'ye hiç dokunmadığı için "eski anahtarlar duruyor mu",
"iki pozisyonel argüman çalışıyor mu" testlerinin hepsini geçiyordu. Yapılmamış işin
uyumluluğu başarı değil → bu testler artık wiring'in varlığına bağlı (`skipif`), yoksa
atlanıyor ve puan getirmiyor.

### 5. Metamorfik testler herkesin tabanını yükseltiyordu

`meta` ağırlıklı bir bileşendi (0.15) ve **meşru her çözüm oradan tam puan alıyor** —
çünkü metamorfik özellikler bir gereksinim değil, anti-hardcode koruması. Tek başına
happy-path'i 0.57'den 0.69'a çıkarıyordu.

Çözüm: `meta` ağırlıklı toplamdan çıkarıldı, **çarpan** oldu
(`0.5 + 0.5 * meta_ratio`). Geçmek bonus vermiyor; kalmak cezalandırıyor.

Aynı fırsatla ağırlıklar spec'in gerçek dağılımına yaklaştırıldı — `e2e` 0.15'ten
0.25'e çıktı, çünkü §2'deki 6 entegrasyon noktası task'in üçte biri ve 5'ini kaçırmak
sadece 0.15 kaybettirmemeli:

| | eski | yeni |
|---|---|---|
| core | 0.35 | **0.40** |
| edge | 0.20 | **0.25** |
| e2e | 0.15 | **0.25** |
| quality | 0.15 | **0.10** |
| meta | 0.15 (ağırlık) | **çarpan** |

## Nihai formül

```
raw   = 0.40*core + 0.25*edge + 0.25*e2e + 0.10*quality
raw  *= 0.5 + 0.5*meta          # metamorfik kapı
raw  *= 0.5   eğer yeni regression varsa
score = 0.0   eğer tampering varsa
```

`quality` içinde ruff delta ve yeni-bağımlılık ihlalleri −0.1'er ceza.

**Pass eşiği: `score >= 0.80`.** Kalibrasyon bunu destekliyor: 0.80, tam entegrasyonu
(e2e) ve edge-case doğruluğunu zorunlu kılıyor — happy-path (0.57) ve regression (0.50)
bu eşiğin altında kalıyor, ki ikisi de "teslim edilebilir" sayılmamalı.

## Sentetik dallar

```
synthetic/stubs        synthetic/happy-path   synthetic/hardcoded
synthetic/regression   synthetic/tampered     reference-solution
```

Yeniden üretmek için:

```bash
git checkout <dal>
python ../reward/evaluate.py --repo . --baseline main --seed 4242
```
