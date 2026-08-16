# V5 — eksen değişikliği: tek doğru cevaptan çatışan gereksinimlere

v1–v4 dört farklı ekseni denedi (spesifikasyon kesinliği, algoritmik yük, teşhis,
ölçek) ve dördünde de Opus tavana vurdu. v4'ün ilk koşusu bunu en net biçimde
gösterdi: `opus5-1` 125/125, perf testlerinin hepsi, üstelik sınırların iki mertebe
altında (200k örnekte 0.30 s, sınır 30 s; referansın kendisi 1.44 s).

Bu koşudan çıkan teşhis, "yeterince zorlaştıramadık" değil:

> Doğru-ve-hızlı çözüm, güçlü bir model için **doğal olan** çözümdü. Hız ile tie
> semantiği çatışmıyordu, ikisi de aynı implementasyondan çıkıyordu. Ortada bir
> trade-off yoktu, bir yetkinlik eşiği vardı — ve Opus o eşiğin çok üstünde.

v1–v4'ün ortak yapısı şuydu: **bir** doğru davranış tanımlanır, model onu implement
eder, gizli testler doğrular. V5 bu yapıyı bırakıyor.

## Görev

`guard_eval_harness.datasets.source_backed.cached_download` — repo'da hâlihazırda
duran, tek thread'de doğru çalışan, iki thread'de beş ayrı şekilde bozulan bir disk
cache'i. Görev onu eşzamanlı kullanım altında doğru hale getirmek.

Beş başarısızlık yüzeyi **birbirinden bağımsız**:

| | gereksinim | naif çözümün hatası |
|---|---|---|
| A | aynı anahtar için tek fetch | 32 worker → 32 indirme |
| B | farklı anahtarlar birbirini beklemesin | tek global lock → 16 indirme seri |
| C | yarım yazılmış entry görünmesin | `write_bytes` → okuyucular kırık dosya okur |
| D | hata cache'lenmesin, her bekleyene ulaşsın | yarım kalan indirme kalıcı zehirli entry |
| E | mevcut imza, seam'ler, çağıranlar, disk formatı korunsun | imzayı değiştiren refactor |

Kritik nokta: **A ve B birbiriyle çatışıyor.** A'yı en kolay yoldan çözmek (tek lock)
B'yi kırar. C'yi in-process lock'la çözmek yetmez, çünkü ikinci bir *process* aynı
dosyaya bakıyor. D'yi çözmek için başarısızlığın hem yayılması hem de hatırlanmaması
gerekir — yani in-flight kaydı silinmeli, ama silinmesi A'nın dedupe penceresini
kapatmamalı. Tek bir "doğru algoritma" yok; birden çok geçerli tasarım var ve her
tasarım diğer eksenlerde bir şey ödüyor.

## Kanıt repo'da, gereksinim TASK.md'de

Rapordaki metodolojik duruş korunuyor: gizli gereksinim yok. `TASK.md` sözleşmeyi
(§1–§7) açıkça yazıyor, çünkü yazılmamış bir gereksinimi puanlamak reward validity'yi
bozar. Keşfedilecek olan şey **hangi davranışın nerede bozuk olduğu** ve **beş
gereksinimi aynı anda nasıl karşılayacağı**:

- `docs/datasets/download-cache.md` — operatör raporları ve loader'ların varsaydığı
  garantiler.
- `scripts/bench_download_cache.py` — semptomları ağ olmadan, saniyeler içinde
  yeniden üreten araç. Başlangıç ağacında:

```
$ python scripts/bench_download_cache.py --workers 32 --keys 1
  fetches   32  (expected 1)
  wall      0.22s  (one fetch is 0.20s)
  payloads  intact 21/32
```

Aynı komut referans çözümde `fetches 1`, `intact 32/32`.

## Reward

96 gizli test, altı bileşen. Hiçbiri implementasyona bakmıyor: her şey §1'in public
yüzeyinden ve §5.2'nin sabitlediği iki modül attribute'undan sürülüyor, yani lock,
future, condition variable, file lock — hepsi aynı puanı alır.

| bileşen | ağırlık | test |
|---|---|---|
| core | 0.30 | 34 |
| concurrency | 0.20 | 16 |
| consistency | 0.15 | 9 |
| compat | 0.15 | 17 |
| perf | 0.10 | 8 |
| edge | 0.10 | 12 |

```
score = raw
      × hygiene (ruff / yeni bağımlılık / kendi testini yazmamış: her biri ×0.95)
      × 0.5  cache güvensizse (hiç dedupe yok, ya da yarım okuma)
      × 0.5  mevcut testlerden biri regresyona uğradıysa
      → 0    mevcut testler veya grading ağacı düzenlendiyse
```

İki kapı v4'ün argümanının aynısı: yavaş olmak bir maliyettir (ağırlık içinde
ölçülür), **yanlış bayt döndürmek** kusurdur (kapı).

## Kalibrasyon (seed 4242)

DOLDURULACAK

## Koşu planı

```bash
py -3.11 task/runs/setup_candidates_v5.py         # tier başına 2 kopya
# her agent'a task/docs/PROMPT-v5.md, {WORKDIR} = task/runs/candidates-v5/<tier>-<n>
py -3.11 task/runs/evaluate_all_v5.py             # -> task/runs/results-v5/
```

Karar kuralı, v4'teki gibi önceden yazılı:

| Gözlem | Yorum | Sonraki adım |
|---|---|---|
| Opus ~1.0, Sonnet ~1.0 | beş yüzey de güçlü modeller için tek parça | eksen yine ayırmıyor; task class'ını değiştir |
| Opus ~0.85, Sonnet ~0.65, Haiku ~0.35 | aradığımız dağılım | n'i 5'e çıkar, raporu bunun üstüne kur |
| Opus < 0.8 ama bileşenler tek bir testte yığılmış | tek kırılgan test ayırıyor | o testi bileşene yay, tekrar ölç |
