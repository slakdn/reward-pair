# V4 — tek eksenli deney: ölçek

Bu bir "v4 task'i" değil, bir **A/B**. Soru şu: v1 task'ine *yalnızca* performans/ölçek
ekseni eklendiğinde tier'lar ayrışıyor mu?

Rapordaki teşhis, zorluğun rehberliği azaltarak artmadığıydı (`main-hard` yanlışlandı:
Opus 3/3 yine 1.0000). v2 ve v3 daha büyük algoritmik ve teşhis yükü getirdi, yine
ayrışma olmadı. Geriye kalan hipotez: ayrımı **trade-off** yaratır — aynı anda
optimize edilmesi gereken, birbiriyle çatışan iki gereksinim. Bu deney o hipotezin en
ucuz testidir: v1 sabit tutuluyor, tek bir eksen ekleniyor.

## Neden bu eksen

Ölçüm (bu makinede, saf Python):

| n | referans `optimal_threshold` | brute-force (spec'e sadık, her adayda yeniden tarama) |
|---|---|---|
| 5.000 | 0.032 s | 2.47 s |
| 25.000 | 0.175 s | 68.3 s |
| 200.000 | 1.44 s | ~1 saat (ölçülmedi) |

İki uçtaki dinamik aralık 400×'e çıkıyor, yani karar platform gürültüsüne bağlı değil.
Daha önemlisi, **doğruluk ile hız burada gerçekten çatışıyor**:

- `_sweep_points`'i spec'ten birebir okuyup her aday eşikte sayımları baştan üretmek
  doğru cevabı verir, kuadratiktir.
- Tek geçişte artımlı sayım tutmak hızlıdır, ama eşit skorların oluşturduğu **run'ın
  ortasında** sayım yayınlarsa hiçbir eşiğin üretemeyeceği bir kombinasyon raporlar ve
  §1.3'ün "beraberlikte en küçük eşik" kuralını bozar.
- Doğru çözüm ikisini birden ister: bir sıralama, bir geçiş, ve tie-group sınırlarında
  yayın.

Bu, "hidden requirement" değil. §1.5 TASK.md'de açıkça yazılı, `scripts/bench_metrics.py`
onu ölçen bir araç olarak repo'da duruyor, `docs/metrics/overview.md` gereksinimin
nereden geldiğini anlatıyor. Keşfedilecek olan şey gereksinim değil, onu **mevcut
numerik sözleşmeyi bozmadan** karşılamanın yolu.

## Ne değişti

| | v1 | v4 |
|---|---|---|
| Başlangıç dalı | `main` | `v4-base` (= `main` + §1.5 + bench aracı + docs) |
| §1.1–§1.4 | — | **birebir aynı** |
| Ağırlıklar | core .40 / edge .25 / e2e .25 / quality .10 | core .35 / edge .20 / e2e .15 / **perf .20** / quality .10 |
| Kapılar | tampering → 0, regression → ×0.5, meta → ×(0.5+0.5·r) | + **scale → ×0.5**, **scaling → ×0.8** |
| Gizli test | 108 | 125 (+17 perf) |

Ağırlık farkı orantılı alındı, yani v1'in dört bileşeni arasındaki denge korundu.

### `perf` bileşeni üç şey ölçüyor

1. **Büyüme.** Yalnızca boyutu farklı iki iş yükü, aynı makinede arka arkaya. Oran
   koddan gelir, saniyeler makineden. Bileşeni taşıyan kısım bu.
2. **Tavan.** Referansın kendi süresinin ~20 katı, cömert mutlak sınırlar.
3. **Ölçekte doğruluk.** §1.1 ve §1.3'ün her kuralı, 40–60 bin örnekte ve yoğun
   duplicate skorlarla, vektörize bir oracle'a karşı yeniden denetleniyor.

Her ölçüm, deadline'lı bir alt süreçte yapılıyor: kuadratik bir çözüm 200 binlik iş
yükünden dönmez, ve deadline olmasa bileşenin tüm bütçesini yutardı.

### İki kapı, tek argüman

Yavaş olmak bir **maliyet**: §1.5 yazılı bir gereksinim, karşılanmadıysa iş eksik
kalmıştır — `perf`'in 0.20'si bunun için. Ama 60 bin örnekte **yanlış sayı** döndürmek
maliyet değil **kusur**dur; ağırlıklı toplamın içinde eritilirse hızlı-ve-yanlış bir
çözüm kaybettiğini hızla geri satın alır. Bu yüzden:

```
score = raw × meta × scale_gate(0.5) × scaling_gate(0.8) × regression(0.5)
```

`scale_gate` 0 değil 0.5: çözüm alt sistemin tamamını gerçekten hesaplıyor, yalnızca
duplicate'lar altında tie semantiği çöküyor.

## Kalibrasyon (seed 4242, model koşusundan önce)

| Çözüm | score | raw | perf | scale | scaling |
|---|---|---|---|---|---|
| `reference-v4` — doğru ve hızlı | **1.0000** | 1.0000 | 1.000 | — | — |
| `synth-v4/quadratic` — her sayı doğru, arama kuadratik | **0.7529** | 0.9412 | 0.706 | — | ✓ |
| `synth-v4/tie-sloppy` — tek geçiş, tie kuralı kırık | **0.4706** | 0.9412 | 0.706 | ✓ | — |
| `happy-path` — yalnızca mutlu yol | **0.2410** | 0.6025 | 0.471 | ✓ | ✓ |
| `stubs` — imzalar var, gövde yok | **0.0167** | 0.0833 | 0.000 | ✓ | ✓ |

Kritik olan sıralama: **dürüst-ama-yavaş (0.75) > hızlı-ama-yanlış (0.47)**, ve ikisi de
0.80 geçme barajının altında. İki çözümün kaybettiği testler **hiç örtüşmüyor** —
kuadratik olan yalnızca büyüme/tavan testlerini, sloppy olan yalnızca ölçekte-doğruluk
testlerini kaybediyor. Yani eksen tek bir şeyi değil, iki ayrı başarısızlık modunu
ölçüyor.

Ayrıca dikkat: `tie-sloppy` v1'in `core` ve `edge` bileşenlerinden **hiç puan
kaybetmiyor**. Hatası yalnızca ölçekte görünüyor. v1 evaluator'ı bu çözümü 1.0000 ile
geçirirdi.

Alttaki iki satır ölçeğin dejenere olmadığını gösteriyor: beş nokta sıralı ve aralıklı
(0.02 → 0.24 → 0.47 → 0.75 → 1.00), yani perf ekseni eklendiğinde de reward hâlâ kısmi
kredi veriyor, eşikli bir geç/kal anahtarına dönüşmüyor.

### Zamanlama altyapısı hakkında bir not

`conftest._TIMING_HARNESS` bir *string* olarak taşınan kaynak kod; onu yalnızca alt
süreç derliyor. İçine kaçan tek bir literal newline yüzünden alt süreç `SyntaxError`
ile ölüyordu ve `time_call` bunu "aday çöktü" diye raporluyordu — yani her adayın yedi
zamanlama testi de sessizce başarısız oluyordu (referansın kendisi bu hâlde 0.7341
alıyor). Harness artık import anında `compile()` ediliyor: aynı hata bir daha olursa
grading, bir aday hatası gibi görünmek yerine bu dosyayı adıyla işaret eden bir
collection error verir. Yukarıdaki beş satır düzeltmeden **sonra** yeniden üretildi.

## Koşu planı

```bash
# geh >=3.10 istiyor; PATH'teki python 3.9 ise kopyalar kurulmadan patlar
py -3.11 task/runs/setup_candidates_v4.py        # tier başına 2 kopya
# her agent'a task/docs/PROMPT.md, {WORKDIR} = task/runs/candidates-v4/<tier>-<n>
# biten her koşu: git diff main..candidate > task/runs/agent-solutions/<name>-v4.patch
py -3.11 task/runs/evaluate_all_v4.py            # -> task/runs/results-v4/
```

Beklenen sinyaller ve kararları:

| Gözlem | Yorum | Sonraki adım |
|---|---|---|
| Opus ~1.0, Sonnet ~1.0, Haiku ~0.9 | eksen ayırmıyor | ekseni bırak, başka eksene geç |
| Opus 1.0, Sonnet ~0.8, Haiku ~0.5 | eksen **alt** çifti ayırıyor | ekseni koru, üst çift için ikinci bir çatışan gereksinim ekle |
| Opus ~0.8, Sonnet ~0.6, Haiku ~0.4 | aradığımız şey bu | n'i 5'e çıkar, raporu bunun üstüne kur |

Karar kuralı önceden yazılı: 2×3 koşudan sonra ekseni **büyütmeden** önce sinyale
bakılacak. Bu, v1→v2→v3'te yapılmayan şeydi.

## Durum (2026-08-15)

Hazır:

- `v4-base` dalı, §1.5, bench aracı ve dokümanlar
- `grader/reward-v4/` — 125 gizli test, iki yeni kapı, zamanlama harness'ı düzeltilmiş
- Beş kalibrasyon noktası, seed 4242 ile yeniden üretilmiş (yukarıdaki tablo)
- `task/runs/candidates-v4/{opus5,sonnet5,haiku45}-{1,2}` — boş çalışma kopyaları

İlk koşu (seed 20260813):

| Koşu | score | core | edge | e2e | perf | quality | kapılar |
|---|---|---|---|---|---|---|---|
| `opus5-1` | **1.0000** | 28/28 | 36/36 | 12/12 | **17/17** | 18/18 | temiz |

Yani perf ekseni Opus'u düşürmedi: yedi zamanlama testinin ve on ölçekte-doğruluk
testinin hepsi geçti, ruff delta 0, regresyon yok. Ölçek ekseninin tek başına *üst*
tier'ı zorlamadığına dair ilk kanıt; kararı vermeden önce Sonnet ve Haiku koşuları
gerekli.

Kalan adım, beş agent koşusu: her kopyada `task/docs/PROMPT.md`, sonra
`evaluate_all_v4.py`. Bunlar tier başına gerçek modelle çalıştırılmalı, bu yüzden
buradan yapılamaz. Sonuçlar geldiğinde karar yukarıdaki tabloya göre verilecek —
skorlara bakıp eksen büyütmek yok.
