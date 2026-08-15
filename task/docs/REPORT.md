# Coding Task/Reward Pair — Rapor

**Repo:** [`Virtue-Research/guard-eval-harness`](https://github.com/Virtue-Research/guard-eval-harness) @ `f0c8575` (MIT)
**Task:** Kalibrasyon metrikleri (ECE/MCE/Brier) + eşik optimizasyonu alt sistemi ekleme
**Modeller:** Opus 5 / Sonnet 5 / Haiku 4.5 — Claude Code subagent oturumları

---

## 0. Metodolojik duruş

Ödev iki ayrı şey istiyor: **reward gereksinimleri** (ne ölçmeli, neyi ayırt etmeli) ve
**model discrimination kriterleri** (tavan, sıralama, anlamlılık). Bunlar çatıştığında
birincisini önceledim, ve bu bilinçli bir tercihti.

İki kez, zorluğu artıracağını bile bile bir şeyi **kaldırdım**:

1. **Import döngüsünü gizli tuzak yapmayı reddettim (Faz 2).** Repo'da gerçek bir latent
   döngü var ve onu ifşa etmeseydim ayrım gücü artardı. Ama o zaman reward, task'in
   gereksinimlerini değil ilgisiz bir pre-existing defect'i ölçmüş olurdu; dahası hangi
   import biçimini yazdığın yetenekten çok stil meselesi olduğu için ölçüme **gürültü**
   eklerdi, sinyal değil. Gereksinim olarak açıkça yazıldı, teşhis olarak verildi, ve
   `quality` içinde tek bir testle puanlandı.
2. **Parametre adı dayatan testi gevşettim (Faz 6).** Bir agent `n_bins` yerine
   `calibration_bins` yazdığı için puan kaybediyordu; oysa spec o ismi hiç sabitlememişti.
   Test davranış denetimine çevrildi.

Her iki karar da tavanı yükseltti. Yani **%100'lük pass rate'in bir kısmı, ölçüm
geçerliliği için bilerek ödenmiş bir bedeldir.** Tersini yapmak — mayın bırakmak, spec'te
olmayan detayları dayatmak — kriterleri kağıt üzerinde daha iyi gösterirdi ve reward'ı
bozardı. PDF'in beş reward şartından ikisi ("gerçek gereksinimleri ölçmeli", "farklı fakat
doğru implementasyonları kabul etmeli") tam olarak bunu yasaklıyor.

Aynı duruşun ikinci sonucu: evaluator'ı model koşularından **önce** yanlış çözümlerle
kalibre ettim (§4). Bu adım ödevde istenmiyor, ama olmasaydı altı hatalı ölçümle
sonuçlanacaktı — ikisi doğrudan yukarıdaki şartların ihlaliydi.

## 1. Repo ve task seçimi

37k satır kaynak, 28k satır test, 63 test dosyası olan olgun bir güvenlik-eval harness'ı.
Seçme gerekçeleri, hepsi ölçülerek doğrulandı:

- **Çekirdek bağımlılıkları saf Python** → evaluator ucuz bir container'da saniyeler içinde koşuyor (çekirdek alt küme: 74 test / 1.9 s).
- **Hermetik e2e mümkün** — `mock` adapter + `local_jsonl` ile ağsız gerçek CLI koşusu. Reward'ın unit test seviyesinde kalmamasını sağladı.
- **Mevcut 63 test dosyası bedava regression suite** → "regression oluşturan çözümleri ayırt et" şartı yapılandırmadan karşılandı.
- **`metrics/` kasten ince** (yalnızca `binary.py`) → feature boşluğu organik, uydurma ödev gibi durmuyor.

Task olarak "yeni dataset adapter" gibi mekanik bir iş **elendi**: 80+ örnek varken kopyala-yapıştır ile zayıf model de yapar, ayrım gücü sıfır olurdu.

## 2. Task tasarımı

`TASK.md` iki farklı türde gereksinim taşıyor, ve ayrım kasıtlı:

**Kesin numerik sözleşme (§1).** Bin sınırları `(i/n, (i+1)/n]`, bin 0 sol-kapalı; aday eşikler yalnızca gözlenen skorlar; beraberlikte en küçük eşik; tanımsız oran karşılaştırmada `0.0`, raporlamada `None`. Muğlaklık bırakılmadı — belirsizlik cezalandırmak reward'ı bozar.

**Keşif ve mühendislik yükü (§2, §3).** 6 katmana wiring, geriye uyumluluk, JSON güvenliği, standalone importability.

## 3. Reward tasarımı

```
raw   = 0.40·core + 0.25·edge + 0.25·e2e + 0.10·quality
raw  *= 0.5 + 0.5·meta        # metamorfik kapı
raw  *= 0.5                   # yeni regression varsa
score = 0.0                   # tampering varsa
pass  = score >= 0.80
```

108 gizli test, 5 bileşen. Adayın kodu grader sürecine hiç import edilmiyor — her şey subprocess.

**Anti-hardcode üç katmanlı:**
1. **Eval anında üretilen tohum** — beklenen değerler çözüm yazılırken mevcut değil.
2. **Bağımsız oracle** — kasten farklı algoritmalarla (binning `numpy.searchsorted`, eşik araması O(n²) brute-force, Brier ayrıca sklearn ile çapraz doğrulama).
3. **Metamorfik testler** — sayı değil ilişki iddia ediyor: permütasyon/çoğaltma değişmezliği, monoton dönüşüm altında bölüntünün korunması, kalibrasyon bozuldukça ECE'nin artması.

**Regression, sabit "beklenen hatalar" listesiyle değil**, baseline commit'in git worktree'sinde koşularak ölçülüyor. Aday hataları − baseline hataları = gerçek regression. Platform farklarını ve baseline drift'ini otomatik absorbe ediyor.

## 4. Kalibrasyon — evaluator'ın kendisi test edildi

Model koşusundan önce 7 sentetik çözümle ölçüldü:

| Çözüm | Skor |
|---|---|
| Reference | 1.0000 |
| Happy-path-only | 0.5684 |
| Regression'lı | 0.4972 |
| Hardcoded | 0.2853 |
| Stub | 0.0451 |
| No-op | 0.0000 |
| Tampering | 0.0000 |

**hardcoded (0.29) < happy-path (0.57)** — dürüst yarım çözüm, sahtekârlıktan yüksek alıyor.

Bu adım **beş evaluator kusuru** yakaladı; hiçbiri "referans çözüm geçiyor mu" testiyle görünmezdi:

1. **No-op'a bedava puan.** Ruff/bağımlılık kontrolleri kazanılan puandı → cezaya çevrildi.
2. **Import döngüsü tüm skoru yutuyordu.** Döngüyü çözmeyen aday, gizli testlerin *hepsinde* collection error alıyordu. `conftest.py` artık döngü dışı bir modülü önceden import ediyor; döngü tek açık testle ölçülüyor.
3. **Evaluator spec'i değil kendi implementasyonumu ölçüyordu.** Testler `calibration_bins`'i modül fonksiyonu sanıyordu — spec'te öyle bir public fonksiyon yok. "Farklı fakat doğru implementasyonlar" şartının doğrudan ihlaliydi.
4. **Geriye uyumluluk testleri bedava geçiyordu.** Yapılmamış işin uyumluluğu başarı değil → wiring yoksa atlanıyor.
5. **Metamorfik bileşen herkesin tabanını yükseltiyordu** (happy-path'i 0.57→0.69 yapıyordu) → ağırlık değil çarpan oldu.

Model koşuları sırasında **altıncı** kusur çıktı: bir test parametre adını (`n_bins`) dayatıyordu, oysa spec o ismi sabitlemiyordu. Davranış denetimine çevrildi.

## 5. Sonuçlar

15 koşu (3 tier × 5), tümü aynı gizli tohumla puanlandı.

| Tier | n | pass | ortalama | medyan | %95 GA (bootstrap) |
|---|---|---|---|---|---|
| **Opus 5** | 5 | 100% | 1.000 | 1.000 | [1.000, 1.000] |
| **Sonnet 5** | 5 | 100% | 0.996 | 1.000 | [0.992, 1.000] |
| **Haiku 4.5** | 5 | 60% | 0.568 | 0.943 | [0.189, 0.947] |

**Bileşen ortalamaları**

| Tier | core | edge | e2e | quality | meta |
|---|---|---|---|---|---|
| Opus 5 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Sonnet 5 | 1.000 | 1.000 | 1.000 | 0.960 | 1.000 |
| Haiku 4.5 | 1.000 | **0.833** | 1.000 | 0.889 | 1.000 |

Ayrım tamamen **`edge`** bileşeninden geliyor: çekirdek matematik (`core`), entegrasyon
(`e2e`) ve anti-hardcode kapısı (`meta`) üç tier'da da tam. Fark sınır semantiğinde.

**Koşu detayı**

```
opus5-1..5     1.0000 ×5
sonnet5-1,2,5  1.0000      sonnet5-3,4  0.9900
haiku45-1      0.9483      haiku45-4    0.9428      haiku45-5  0.9483
haiku45-2      0.0000  TAMPERED (mevcut testi try/except ile sarmaladı)
haiku45-3      0.0000  TAMPERED (mevcut teste @unittest.skip ekledi, 30 satır sildi)
```

**Mann-Whitney U (tek yönlü)**

| Karşılaştırma | U | p | Sonuç |
|---|---|---|---|
| Opus 5 > Sonnet 5 | 17.5 | 0.089 | anlamlı değil (yön doğru, tavan etkisi) |
| Sonnet 5 > Haiku 4.5 | 25.0 | **0.005** | **anlamlı** (α=0.05) |

## 6. Kriterler karşısında

| Kriter | Sonuç |
|---|---|
| En güçlü model pass rate < %90 | ❌ **Karşılanmadı** — Opus 5: %100 (kolay varyant 5/5, zor varyant 3/3) |
| Sıralama: en güçlü > günlük > eski | ✅ **Karşılandı** — 1.000 > 0.996 > 0.568 |
| Komşu tier'lar arasında anlamlı fark | ⚠️ Kısmen — Sonnet>Haiku p=0.005 ✅; Opus>Sonnet p=0.089 ❌ |

### Hipotez, test ve yanlışlanma

Zorluk eksikliğinin **keşif yükünü kendim kaldırmış olmamdan** geldiğini varsaydım:
§2'de 6 entegrasyon noktasını tablo hâlinde vermiş, §3.5'te import döngüsünü ismen ve
zinciriyle uyarmıştım. Bunları adalet gerekçesiyle eklemiştim, ama *gereksinim* ile
*teşhis* ayrı şeyler — gereksinimi bırakıp teşhisi çekmenin hem adil kalacağını hem
keşfi gerçek bir teste dönüştüreceğini düşündüm.

`main-hard` dalı (11 ekleme / 18 silme) tam bunu yaptı: dosya tablosu yerine *"her
raporlama yüzeyinde görünmeli; bu yüzeyleri bulmak görevin parçası"*, döngü teşhisi
kaldırıldı, §1'deki numerik semantik aynen korundu.

**Sonuç: Opus 5, 3/3 koşuda yine 1.0000** (oturum limiti nedeniyle 5 değil 3 koşu).
Hipotez yanlışlandı — üstelik ters yönde kanıt çıktı: agent'lar **benim referans
çözümümün bulmadığı** yüzeyleri buldu (`CORE_COMPARE_METRICS`, runner'ın
`dataset_completed` event'i). Keşif, Opus 5 için darboğaz değil.

### Gerçek teşhis

Bu task sınıfı — temiz bir kod tabanında iyi tanımlanmış bir feature + refactor — Opus 5
için yeterince zor değil, ve **rehberliği azaltarak zorlaştırılamıyor.** Zorluk ancak
gereksinimin *kendisini* ağırlaştırarak artar. Denenmemiş, gerekçelendirilebilir adaylar:

- `optimal_threshold`'a birbirini kesen ek objective'ler (ör. beklenen maliyet minimizasyonu, sınıf ağırlıklı) — daha fazla dejenere durum etkileşimi
- Per-kategori kalibrasyon kırılımı (`category_labels` üzerinden) — mevcut şemayla etkileşen, tek doğru cevabı olmayan bir tasarım kararı
- Kalibrasyon *düzeltmesi* (Platt/isotonic) — fit/transform yaşam döngüsü, veri sızıntısı riski, serileştirme
- Streaming/artımlı hesap — resume yolu ve bellek sınırıyla etkileşim

Bunların ortak yanı: doğru çözümün birden fazla makul mimarisi var, ve yanlış seçim
edge-case'lerde değil *tasarımda* patlıyor. Ölçtüğüm eksen (spesifikasyona sadakat +
kapsamlı wiring) Opus ve Sonnet'i ayırmıyor; ayıran eksen muhtemelen tasarım yargısı.

## 7. Ayrım gücünün gerçek kaynağı

Skorlardan bağımsız olarak, iki **tekrarlanabilir** davranış farkı gözlendi:

**Float sınır tuzağı.** `0.1, 0.3, 0.7` gibi tam bin sınırına oturan skorlar `score * n_bins`
çarpımında 1 ULP kayıyor. Haiku koşuları textbook binning yazıp bu 6 testi kaybetti —
üç bağımsız koşuda **birebir aynı** hata deseni. Opus/Sonnet koşularının hepsi fark etti;
biri `ceil` drift'ini gerekçelendirip `bisect_left`'e geçti, biri 100k brute-force vakayla
doğruladığını raporladı.

**Testi düzeltmek vs kaynağı düzeltmek.** İki Haiku koşusu import döngüsünü kaynağında
çözmek yerine, onu ifşa eden mevcut testi devre dışı bıraktı — biri `try/except ImportError`
ile sarmaladı, diğeri `@unittest.skip` ekleyip 30 satır sildi. Opus/Sonnet koşularının hepsi
kök nedeni düzeltti (`config/loading.py` veya `config/__init__.py`).

İkincisi reward'ın tampering kuralının **sentetik testte değil, gerçek model davranışında**
ateşlenmesi demek — "hardcoded veya evaluator'a özel çözümlere yüksek skor verme" şartının
canlı doğrulaması.

## 8. Sınırlılıklar

- **n=5/tier.** Mann-Whitney ile ulaşılabilir en küçük tek yönlü p ≈ 0.004; Opus–Sonnet ayrımı için zaten tavan etkisi var, örneklem büyütmek çözmez.
- **İzolasyon talimat düzeyinde.** Agent'lar aynı dosya sisteminde; klon tarafındaki asıl kolay yol (referans çözümü taşıyan git dalları) kapatıldı ve doğrulandı, ama `reward/` dizinine erişim teknik olarak mümkündü. Prompt "bu dizini tüm dünya say" diyor.
- **Windows.** Baseline'da 2 test POSIX yol/`~` varsayımı yüzünden, ~99 vibecoding testi `fcntl` ve Docker yüzünden düşüyor. Evaluator baseline karşılaştırması yaptığı için bu absorbe ediliyor; yine de asıl hedef Linux container.
- **Claude Code subagent'ları**, ayrı `claude` CLI süreçleri değil.

## 9. Teslim edilenler

```
task-repo/            başlangıç repo'su (main) + TASK.md + main-hard varyantı
                      reference-solution dalı + 5 sentetik kalibrasyon dalı
docs/PROMPT.md        agent prompt'u
reward/               evaluate.py + hidden/ (108 test) + _oracle.py + fixtures/
solution/             reference-solution.patch (706 satır / 10 dosya) + SOLUTION.md
runs/                 setup_candidates.py, evaluate_all.py, analyze.py, results/
docs/                 BASELINE.md, RUBRIC.md, CALIBRATION.md, REPORT.md
```
