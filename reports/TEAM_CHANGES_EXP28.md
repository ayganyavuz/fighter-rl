# Takım eğitiminde yapılan değişiklikler (Exp 28 hazırlığı, 2026-11-30)

Durum: **kod yazıldı ve yerelde test edildi. Takım eğitimi henüz başlatılmadı** (Sample Factory yerelde kurulu değil), yani
aşağıdakilerin hiçbirinin sonucu daha iyileştirdiği ölçülmedi.

Karşılaştırma noktası Exp 25 (T1–T4 takım müfredatı). Aşamalar ve adım bütçeleri aynı kaldı; 1v1 payı (bölüm 1.5),
zaman cezası (bölüm 3.1), başlangıç geometrisi ve türleri (bölüm 4) değişti.

## 1. Eğitim düzeni (commit `c46dcef`, `c656a8a`)

### 1.1 Takım girişleri her aşamada sıfırlanıyordu
- **Sorun:** ek düşman ve dost girişlerinin ilk katman ağırlıkları, başlangıç modeli olan her takım koşusunda
  sıfırlanıyordu. Bu yalnız 1v1 modelinden geçişte doğru; T2–T4'te bir önceki aşamanın öğrendiği siliniyordu.
  (Koddan okundu; eğitilmiş ağırlıklar incelenmedi.)
- **Değişiklik:** `team.zero_team_inputs` ayarı. T1'de `true`, T2–T4'te `false`. Varsayılanı yok, yazılmazsa eğitim
  başlamaz.

### 1.2 Kör rakip takımlar
- **Sorun:** çapa rakipler takım girişleri sıfırlanmış uçuyordu. İki kırmızı birbirini göremeyip çarpışıyordu; T4'ün
  sayıca üstün senaryolardaki kazancının büyük kısmı buradan geliyordu.
- **Değişiklik:**
  - Takımda eğitilmiş çapalar (E22@100M, Exp 25 T3 ve T4) olduğu gibi uçar, her takım boyutunda (`red_team_anchor_paths`).
  - 1v1 çapaları yalnız tek kırmızıya karşı (`red_single_anchor_paths`): c1s1 final (başlangıç modeli), 24.9f final,
    E24.3@50M (Exp 25'in başlangıç modeli), E21 (başka soy). Zayıf rakip ihtiyacını botlar karşıladığı için E24.3
    Stage 1.2 finali çıkarıldı. 24.8.3, 24.7, 24.4b finalleri ve E22@100 değerlendirme için dışarıda tutuldu.

### 1.3 Eski aşamalar ligden düşüyordu
- **Sorun:** her aşamada lig yalnız o aşamanın snapshot'larından oluşuyordu.
- **Değişiklik:** önceki aşamaların snapshot'ları da çekilir (`red_history`). Aşama k'nin ağırlığı k²: yeni aşamalar
  daha sık gelir.

### 1.4 Rakip karışımı ve başlangıç modeli
| Aşama | lig | çapa | bot |
|---|---|---|---|
| T1 | %55 | %30 | %15 |
| T2 | %62.5 | %25 | %12.5 |
| T3 | %70 | %20 | %10 |
| T4 | %77.5 | %15 | %7.5 |

- İleri aşamalarda geçmişli lig zaten çeşitlilik verdiği için çapa ve bot payı azaltıldı (Exp 25: 50 / 35 / 15).
- T1, E24.3@50M yerine son 1v1 modelinden (Exp 24.9f-c1s1) başlar.

### 1.5 1v1 payı

- **Sorun:** Exp 25'te 1v1 galibiyeti 62'den 45'e düştü. 250M adımın yalnız ~%4'ü 1v1 örneğiydi (tek mavi olduğu
  için örnek payı bölüm payından düşük); T3 ve T4'te %3'ün altında. T4'ün %6.25'i T3'ün %5'inden fazlaydı, ama bu yalnız
  "diğerleri eşit" kuralından geliyordu.
- **Değişiklik:** 1v1 bölüm payı T3'te %5 → %10 (diğerleri orantılı küçüldü), T4'te %6.25 → %12.5 (3v3 %50 → %45,
  kalan yedi senaryo eşit, ~%6.1). T1 (%20) ve T2 (%10) aynı. Sayılar denenmemiş seçimler.

### 1.6 Temiz galibiyet
`eval_team.py` artık kırmızı-kırmızı çarpışması olan bölümleri ayrıca sayıyor ("clean win"). `yol:team` yazılan kırmızı
model sıfırlanmadan uçar. Kazancın rakibin hatasından gelip gelmediği böyle görülür.

### 1.7 Hedef değişince gözlem geçmişi (Exp 28 sonrası, 2026-12-11)

- **Sorun:** hedef değişince (10–20 sn'de bir ya da hedef ölünce) gözlem oluşturucu sıfırlanıyordu. Hem hedef hem
  **kendi** geçmişimiz siliniyor, eksik eski kareler (lag 50 = 3.3 sn, lag 100 = 6.7 sn) şimdiki kareyle
  dolduruluyordu; model bunu "son 6.7 sn hiçbir şey değişmedi" diye görüyordu. Tek kırmızılı maçlarda (1v1, T1) hiç
  olmuyor, birden çok kırmızıyla oluyor.
- **Ölçüm** (yerelde, Exp 28 kuralları, iki tarafta E25 T4, senaryo başına 20 bölüm): mavi adımlarının lag 100'ü
  bozuk olanı 3v3'te %21, 3v2'de %15, 2v2'de %12 (lag 50: %11 / %7 / %6). Değişimlerin ~%75'i zamanlayıcıdan, ~%25'i
  hedefin ölmesinden. Aşama karışımıyla T2'de adımların ~%9'u, T4'te ~%12'si. Gerçek ama orta büyüklükte bir kusur; T2'deki
  düşüşü tek başına açıkladığını gösteren bir kanıt yok.
- **Değişiklik:** ortam her adımın sonunda bütün canlı uçakların durumunu saklar (son 101 adım). Hedef değişince yeni
  hedefin geçmişi bu kayıtlardan, sanki baştan beri hedefmiş gibi yeniden hesaplanır (kendi kareleri de, çünkü enerji
  farkı hedefe göre; yaklaşma ve ATA değişim hızları dahil). Ek düşman ve dost yuvalarının hız değerleri artık
  silinmiyor. Gözlemin yapısı (308) değişmedi; 1v1 ve tek kırmızılı maçlar birebir aynı. Eski biçimli (v2 öncesi)
  kırmızı politikalarda eski davranış (sıfırlama) duruyor.
- **Ayara bağlı değil**, kodda: her takım koşusu, `eval_team`, `watch_team` ve commander etkilenir. Exp 28 bu
  düzeltmeden önce eğitildi.
- **T2b** (`exp28_team_t2b`): T2'nin aynı config'le, aynı T1 finalinden düzeltilmiş kodla tekrarı; tek fark bu
  düzeltme. Hipotez: düşüşün nedeni buysa T2b'nin finali sabit değerlendirmede (1v1 ve 3v3) T1'in seviyesinde kalır,
  T2'nin finali gibi düşmez (genelde T1 67.0, T2 61.4). T2b de T2 kadar düşerse neden başka yerdedir. Tek seed; birkaç
  puanlık farklar gürültü sayılır.

## 2. Vuruş kuralı: ortak hasar (`shared_damage`)

**Sorun:** her (atan, hedef) çiftinin ayrı sayacı vardı. İki mavi aynı kırmızıya aynı anda ateş etse de sayaçlar
toplanmıyor, hedef tek uçağın sayacı 5'e ulaşınca düşüyordu. Gerçekte hasar birikir.

**Yeni kural**
- Her uçağın tek bir hasarı var; konideki her atan, hedefin görünen alanı kadar ekler. Toplam 5 olunca düşer.
- Hiç isabet olmayan adımda toplam 1 azalır, herkesin payı orantılı küçülür.
- Tek atan varsa eski kuralla aynıdır; 1v1 değişmez.
- Kırmızılar için de aynı. Sayıca az olmak bu yüzden zorlaşır.

**Ödül**
- Vuruş ödülü (+300) katkıya göre bölünür: 5'in 3'ünü yapan 180, 2'sini yapan 120.
  - Son vurana vermek "vuruşu kapmayı", herkese tam vermek aynı hedefe yığılmayı aşırı kârlı yapardı.
- Katkısı olmayan canlı maviler eskisi gibi +50 takım payı alır.
- Katkısı olan ama payı 50'nin altında kalan, 50'ye tamamlanır. Yoksa az vuran, hiç vurmayandan az kazanırdı.
- Hasar verip o arada düşen mavinin payı ödenmez, kimseye de dağıtılmaz.
- O adımda yere çakılan, çarpışan veya sınır dışına çıkan mavinin atışı sayılmaz (eskisi gibi).
- Mavinin vurulma cezası (−300) aynı.

**Karşılıklı vuruş:** bir mavi, kendisinin de vurduğu kırmızı(lar) tarafından aynı adımda düşürülürse berabere sayılır:
o mavinin payı geri alınır, vurulma cezası yoktur. Düşen kırmızıya başka katkıcı varsa onların payı kalır. O adımda
hayatta kalan başka bir kırmızı da isabet ettirdiyse normal vurulmadır.

## 3. Ödül değişiklikleri (birden fazla düşman / uçak)

| Terim | Eski | Yeni | Ayar |
|---|---|---|---|
| Atış bölgesi ödülü | yalnız atanan hedef | hedef (tam) + 0.25 × hedef dışındakilerin **en iyisi** | `offtarget_wez: 0.25` |
| Tehlike cezası | yalnız en tehlikeli düşman | en tehlikeli (tam) + 0.5 × diğerleri | `danger_others: 0.5` |
| Yakınlık / çarpışma uyarısı | yalnız en kötü uçak | en kötü (tam) + 0.25 × diğerleri (dostlar dahil) | `proximity_others: 0.25` |

**Sebepler**
- **Atış bölgesi:** hedef olmayan düşman vurulabiliyordu (+300) ama oraya yönlendiren ara ödül yoktu. Yalnız en iyisi
  sayılır; toplansaydı model iki düşmanın arasında durarak ödül biriktirebilirdi. Konum, enerji ve yatış terimleri
  yalnız hedefte kaldı, model iki hedef arasında kararsız kalmasın diye.
  Not: atış bölgesi ödülü yalnız 3°'lik koniyi değil, burun 20° içindeyken verilen küçük yönlendirme kısmını da içerir.
- **Tehlike:** iki uçağın nişan alması birinden tehlikelidir, ortak hasarla hasarları da toplanıyor. Tam toplama yerine
  0.5, modelin aşırı çekingen olmaması için.
- **Yakınlık:** en acil kaçınma en kötü uçağınki, ama ikinci bir uçağa yaklaşmak da bedava olmamalı. Ortak hasar aynı
  hedefe yığılmayı artırabileceği için de gerekli.

0.25 / 0.5 / 0.25 **denenmemiş seçimlerdir**, bir ölçümden gelmiyor.

### 3.1 Zaman cezası × 0.4

**Sorun:** 1v1'de zaman aşımı (180 sn) vurulmayla eşit fiyatlanmıştı (−300). Takım maçı 450 sn olunca denk durumda
zaman aşımı −600'e çıktı; 1v3 dışında her senaryoda berabere kalmak vurulmaktan (−300) ve çarpışmaktan (−400) pahalıydı.
Model berabere kalmaktansa ölmeyi tercih edebilirdi.

**Değişiklik:** `time_penalty` 2.963 → 1.185 (× 0.4), yalnız Exp 28 yaml'larında; sayı oranıyla çarpma aynen duruyor.

| Zaman aşımı, mavi başına | Önce | Sonra |
|---|---|---|
| 3v1 | −1600 | −700 |
| 2v1 | −1100 | −500 |
| 3v2 | −850 | −400 |
| 1v1, 2v2, 3v3 | −600 | −300 (= vurulma) |
| 2v3 | −433 | −233 |
| 1v2 | −350 | −200 |
| 1v3 | −267 | −167 |

1v3'e özel sıfır ceza ya da oyalama ödülü konmadı (kullanıcıyla karar): pozitif zaman ödülü pasifliği ve kaçmayı
ödüllendirir.

## 4. Başlangıç geometrisi (1v1'deki Exp 24.9)

**Sorun:** 1v1'de yaptığımız geometri çeşitliliği takıma geçmiyordu. Karışık eşleşmede savunma çifti hep tam arkadan
7300 ft'ten başlıyordu; 1v1'de bu başlangıcın neredeyse baştan kaybedildiği görülmüştü (Exp 24.9). Takımın alt modeli
(c1s1) yeni geometriyle eğitildi.

| | Önce | Sonra |
|---|---|---|
| Offensive / defensive mesafe, karışık eşleşme | 7300 ft | 7000–20000 ft |
| Offensive / defensive mesafe, formasyon | 6000–18000 ft | 7000–20000 ft |
| Neutral mesafe, karışık eşleşme | 14600 ft | 10000–20000 ft |
| Neutral mesafe, formasyon | 18000–90000 ft | 10000–40000 ft |
| Rakibin tam ön / arkadan sapması | 0° | ±30° |
| Yön sapması (`ic_noise.yaw_deg`, Exp 28) | ±15° | ±20° |
| Formasyonda yön sapması kime | takıma ±15° + uçak başı ±15° | yalnız takıma ±20° (takım içinde ±3°) |
| Formasyonda irtifa / hız farkı, uçak başı | ±%25 | ±%3 (takım bütün olarak ±%25) |
| random / offensive / neutral / defensive | 55 / 10 / 15 / 20 | 35 / 15 / 25 / 25 |

- Formasyon formasyon gibi başlasın: uçak başı gürültüyle aynı takımın burunları 30–40° ve irtifaları binlerce ft
  ayrışıyordu. Artık sapmayı takım bütün olarak alıyor; iki takım ayrı ayrı çektiği için de kimse hep tam arkadan 0°
  görmüyor. ±%3 denenmemiş bir seçim.
- Enerji avantajı başlangıcında iki takım aynı irtifa ve hızdan başlar, sonra bir takıma avantaj eklenir; takım başı
  ±%25 olsaydı avantaj tersine dönebilirdi.
- Uçak başı ±%25 / ±20° yalnız karışık eşleşmede ve formasyonsuz "random" yerleşimde uygulanır.
- Karışık eşleşmenin "random" geometrisi (5000–30000 ft, her yön) ve formasyonsuz "random" yerleşim değişmedi.
- Formasyon neutral'ın 90000 ft'lik üst ucu bilinçliydi (`TEAM_TRAINING_DESIGN.md`: takımlar 3–15 nm arası), ama
  400 kt'ta karşılaşmaya kadar ~67 s boş uçuş demekti; uzaktan atış silahı yok ve 1v1 neutral başlangıçları
  10000–20000 ft. Aralık 10000–40000 ft yapıldı.
- **Bu değişiklik ayara bağlı değil**, koda yazıldı (kullanıcı kararı: Exp 25'in aynen tekrarlanması gerekmiyor).
  Exp 22 / 25 config'leri, `eval_team`, `watch_team` ve commander artık yeni geometriyle başlar. Yön sapması
  ±20° yalnız Exp 28 yaml'larında; diğer config'ler kendi değerini kullanır.

### 4.1 Kıskaç başlangıcı (yeni başlangıç türü)

**Neden:** takım dövüşünün kendine özgü durumu bir uçağın iki ya da üç düşman tarafından arkadan sıkıştırılması.
Ortadaki uçak birine dönerse diğerine sırtını verir; saldıran taraf için de hedefi farklı yönlerden sıkıştırmak klasik
taktik ve ortak hasarın ödüllendirdiği şey. Karışık eşleşme bunu yalnız tesadüfen ve iki saldıranın burnu ortadakine
dönük olmadan üretiyordu.

| | Değer |
|---|---|
| Başlangıç türleri | formasyon %40, karışık eşleşme %30 (önce %40), enerji %20, **kıskaç %10** |
| Ortadaki uçak | mavi ya da kırmızı, ikisi de mümkünse yarı yarıya; rastgele yöne uçar |
| Saldıran sayısı | 2; saldıran tarafta 3 uçak varsa yarı yarıya 2 veya 3 |
| Saldıranların yeri | ortadakinin kuyruğundan en fazla ±110°, her biri 7000–20000 ft |
| Saldıranların burnu | ortadakine dönük; üstüne uçak başı ±20° yön sapması (karışık eşleşmedeki gibi) |
| 2 saldıran | aralarında 50°–180° |
| 3 saldıran, hepsi ayrı yönden (yarı yarıya) | her ikisi arasında en az 50° |
| 3 saldıran, 2 + 1 (yarı yarıya) | ikili aralarında en fazla 20° (birlikte uçan çift), tekli ikilinin ortasından en az 70° |
| Diğer uçaklar | karışık eşleşme gibi çiftlere; artan biri yerleşmiş bir düşmana bağlanır |
| İrtifa / hız | uçak başı ±%25, karışık eşleşmedeki gibi |

- Açılar kuyruğun etrafından ölçülür. ±110°: saldıranlar arkada ya da en fazla kanat hizasının biraz önünde; önden
  gelen olursa kıskaç değil kafa kafaya olur.
- **Ortadaki uçağın saldıranlara doğru uçtuğu sürüm yok** (kullanıcıyla karar): kafa kafaya başlangıçlar formasyon ve
  karışık eşleşmenin neutral'ında zaten var, alan kuralıyla önden atış da çok yavaş.
- Senaryoya göre: 2v1 / 3v1'de yalnız kırmızı ortada, 1v2 / 1v3'te yalnız mavi; 1v1'de kıskaç olmaz, karışık eşleşmeye
  düşer.
- Kıskaç yalnız Exp 28 yaml'larında açık (`ic_mix.pincer`). `eval_team` de artık her senaryoda kıskaç başlangıcını
  ayrıca dener (1v1 hariç); değerlendirme bu yüzden yaklaşık üçte bir uzar.
- ±110°, 50°, 20°, 70°, %10 ve yarı yarıya paylar denenmemiş seçimlerdir.

## 5. Ayarlar ve geriye uyumluluk

- Bölüm 2 ve 3'ün ayarları `team:` bloğunda; varsayılanları kapalı. Exp 22 ve Exp 25 config'lerinde kurallar ve
  ödüller eskisi gibidir (başlangıçlar değil, bölüm 4).
- Yalnız `exp28_team_t1..t4.yaml` açar.
- Yeni istatistikler: `blue_shared_kills`, `red_shared_kills` (2 veya daha fazla katkıcılı vuruşlar). TensorBoard'da
  `team/` altında ve `eval_team` raporunda.
- **Eski sonuçlarla kıyas:** kurallar değiştiği için Exp 28 sayıları Exp 25 tablolarıyla doğrudan karşılaştırılamaz.
  Eski modeller de Exp 28 config'iyle yeniden test edilmeli.

## 6. Değişmeyenler ve açık konular

- **+100 takım primi** kırmızılar birbiriyle çarpışsa da veriliyor (şimdilik böyle).
- **Commander** (`commander/env.py`) yeni dört ayarı env'e geçirmiyor. Şu anki commander config'leri `exp25_team_t1`
  kullandığı için etkilenmiyor; Exp 28 kurallarıyla eğitilecekse eklenmeli.
- `watch_team.py`'daki "kill" göstergesi ortak hasarda hedefin toplam hasarını değil, o uçağın kendi payını gösterir.

## 7. Testler

`test_exp28_team`, `test_team_dogfight`, `test_exp25_team`, `test_team_nvn` yerelde geçti (Windows'ta symlink yerine
kopya, yerelde olmayan checkpoint'ler yerine başka bir modelle). Yeni testler: hasarın toplanması ve azalması, ödülün
bölünmesi ve 50'ye tamamlama, karşılıklı vuruş, kırmızıların ortak hasarı, yeni ödül terimleri, ortak hasar açıkken
1v1'in eskiyle aynı olması, başlangıç geometrisinin aralıkları ve payları.

## 8. Başlatmadan önce

Cluster'da gerekenler: `eval_pool/targets/` altında `e22_100M`, `e25_t3_final`, `e25_t4_final`, `e24_3_s14_50M`, `e21_s14`;
`train_dir/` altında `exp24_9f_c1s1_stage1_4_pfsp_switch_rollback_t0/final_policy.pt` (T1'in başlangıcı ve 1v1 çapası),
`exp24_9f_stage1_4_pfsp_switch_rollback_t0/final_policy.pt`.

## 9. Exp 28 sonuçları ve Exp 29 tasarımı (takımda geri sarma, PFSP, switching)

Durum: **tasarım kullanıcıyla kararlaştırıldı (2026-12-13); kod yazıldı ve yerelde test edildi
(`test_exp29_team.py` 13/13, eski takım ve PFSP testleri de geçiyor; gerçek ortam ve `eval_team` hücreleriyle duman testi).
Cluster'da çalıştırıldı (2026-12-13 / 14, iş 592595); sonuçlar 9.12'de.**

### 9.1 Neden yeni bir tasarım
- **Exp 28 değerlendirmesi** (`eval_results/exp28_team_eval.*`, 9 senaryo × 4 başlangıç türü, sabit rakipler): genel
  galibiyet T0 65.5, **T1 67.0**, T2 61.4, T3 61.8, T4 61.1. T1'den sonraki her aşama T0'ın altında; T4 − T0 = −4.4 puan
  (SE 0.9). 1v1 80 → 70, 3v3 78 → 71. Exp 25'in temiz ölçümüyle aynı desen: takım müfredatı T1'den sonra sabit
  rakiplere karşı bir şey kazandırmıyor.
- **T2b** (bölüm 1.7, gözlem geçmişi düzeltilmiş T2) eski T2 ile aynı: T2b − T2 = +1.0 (SE 1.0). Düzeltme doğru ama
  sorunun kaynağı değil (`eval_results/exp28_t2b_eval.*`).
- **Aşama içi sürüklenme:** iki bağımsız T2'de de 15M anlık görüntüsü T1 seviyesinde (T2@15M − T1 = −1.1, SE 0.8), final
  ondan açıkça kötü (T2@15M − T2 = +4.0, SE 0.9). Eğitim eğrilerinde ~25M'den sonra 3v3 ve çapalara karşı galibiyet
  düşüyor, bölümler uzuyor (47 → 62 s). 1v1'de (Exp 24) gördüğümüz geç dönem sürüklenmesine benziyor; 1v1'de buna karşı
  geliştirdiğimiz araçların (geri sarma, PFSP, switching) hiçbiri takım eğitiminde yoktu.
- **Eğitim eğrileri yanıltıcı:** T2b'nin eğitimdeki "toparlanması" sabit değerlendirmede görünmedi. Kararlar sabit,
  deterministik değerlendirmeyle verilmeli.

### 9.2 Ne değişiyor (Exp 28 / T2b'ye göre)
| | Exp 28 | Exp 29 | Neden |
|---|---|---|---|
| Aşama bütçesi | 50 / 50 / 50 / 100M | **en fazla 25M her biri** (toplam en fazla 100M) | T2'nin zirvesi ~15M; sonrası yalnız sürüklenme |
| Aşamanın çıktısı | son model | **son kabul edilen dilim** (`rollback_best`) | Kabul edilen her dilim iki kuralı geçmiş durumda. İlk tasarımda "en yüksek takım puanlı kabul edilmiş dilim" seçiliyordu. T1'den sonra değiştirildi (2026-12-13): birkaç gürültülü ölçümün en yükseği büyük ihtimalle en şanslı ölçüm. T1'de 15M 55.0 aldı, 20M ve 25M ise 49.5 ile 51.5'te kaldı. T2 ilk olarak 15M'den başlamıştı; ilk dilimi 51.4 alıp reddedildikten sonra 25M'den (a1 s5, 51.5 / 40.3) yeniden başlatıldı. |
| Öğrenme hızı | 3e-4 | **1.5e-4** | Hazır modelden devam ederken unutmayı ve sürüklenmeyi azaltmak; denenmedi |
| Lig çekilişi | eşit, eski aşamalar k² ağırlıklı | **PFSP** (k² kuralının yerine) | 1v1 nihai algoritmasıyla aynı |
| Rakip değiştirme | yok | **switching, bölümlerin %40'ı** | 1v1'de sürüklenmeyi geciktiren tek başına en iyi koldu (24.4b) |
| Geri sarma | yok | **var (1v1'deki c1 kuralları)** | Aşama içi sürüklenmeyi doğrudan hedefliyor |
| Takım çapaları (eğitim) | E22@100, E25T3, E25T4 | **E22@100, E25T3, E28T1 final, E28 T2@15M** | Görerek uçan, güçlü, farklı aşamalardan rakipler; E28 modelleri Exp 28 kurallarıyla eğitildi. E25T4 değerlendirmeye ayrıldı (eğitimde hiç görülmeyen bir takım rakibi gerek) |
| 1v1 çapaları (eğitim) | c1s1, 24.9f, E24.3@50M, E21 | **c1 (seed 0) final**, 24.9f, E24.3@50M, E21 | c1s1 1v1 değerlendirmesine (C2) girdiği için eğitimden çıktı; yerine aynı algoritma ve güçte, farklı seed'li c1 |
| Tehlike cezası, diğer düşmanlar | × 0.5 (`danger_others`) | **× 0.25** | Toplanan tehlike cezası modeli temkinliliğe itiyor olabilir (T2'de bölümler uzadı, tehlike cezası büyüdü); terim kalıyor ama hafifliyor (kullanıcı kararı) |
| Zaman cezası, sayıca azken | × (canlı mavi / canlı kırmızı): 1v3'te 1/3, 1v2'de 1/2 | **0** (oran < 1 iken; oran ≥ 1 iken eskisi gibi) | Sayıca azken model isterse kaçabilsin, fırsat varsa değerlendirsin (kullanıcı kararı). Oran her adımda güncellendiği için bir düşman vurulup durum dengelenince ceza geri gelir; gözlemde düşman ve dost sayısı olduğu için kaçma davranışı yalnız sayıca azken öğrenilir. Etkisi büyük ihtimalle küçük: sayıca azken adım başı ceza zaten ~0.01 |
| Sınır dışı cezası | −50 | **−100** | Sayıca azken en ucuz kaçış yolu sınır dışıydı (−50; vurulma −300, zaman aşımı −100..−167). Kaçmak serbest olunca bu kapı daraltılmalı; −100 = zaman aşımıyla eşit (kullanıcı kararı) |
| Vuruş ödülü, sayıca azken | +300 | **300 × (1 + 0.5 × (oran − 1))**, oran = canlı kırmızı / canlı mavi (her adımda); en fazla 600: 2v3 375, 1v2 450, 1v3 600; denk ve sayıca üstün +300 | Sıfır zaman cezasıyla birlikte: "kaçabilirsin, ama fırsat çıkarsa değerlendir". Bir vuruşun saldırıya değer olduğu vurma olasılığı eşiği 1v3'te %50'den %33'e iner (p × ödül − (1 − p) × 300 > 0). Sınırsız (1v3'te 900) olsaydı eşik %25 olurdu: tek kalan mavinin ölümü takımın kaybı olduğu halde ödülde yalnız −300 olarak göründüğü için model umutsuz dalışlara girebilirdi. Formül, 10v10'a kadar her oran için bir değer veriyor. Ortak hasarda toplam ödül katkıya göre bölüşülür |
| Arkadaş kaybı payı, sayıca üstünken | −50 | **−50 × oran**, oran = canlı mavi / canlı kırmızı (oran ≥ 1 iken; her adımda): 3v1 −150, 2v1 −100, 3v2 −75; denk ve sayıca az −50 | Takım puanında (C1) sayıca üstünken kayıp cezası var; eğitim ödülü de aynı şeyi istesin. Hayatta kalanlar da büyük ceza yediği için takım olarak dikkatli olmayı öğretir. Kendi ölümü (−300) değişmiyor: daha büyük olursa vuruşa göre fazla ağır basardı. Olası fazla temkin, sayıca üstünken oranla büyüyen zaman cezasıyla dengeleniyor |
| Gamma | 0.99 | **0.99 (değişmiyor)** | 0.99 kabaca 7 sn ileriyi görüyor; takım maçı ~60 sn, takım ödülleri çoğu zaman bu ufkun dışında, yani kağıt üzerinde artırmak mantıklı. Ama 1v1'deki kanıt olumsuz: 24.9f'ye 0.996 eklenince sonuç belirgin kötüleşti (üç finalin ortalaması 46 → 24). Gamma değer ölçeğini ve PPO kararlılığını değiştiriyor; Exp 29 zaten çok şey değiştiriyor. Exp 29 sürüklenmeyi çözer ama takım ilerlemezse, tek değişiklik olarak ayrı bir koşuda denenecek (kullanıcı kararı) |

Aynı kalanlar: senaryo payları, diğer ödüller (hedef dışı atış terimi dahil; kullanıcı kararı: kapatılmıyor),
ortak hasar, başlangıç türleri ve geometrisi, gözlem geçmişi düzeltmesi, zaman cezasının tabanı (× 0.4) ve sayıca
üstünken oranı, kırmızı karışımı (lig / çapa / bot).

### 9.3 Switching
- Bölümlerin %40'ında **bütün kırmızı takım** bölüm ortasında değişir; diğer %60'ında tek rakip (1v1'de %50).
- Yeni rakip olağan dağılımdan yeniden çekilir (lig PFSP'yle / çapa / bot), o an uçandan farklı olmak şartıyla.
- Süreler 1v1'deki gibi: basit botlar U(5, 20) s, pursuit botları ve politikalar U(30, 80) s.
- Sıfırlanmış 1v1 çapaları yine yalnız tek kırmızıya karşı gelir.

### 9.4 PFSP
Ligden kırmızı takım çekilirken üye ağırlığı = **0.5 × P_güç + 0.5 × P_zorluk** (ikisi ayrı ayrı normalize), hiçbir üye
çekilişin %25'inden fazlasını almaz (1v1 ile aynı). Havuz: aşamanın kendi anlık görüntüleri + önceki aşamalarınki.

| Ölçüm | Ne zaman | Oynayan | Rakip | Senaryolar | Bölüm | Formül |
|---|---|---|---|---|---|---|
| **A. Güç** | üye katılınca, bir kez | yeni üye, mavi | eğitim takım çapaları (E22@100, E25T3, E28T1 final, E28 T2@15M) | 2v2, 3v3, 1v2, 2v3 | ~100 | max(galibiyet − T0'ın galibiyeti, 0.02) |
| **B. Zorluk** | her 5M | en yeni anlık görüntü, mavi | havuzun her üyesi, kırmızı | 2v2, 3v3, 1v2, 2v3 | üye başına 80 | max((1 − p)², 0.02); p = 0.5 × yeni + 0.5 × eski; yeni üye p = 0.5 |

- **Neden güç botlara karşı değil:** takım botlara karşı %95+ kazanıyor; neredeyse her üye aynı puanı alırdı.
- **Neden aşamanın kendi senaryoları değil:** T1'in senaryoları (2v1, 3v1) %98 ile doyuyor; bütün üyeler tabana düşer,
  çekiliş eşitlenirdi. Denk ve sayıca az senaryolar ayırt ediyor.
- **Neden taban T0'ın galibiyeti (sabit 0.5 değil):** A'da denk (~%60–70) ve sayıca az (~%15–45) senaryolar birlikte;
  ortalama ~%40–55. Sabit 0.5 tabanla üyelerin çoğu tabana (0.02) düşer ve P_güç herkese aynı değeri verirdi. Taban,
  T0'ın (c1s1, takım girişleri sıfırlı) aynı ölçümdeki galibiyeti: "üye, başlangıç modeline göre ne kadar güçlü".
  T0 bir kez ölçülür, müfredat boyunca sabit kalır.

### 9.5 Geri sarma
- 5M dilimler; her dilimden sonra değerlendirme (C1 + C2).
- **Aşama bütçesi = 25M kabul edilmiş ilerleme:** aşama 5 kabul edilmiş dilimle biter. Reddedilen denemeler bu 25M'e
  sayılmaz; ayrıca bir toplam sınır yok (kullanıcı kararı). En kötü durumda (her noktada 3 geri sarmadan sonra 4.
  deneme kabul) bir aşama 5 × 4 × 5M = 100M eğitim harcar; tipik olarak çok daha az.
- Referans = kabul edilmiş dilimlerin en iyi 3 takım puanının ortalaması; **eşik 0**; tek kötü dilim tetikler.
- Aynı noktada en fazla 3 geri sarma; 2. ve 3. denemede `log_std` +0.2 / +0.4 (boyut başına üst sınır −0.6).
- Geri sarınca havuz da geri yüklenir: reddedilen dilimin anlık görüntüleri çıkarılır, PFSP istatistikleri eski haline
  döner.
- **3 başarısız geri sarmada aşama biter;** en iyi modelle sonraki aşamaya geçilir. Neden: 1v1'deki "zorla devam" tek
  aşamalı bir koşu içindi; takımda tıkanan bir aşamada devam etmek yalnız sürüklenme getirdi (T2'nin son 35M'i). Sonraki
  aşama yeni senaryolar ve yeni bir lig getiriyor. Aşama ilk dilimde tıkanırsa neredeyse hiç eğitim almadan geçebilir;
  bu da raporda görünür.
- Referans aşamalar arasında taşınır: müfredat boyunca takım puanı geriye gitmez.
- **Aşamanın ilk dilimi atlanmaz (kullanıcı kararı):** her aşamanın ilk 5M diliminde de geri sarma işler (3 deneme,
  std +0.2 / +0.4), ama 4 deneme de reddedilirse aşama bitmez; **4 denemenin en iyisiyle aşama devam eder** (1v1'deki
  "zorla devam" gibi). Neden: aşama geçişinde (yeni senaryolar, yeni lig) geçici bir düşüş çok olası; referans önceki
  aşamadan taşındığı ve tolerans sıfır olduğu için ilk dilim sistematik olarak reddedilip aşama hiç eğitilmeden
  atlanabilirdi. Atlanan bir aşama sonrakini hazırlıksız bırakır (ör. T2 atlanırsa T3, 2v2 / 3v3'ü hiç görmeden sayıca az
  senaryolara geçer). İkinci dilimden sonra 3 başarısızlıkta aşama yine biter.
- **4 denemenin en iyisi:** 1v1 şartını (9.7, 2. şart) geçenler arasında en yüksek takım puanlı deneme; hiçbiri geçmezse
  en yüksek 1v1 puanlı deneme (1v1 koruması öncelikli). Zorla devam edilen deneme kabul sayılmaz: referanslara ve "en iyi
  model"e girmez; yalnız aşamanın devam noktası olur. Aşama sonunda yine en iyi kabul edilmiş model sonraki aşamaya
  geçer (aşamada hiç kabul yoksa bir önceki aşamanın en iyisi).

### 9.6 Değerlendirme (dilim başına)
| Kontrol | Rakipler | Senaryolar | Bölüm | Puan |
|---|---|---|---|---|
| **C1. Takım** | **E25T4, E28 T2b final, E28 T1@30M** (takım olarak, eğitimde kullanılmayan) | sayıca üstün (2v1, 3v1, 3v2), denk (2v2, 3v3), sayıca az (1v2, 2v3, 1v3); üç grup eşit ağırlıklı | 8 × 4 tür × 3 rakip × 10 = 960 | denk ve sayıca az: galibiyet % − zaman aşımı %; **sayıca üstün: galibiyet % − zaman aşımı % − kayıp %** (kayıp % = 100 × kaybedilen mavi / mavi sayısı) |
| **C2. 1v1** | **c1s1**, E24.4b final, E24.7 final, Stage 1.2 finali, **E28 T2b final** (takım modeli, 1v1'de olduğu gibi uçar), pure ve lead pursuit | 1v1, dört başlangıç seti, savunma ağırlığı 1.5 | grup başına 150 | 1v1 geri sarma puanı (c1s1'in eğitimindeki değerlendirme) |

- Hepsi deterministik politikalar ve **sabit başlangıçlar** (her bölümün seed'i yalnız senaryo, başlangıç türü ve bölüm
  numarasından gelir; `eval_team` ve 1v1 geri sarma değerlendirmesi zaten böyle). Aynı model aynı seti her oynadığında
  aynı puanı alır; iki dilimin puan farkı, aynı bölümleri bölüm bölüm karşılaştırmanın birebir aynısıdır (eşleştirilmiş
  kıyas). Ek bir mekanizma gerekmiyor. Başlangıç türleri eğitimdeki karışımla.
- **Botlar C1'de yok:** takımda %98 kazanılıyor, puana katkısı yok.
- **Sayıca üstün senaryolarda kayıp cezası:** bu senaryolarda galibiyet %95–100 ile doyuyor, ama kaç mavinin
  kaybedildiği doymuyor (3v1'de her bölümde bir uçak kaybetmek puanı 100'den 67'ye indirir). Böylece T1'in eğittiği 2v1
  ve 3v1'deki gelişme de puana yansır; önceki sette T1 yalnız eğitmediği senaryolarda tesadüfen ilerleyerek kabul
  alabiliyordu. Sayıca üstünken uçak kaybetmek gerçekte de ciddi bir başarısızlık. Olası yan etki: sayıca üstünken fazla
  temkin; zaman aşımı puandan düşüldüğü ve zaman cezası sayıca üstünken oranla büyüdüğü için büyük ihtimalle sorun değil.
- **Puanlar farklı seviyelerde** (sayıca üstün ~80–95, sayıca az ~10–40); geri sarma farklara baktığı için sorun değil.
- **C1 seti bütün müfredat boyunca aynı:** her aşama mutlak takım becerisine göre değerlendirilir.
- **C1 rakiplerinin bağımsızlığı:** E25T4 tamamen bağımsız. E28 T2b final hiçbir yerde kullanılmıyor (E28T1 finalinden
  başladı ama 50M ayrı eğitildi; sabit değerlendirmede ondan belirgin farklı: genelde 62'ye karşı 67). **E28 T1@30M,
  eğitim çapası olan E28T1 finaliyle aynı koşudan** (aralarında 20M adım); tarzları büyük ihtimalle benzer, bu rakibe
  karşı puan biraz şişebilir. Kullanıcı kararıyla bilerek kabul edildi. Hepsi iki soydan (Exp 25, Exp 28); elimizdeki
  modellerle kaçınılmaz.
- **C2'deki T2b finali:** 1v1 koruması takım eğitimli bir tarza karşı da ölçülsün. Eğitimde kullanılmıyor (E28T1
  soyundan). 1v1'de takım modelinin gözlemi 1v1 modelininkiyle aynı (ek düşman ve dost yuvaları sıfır); mevcut 1v1
  değerlendirme kodu onu doğrudan uçurabiliyor. Eğitimde takım çapaları zaten tek kırmızılı maçlarda da uçuyor.
- **C2'deki c1s1:** model başladığı haline karşı 1v1'de ne durumda; başta ~%50 beklenir. E24.4b ve E24.7 c1s1'in kendi
  geri sarma seçiminde de kullanıldı; c1s1'in puanı biraz şanslı yüksek olabilir.

### 9.7 Dilim kararı: takım kazancı ile 1v1 bedeli (hareketli referanslar)
İki hareketli referans, ikisi de 1v1 geri sarmadaki gibi:
- **Takım ref** = kabul edilmiş dilimlerin en iyi 3 C1 takım puanının ortalaması (T0'ın puanıyla başlar)
- **1v1 ref** = kabul edilmiş dilimlerin en iyi 3 C2 1v1 puanının ortalaması (c1s1'in puanıyla başlar)

Bir dilim **iki şartı birden** sağlarsa kabul edilir:
1. **Takım ilerlemesi:** takım ≥ takım ref (eşik 0).
2. **1v1 bedeli:** **1v1 ≥ 1v1 ref − min(5, takım − takım ref)**.

| Takım, referansına göre | 1v1, referansına göre en fazla |
|---|---|
| +5 veya daha fazla | −5 (üst sınır) |
| +3 | −3 |
| 0 (sabit) | 0 (sabit) |

- **Neden birebir takas:** iki puan aynı birimde (galibiyet % − zaman aşımı %); takımda o dilimde kazanılan her puan
  için 1v1'de en fazla bir puan verilebilir.
- **Neden −5 üst sınırı:** takım ne kadar iyileşirse iyileşsin 1v1 çökmesin (kullanıcı kararı). Exp 25 / 28'de 1v1
  10–17 puan düştü.
- **Neden takım kazancı referansa göre (T0'a göre değil):** T0'a göre ölçülseydi T1'de bir kez kazanılmış takım avantajı,
  sonraki aşamalarda takım hiç ilerlemezken bile 1v1'i 5 puan düşürme hakkı verirdi. "Takım sabitse 1v1 sabit" kuralı
  ancak referansa göre ölçülünce tutar.
- **Neden 1v1 referansı hareketli (sabit c1s1 değil):** model 1v1'de bir şey kazanırsa onu korusun. Sabit referansla
  1v1 önce 76'ya çıkıp sonra 69'a inebilir ve c1s1'e (70) göre −1 olduğu için kabul edilirdi.
- **Neden birikme olmaz:** en iyi 3'ün ortalaması, düşük bir puan eklenince düşmez (o puan en iyi üçe giremez). 1v1 bir
  dilimde 5 puan düşüp kabul edilse bile referans yerinde kalır; 1v1 ulaştığı en iyi seviyenin 5 puandan fazla altına
  hiçbir zaman inemez. (Referansta 3'ten az puan varken düşük bir puan ortalamayı biraz çekebilir; müfredatın başında
  geçici bir durum.)
- **Gürültü payı yok (sıfır, kullanıcı kararı).** Takım puanının standart hatası ~2.5, 1v1'inki ~2–3 puan. Takım
  kazancı referansa göre ölçüldüğü için kabul edilen dilimlerde genelde küçük (0–3 puan); 1v1'e çoğu zaman az pay kalır.
  "En iyi 3'ün ortalaması" gürültüden dolayı gerçek seviyenin biraz üstüne çıkar. Bu kural sıkı: model gerçekte
  kötüleşmese bile şansla ret alabilir, aşamalar daha sık tıkanabilir. İlk koşuda geri sarma sıklığına bakılıp gerekirse
  ayarlanacak (küçük bir gürültü payı ya da daha çok bölüm).

### 9.8 Örnek: hareketli referanslarla bir aşama (hayali sayılar)
T2, T1'den şu referansları devralıyor: takım en iyi üçlüsü (42, 43, 44) → 43.0; 1v1 en iyi üçlüsü (70, 71, 72) → 71.0.

| Adım | Takım | 1v1 | 1. şart | 1v1 sınırı | 2. şart | Karar | Takım ref | 1v1 ref |
|---|---|---|---|---|---|---|---|---|
| 5M | 46 | 69 | ✓ | 71 − 3 = 68 | ✓ | kabul: takım +3, 1v1 −2 | 44.3 | 71.0 |
| 10M | 45 | 71 | ✓ | 71 − 0.7 = 70.3 | ✓ | kabul: takım ~sabit, 1v1 sabit | 45.0 | 71.3 |
| 15M | 47 | 66 | ✓ | 71.3 − 2 = 69.3 | ✗ | ret: +2'ye karşı −5 → geri sar | | |
| 15M (2. deneme) | 45 | 72 | ✓ (eşit) | 71.3 − 0 = 71.3 | ✓ | kabul | 45.3 | 71.7 |
| 20M | 52 | 66 | ✓ | 71.7 − 5 = 66.7 (üst sınır) | ✗ | ret: takım +6.7 ama 1v1 −5.7 → geri sar | | |
| 20M (2. deneme) | 51 | 67 | ✓ | 66.7 | ✓ | kabul | 47.3 | 71.7 |
| 25M | 47 | 72 | ✗ | | | ret → geri sar (1. deneme, std aynı) | | |
| 25M (2. deneme) | 48 | 68 | ✓ | 71.7 − 0.7 = 71.0 | ✗ | ret → geri sar, log_std +0.2 | | |
| 25M (3. deneme) | 46 | 73 | ✗ | | | ret → geri sar, log_std +0.4 | | |
| 25M (4. deneme) | 47 | 70 | ✗ | | | ret: 3 geri sarma tükendi → aşama biter | | |

T2 20M'de biter; T3, en yüksek takım puanlı kabul edilmiş modelden (20M, takım 51) başlar. İki referans T3'e taşınır
(takım 47.3, 1v1 71.7). 1v1 referansı hiç düşmedi: düşük 1v1 puanları en iyi üçe girmiyor.

### 9.9 Maliyet (kabaca, dilim başına)
| Ölçüm | Bölüm | Süre |
|---|---|---|
| A. Güç | ~100 takım | birkaç dk |
| B. Zorluk | 80 × havuz (T4'te ~20 üye: ~1.600 takım) | 10–30 dk |
| C1. Takım | 960 takım (sayıca üstün bölümler kısa) | 10–20 dk |
| C2. 1v1 | ~4.200 kısa 1v1 | 5–10 dk |

Bir dilimin eğitimi ~10 dakika; değerlendirme bunun 2–4 katı olabilir. Gerekirse ilk kısılacak B (üye başına daha az
bölüm ya da yalnız son üyeler).

### 9.10 Kod (yazıldı)
Dosyalar: `team_dogfight.py` (ödüller, telemetri, switching, PFSP çekilişi), `experiment_config.py` (`team_rollback`,
takımda `pfsp`, yeni takım anahtarları), `pfsp_gate.py` (genişletme noktaları), `team_pfsp_gate.py`, `team_pfsp_eval.py`,
`team_rollback_policy.py` (kurallar), `team_rollback_eval.py` (C1, C2), `team_rollback_runner.py` (dört aşamalı
denetleyici), `train.py` (takım kapısı, `pool_history`, `--init-from`), `slurm_team_rollback.sh`,
`configs/exp29_team_t{1..4}.yaml`, `test_exp29_team.py`.

Uygulamadaki ayrıntılar:
- Aşamanın başına geri sarma (ilk dilim reddedilince) koşu klasörünü ilk dilimden önceki haline getirir ve yeniden başlar;
  `log_std` artışı başlangıç politikasının bir kopyasına uygulanır (`--init-from`).
- Aşama bitince son kabul edilen (ya da zorla devam edilen) dilimin durumu geri yüklenir ve onun anlık görüntüsü havuza
  girer; sonraki aşamanın `pool_history`'si bu havuzu kullanır.
- Önceki aşamaların anlık görüntüleri `<aşama>_<dosya>.pt` adıyla kopyalanıp havuza girer ve PFSP'nin ilk turunda
  ölçülür (snap_0'ları hariç).
  - **Exp 29'da görülen yan etki (Exp 29 bittikten sonra düzeltildi, sonraki koşulardan itibaren geçerli):** önceki aşamanın çıktısı havuza iki kez giriyordu.
    Bir kez yeni aşamanın başlangıcı olarak (`snap_000000000000.pt`), bir kez de `pool_history` ile kopyalanan legacy
    üye olarak. İkisi aynı dosya: `rollback_best.pt` ← store'daki `snapshot.pt` ← staging'deki `snap_*.pt`, ve bu
    dosya aşama bitince havuza taşınıyor. Aşama hiç kabul vermeden biterse de aynı şey oluyor, çünkü çıktısı önceki
    aşamanın `rollback_best`'i ve o önceki havuzda zaten var. T2'de görüldü: T1 a1 s5 iki üye olarak yer aldı
    (`snap_000000000000` ve `snap_legacy_exp29_team_t1_snap_000025170898`), güç ve p değerleri aynıydı ve model %25
    sınırı yerine toplam %27.4 pay aldı. Etkisi küçük, ama her aşama geçişinde tekrarlanıyor.
    Düzeltme: `copy_pool_history(dirs, dest, skip=cfg.init_from_checkpoint)`, başlangıç modeliyle bayt bayt aynı
    olan snapshot'ı (`filecmp.cmp(..., shallow=False)`) atlıyor ve bunu yazdırıyor (`pool_history: skipped ...`).
    Kaçırılan bir eşleşme eski davranışa döner, zararsız. Çıktının snapshot'ını havuza hiç taşımamak da düşünüldü;
    ama snap_0 kuralını değiştirmeyi gerektiriyordu ve bir aşama hiç kabul vermezse çift kayıt geri geliyordu.
    Test (`test_the_pool_history_leaves_out_the_start_policy`): başlangıç önceki aşamanın çıktısıyken de, iki aşama
    önceki çıktıyken de (önceki aşama hiç kabul vermediyse) yalnızca o dosya atlanıyor.
- PFSP güç tabanı (T0) her aşamanın ilk turunda yeniden ölçülür; değerlendirme deterministik olduğu için aynı çıkar.

Yapılacaklar listesi (eski hali):
1. Takım ortamında switching (kırmızı politika ve gözlem oluşturucularının bölüm içinde değişmesi).
2. Takım için PFSP kapısı: A ve B ölçümleri, havuz çekilişi, k² kuralının yerine.
3. Takım için dilimli koşturucu: havuz ve PFSP istatistiklerini geri yükleme, aşamalar arası geçiş (en iyi model,
   3 başarısızlıkta erken bitiş, referansların taşınması).
4. İki kontrollü puanlama (C1 + C2, sayıca üstünde kayıp cezası) ve dilim kararı (9.7).
5. Yeni ödül ayarları (takım bloğunda, varsayılanı kapalı): sayıca azken sıfır zaman cezası, sayıca azken vuruş ödülü
   formülü, sayıca üstünken arkadaş kaybı payı × oran.
6. Telemetri: yakınlık cezası dosttan / düşmandan, tehlike cezası en tehlikeli / diğerleri ayrı kaydedilir (ödüle
   dokunmaz). İki T2 koşusunda ofansif konum ödülü artarken vuruşlar artmadı, vurulmalar arttı; yakınlık cezası en büyük
   ceza kalemi (bölüm başına ~−70) ve kaynağı bilinmiyor. Exp 29'dan sonra şekillendirme bu kayıtlarla incelenecek;
   Exp 29'da şekillendirme değişmiyor.
7. Exp 29'un dört config'i (`danger_others` 0.25, `out_of_bounds_penalty` 2.0, öğrenme hızı 1.5e-4, 25M), testler.

### 9.11 Hipotez (Exp 29)
Geri sarma, PFSP ve switching, takım müfredatındaki aşama içi sürüklenmeyi engeller ve T1'den sonraki aşamalar takım
becerisini gerçekten artırır. Sabit değerlendirmede (Exp 28 değerlendirmesiyle aynı rakipler ve ayarlar):
- (a) Exp 29'un T4 çıktısı, Exp 28'in T1'inden genel galibiyette en az 3 puan, denk senaryolarda en az 5 puan iyi;
- (b) 1v1'de c1s1'den en fazla 5 puan geride (kural gereği eğitimde zaten böyle; sabit değerlendirmede de tutmalı);
- (c) hiçbir aşamanın çıktısı bir öncekinden kötü değil.

**Son değerlendirme farklı bir seed'le** (`eval_team --seed`, eğitimdeki geri sarma değerlendirmesinden farklı):
bütün dilimler aynı sabit başlangıç setiyle seçildiği için, o sette biraz şanslı çıkan bir model genel olarak o kadar
iyi olmayabilir. Seçim bir sette, ölçüm başka bir sette.
Desteklenmezse: sürüklenmenin kaynağı lig dinamiği değil, büyük ihtimalle ödül terimleri ya da paylaşımlı ağın yapısı.
Tek seed; Exp 29 birçok değişikliği birlikte getiriyor (kısa aşamalar, öğrenme hızı, PFSP, switching, geri sarma ve
sayı oranına bağlı ödül değişiklikleri); hangisinin ne kadar katkı verdiği ayrılamaz.

### 9.12 Sonuçlar (Exp 29, 2026-12-14)
Koşu: iş 592595 (T2 25M'den yeniden başlatıldıktan sonra), T0 18:19 → T4 sonu 05:14, ~11 saat. Son değerlendirme: iş
593447 (`slurm_eval_exp29.sh`, `eval_results/exp29/`).

**Müfredatın seyri** (C1 takım / C2 1v1; `train_dir/exp29_team/log.jsonl`):

| aşama | denenen dilim | kabul | sonuç | çıktı | takım | 1v1 |
|---|---|---|---|---|---|---|
| T0 | | | | | 41.4 | 39.1 |
| T1 | 6 | 5 | `stage_done` (s5'te 1 geri sarma) | a1 s5 | 51.5 | 40.3 |
| T2 | 14 | 2 | s1 forced (4 deneme), s2 (2. deneme) ve s3 (4. deneme) kabul, s4'te 4 ret → `stage_end` | a8 s3 | 58.2 | 42.8 |
| T3 | 8 | 2 | s1 (3. deneme) ve s2 kabul, s3'te 4 ret → `stage_end` | a2 s2 | 59.6 | 45.4 |
| T4 | 8 | 0 | s1 forced, s2'de 4 ret → `stage_end` | yok (T3'ünki) | | |

- 36 dilim × 5M ≈ 180M adım eğitildi; 9'u kabul edildi. 27 retin 22'si takım puanından, 5'i 1v1 tabanından.
- Takım ref'i 41.4'ten 58.8'e çıktı. T2 ve T3'ün son dilimleri ve T4'ün ikinci dilimi bu ref'e yaklaşamadı
  (T4 s2: 50.7–54.6, ref 58.8).
- İki kez yalnız son deneme (delta 0.4) kurtardı: T2'de forced için seçilen a3 ve T2 s3'te kabul edilen a8.
- PFSP güç puanı aşamalar boyunca arttı: T1 en iyi 43.8 → T2 46.1 (a8 s3). Havuzda çıktı modelinin iki kez yer alması
  9.10'da (düzeltildi).

**Son değerlendirme, takım** (`eval_team`, Exp 28 değerlendirmesiyle aynı config `exp28_team_t4`, rakipler E25T4,
E22, E24.3@50M, pursuit botları, hücre başına 20 bölüm, seed 20261026; C1'in seed'i 20261213, yani seçimde kullanılmayan
başlangıçlar; hedef başına 2800 bölüm):

| | T0 | E28 T1 | X29 T1 | X29 T2 | X29 T3 (= T4) |
|---|---|---|---|---|---|
| genel galibiyet | 66.1 | 66.9 | 68.9 | 69.0 | **69.1** |
| denk (1v1, 2v2, 3v3) | 77.0 | 78.7 | 81.7 | 79.7 | **82.0** |
| sayıca az (1v2, 2v3, 1v3) | 28.0 | 25.7 | 27.3 | 30.0 | 28.3 |
| sayıca üstün (2v1, 3v1, 3v2) | 94.3 | 97.7 | 99.0 | 98.0 | 98.7 |

- **Eski tablo birebir tekrarlanmadı:** T0 65.5 → 66.1, E28 T1 67.0 → 66.9. Büyük ihtimalle Exp 28 değerlendirmesinden
  sonra koda giren değişikliklerden (1.7, gözlem geçmişi). Bu yüzden aynı koşuda ölçülen beş hedef birbiriyle kıyaslanabilir;
  eski tablodaki Exp 28 T2–T4 sayıları yalnız yaklaşık.
- **Aşama aşama Exp 28'e göre** (Exp 28 T2–T4 eski tablodan, yaklaşık): T1 +2.0, T2 +7.6 (61.4 → 69.0), T3 +7.3
  (61.8 → 69.1), T4 +8.0 (61.1 → 69.1). Denk senaryolarda T2–T4'te +10–13, sayıca azda ~+10. Exp 28 T2–T4'ün aynı
  kodla yeniden ölçümü hazırlandı ama henüz çalıştırılmadı.

**Son değerlendirme, 1v1** (C2, seed 20261214; eğitimde 20261017):

| | T0 (c1s1) | X29 T1 | X29 T2 | X29 T3 |
|---|---|---|---|---|
| 1v1 puanı | 40.2 | 42.7 | 43.5 | **45.4** |
| c1s1'e karşı, denk başlangıç | 26 | 59 | 73 | 68 |
| E28 T2b'ye karşı, denk başlangıç | 11 | 28 | 46 | 56 |
| Stage 1.2 finaline karşı, denk başlangıç | 94 | 87 | 81 | 72 |
| lead pursuit, savunma başlangıcı | 79 | 52 | 53 | 39 |

(galibiyet % − zaman aşımı %). Eğitimdeki C2 ile aynı sıra ve büyüklük (39.1 → 40.3 → 42.8 → 45.4): 1v1 kazancı seed'e
bağlı değil. Güçlü RL rakiplerine karşı büyük ilerleme, basit rakiplere (Stage 1.2, lead pursuit savunmada) karşı gerileme.

**Hipotez (9.11):**
- (a) **Tutmadı.** T4 çıktısı E28 T1'den genelde +2.2 (hedef +3), denk senaryolarda +3.3 (hedef +5). Yön doğru
  (+2.2, farkın SE'si ~0.9).
- (b) **Tuttu.** 1v1'de c1s1'den geride değil, 5.2 puan önde.
- (c) **Tuttu ama ilerleme yok:** T1 → T2 → T3 = 68.9 → 69.0 → 69.1, hiçbir aşama düşmedi; T2 ve T3 takıma bir şey
  eklemedi. T4 hiç kabul vermedi.

**Okuma:**
- **Sürüklenme durdu.** Exp 28'de T2'den sonra takım puanı ~6 puan çöktü; Exp 29'da hiçbir aşama düşmedi. Bu Exp 29'un
  asıl hedefiydi.
- **Takımdaki kazanç T1'de** (25M, E28 T1'in önünde). T2 ve T3'ün C1'deki kazancı (+6.7, +1.4) bağımsız sette
  görünmedi (+0.1, +0.1): büyük kısmı seçim etkisi. Kural, aynı sabit sette ref'i geçen denemeyi kabul ediyor; o sette
  şanslı çıkan deneme seçiliyor ve şanslı puan ref'e girip onu şişiriyor. 9.11'deki "seçim bir sette, ölçüm başka bir
  sette" uyarısının gösterdiği şey. (C1 ve son değerlendirmenin rakipleri de farklı; ortak tek rakip E25T4'e karşı da
  T1–T3 düz.)
- **T2 ve T3'ün gerçek katkısı 1v1:** takımı koruyarak 1v1'i +2.7 artırdılar.
- **T4 iki koşuda da bir şey katmadı** (Exp 28'de 61.8 → 61.1, Exp 29'da kabul yok); T3 3v3'te zaten %86.




12-13 18:19 T0          takim  41.4  1v1  39.1
12-13 18:36 T1 a0 s1   5.3M takim  43.8 (ref  41.4)  1v1  41.9 (taban  36.7)  -> continue: accepted
12-13 18:50 T1 a0 s2  10.3M takim  46.9 (ref  42.6)  1v1  38.3 (taban  36.3)  -> continue: accepted
12-13 19:05 T1 a0 s3  15.1M takim  55.0 (ref  44.0)  1v1  38.6 (taban  34.8)  -> continue: accepted
12-13 19:19 T1 a0 s4  20.1M takim  49.5 (ref  48.6)  1v1  40.1 (taban  38.9)  -> continue: accepted
12-13 19:34 T1 a0 s5  25.2M takim  52.4 (ref  50.5)  1v1  38.4 (taban  38.4)  -> rollback: 1v1 below its floor: rollback 1/3
12-13 19:34 T1 ROLLBACK: a0 s4 -> a1 (seed 1, delta 0.0)
12-13 19:50 T1 a1 s5  25.2M takim  51.5 (ref  50.5)  1v1  40.3 (taban  39.4)  -> stage_done: the stage's last slice was accepted
12-13 19:50 T1 BITTI (stage_done), kabul 5, cikti a1 s5 takim 51.5 1v1 40.3
12-13 21:00 T2 a0 s1   5.2M takim  50.2 (ref  52.0)  1v1  43.4 (taban  40.8)  -> rollback: team below its reference: rollback 1/3
12-13 21:00 T2 ROLLBACK: baslangic -> a1 (seed 201, delta 0.0)
12-13 21:18 T2 a1 s1   5.2M takim  50.9 (ref  52.0)  1v1  34.8 (taban  40.8)  -> rollback: team below its reference: rollback 2/3
12-13 21:18 T2 ROLLBACK: baslangic -> a2 (seed 202, delta 0.2)
12-13 21:34 T2 a2 s1   5.3M takim  50.4 (ref  52.0)  1v1  40.7 (taban  40.8)  -> rollback: team below its reference: rollback 3/3
12-13 21:34 T2 ROLLBACK: baslangic -> a3 (seed 203, delta 0.4)
12-13 21:51 T2 a3 s1   5.3M takim  51.5 (ref  52.0)  1v1  41.0 (taban  40.8)  -> forced: team below its reference: rollbacks used up on the first slice, continue from attempt 3
12-13 21:51 T2 FORCED: a3 s1 -> a4 (seed 204, delta 0.0)
12-13 22:06 T2 a4 s2  10.4M takim  52.3 (ref  52.0)  1v1  37.6 (taban  40.5)  -> rollback: 1v1 below its floor: rollback 1/3
12-13 22:06 T2 ROLLBACK: a3 s1 -> a5 (seed 205, delta 0.0)
12-13 22:21 T2 a5 s2  10.3M takim  56.3 (ref  52.0)  1v1  43.8 (taban  36.5)  -> continue: accepted
12-13 22:36 T2 a5 s3  15.1M takim  54.0 (ref  54.3)  1v1  42.0 (taban  42.0)  -> rollback: team below its reference: rollback 1/3
12-13 22:36 T2 ROLLBACK: a5 s2 -> a6 (seed 206, delta 0.0)
12-13 22:50 T2 a6 s3  15.2M takim  55.3 (ref  54.3)  1v1  38.1 (taban  41.0)  -> rollback: 1v1 below its floor: rollback 2/3
12-13 22:50 T2 ROLLBACK: a5 s2 -> a7 (seed 207, delta 0.2)
12-13 23:05 T2 a7 s3  15.1M takim  54.3 (ref  54.3)  1v1  39.6 (taban  41.9)  -> rollback: 1v1 below its floor: rollback 3/3
12-13 23:05 T2 ROLLBACK: a5 s2 -> a8 (seed 208, delta 0.4)
12-13 23:20 T2 a8 s3  15.2M takim  58.2 (ref  54.3)  1v1  42.8 (taban  38.1)  -> continue: accepted
12-13 23:35 T2 a8 s4  20.2M takim  53.6 (ref  56.5)  1v1  43.8 (taban  42.8)  -> rollback: team below its reference: rollback 1/3
12-13 23:35 T2 ROLLBACK: a8 s3 -> a9 (seed 209, delta 0.0)
12-13 23:51 T2 a9 s4  20.3M takim  54.0 (ref  56.5)  1v1  43.7 (taban  42.8)  -> rollback: team below its reference: rollback 2/3
12-13 23:51 T2 ROLLBACK: a8 s3 -> a10 (seed 210, delta 0.2)
12-14 00:06 T2 a10 s4  20.2M takim  54.8 (ref  56.5)  1v1  43.9 (taban  42.8)  -> rollback: team below its reference: rollback 3/3
12-14 00:06 T2 ROLLBACK: a8 s3 -> a11 (seed 211, delta 0.4)
12-14 00:21 T2 a11 s4  20.2M takim  54.5 (ref  56.5)  1v1  41.6 (taban  42.8)  -> stage_end: team below its reference: rollbacks used up at slice 4
12-14 00:21 T2 BITTI (stage_end), kabul 2, cikti a8 s3 takim 58.2 1v1 42.8
12-14 00:40 T3 a0 s1   5.0M takim  55.9 (ref  56.5)  1v1  41.0 (taban  42.8)  -> rollback: team below its reference: rollback 1/3
12-14 00:40 T3 ROLLBACK: baslangic -> a1 (seed 401, delta 0.0)
12-14 01:00 T3 a1 s1   5.1M takim  53.0 (ref  56.5)  1v1  43.0 (taban  42.8)  -> rollback: team below its reference: rollback 2/3
12-14 01:00 T3 ROLLBACK: baslangic -> a2 (seed 402, delta 0.2)
12-14 01:20 T3 a2 s1   5.1M takim  58.6 (ref  56.5)  1v1  44.2 (taban  40.8)  -> continue: accepted
12-14 01:38 T3 a2 s2  10.2M takim  59.6 (ref  57.7)  1v1  45.4 (taban  41.7)  -> continue: accepted
12-14 01:56 T3 a2 s3  15.2M takim  52.8 (ref  58.8)  1v1  44.8 (taban  44.5)  -> rollback: team below its reference: rollback 1/3
12-14 01:56 T3 ROLLBACK: a2 s2 -> a3 (seed 403, delta 0.0)
12-14 02:14 T3 a3 s3  15.1M takim  56.0 (ref  58.8)  1v1  45.9 (taban  44.5)  -> rollback: team below its reference: rollback 2/3
12-14 02:14 T3 ROLLBACK: a2 s2 -> a4 (seed 404, delta 0.2)
12-14 02:33 T3 a4 s3  15.1M takim  49.6 (ref  58.8)  1v1  44.3 (taban  44.5)  -> rollback: team below its reference: rollback 3/3
12-14 02:33 T3 ROLLBACK: a2 s2 -> a5 (seed 405, delta 0.4)
12-14 02:51 T3 a5 s3  15.2M takim  57.3 (ref  58.8)  1v1  47.3 (taban  44.5)  -> stage_end: team below its reference: rollbacks used up at slice 3
12-14 02:51 T3 BITTI (stage_end), kabul 2, cikti a2 s2 takim 59.6 1v1 45.4
12-14 03:11 T4 a0 s1   5.3M takim  57.5 (ref  58.8)  1v1  45.3 (taban  44.5)  -> rollback: team below its reference: rollback 1/3
12-14 03:11 T4 ROLLBACK: baslangic -> a1 (seed 601, delta 0.0)
12-14 03:30 T4 a1 s1   5.1M takim  59.0 (ref  58.8)  1v1  43.6 (taban  44.2)  -> rollback: 1v1 below its floor: rollback 2/3
12-14 03:30 T4 ROLLBACK: baslangic -> a2 (seed 602, delta 0.2)
12-14 03:49 T4 a2 s1   5.3M takim  58.1 (ref  58.8)  1v1  45.6 (taban  44.5)  -> rollback: team below its reference: rollback 3/3
12-14 03:49 T4 ROLLBACK: baslangic -> a3 (seed 603, delta 0.4)
12-14 04:09 T4 a3 s1   5.4M takim  53.0 (ref  58.8)  1v1  41.3 (taban  44.5)  -> forced: team below its reference: rollbacks used up on the first slice, continue from attempt 2
12-14 04:10 T4 FORCED: a2 s1 -> a4 (seed 604, delta 0.0)
12-14 04:26 T4 a4 s2  10.2M takim  50.7 (ref  58.8)  1v1  44.5 (taban  44.5)  -> rollback: team below its reference: rollback 1/3
12-14 04:26 T4 ROLLBACK: a2 s1 -> a5 (seed 605, delta 0.0)
12-14 04:42 T4 a5 s2  10.2M takim  52.1 (ref  58.8)  1v1  43.9 (taban  44.5)  -> rollback: team below its reference: rollback 2/3
12-14 04:42 T4 ROLLBACK: a2 s1 -> a6 (seed 606, delta 0.2)
12-14 04:58 T4 a6 s2  10.2M takim  54.6 (ref  58.8)  1v1  44.5 (taban  44.5)  -> rollback: team below its reference: rollback 3/3
12-14 04:58 T4 ROLLBACK: a2 s1 -> a7 (seed 607, delta 0.4)
12-14 05:14 T4 a7 s2  10.2M takim  51.2 (ref  58.8)  1v1  43.8 (taban  44.5)  -> stage_end: team below its reference: rollbacks used up at slice 2
12-14 05:14 T4 BITTI (stage_end), kabul 0, cikti yok
T1 guc: 5M 35.9%  10M 38.3%  15M 43.0%  20M 43.8%  20M 43.8% (tekrar)
T2 guc: 5M 43.0%  5M 43.0% (tekrar)  10M 44.5%  10M 44.5% (tekrar)  10M 44.5% (tekrar)  10M 44.5% (tekrar)  15M 46.1%  15M 46.1% (tekrar)  15M 46.1% (tekrar)  15M 46.1% (tekrar)
T3 guc: 5M 43.8%  10M 44.5%  10M 44.5% (tekrar)  10M 44.5% (tekrar)  10M 44.5% (tekrar)
T4 guc: 5M 45.3%  5M 45.3% (tekrar)  5M 45.3% (tekrar)  5M 45.3% (tekrar)



## 10. Exp 30 (2026-12-14 / 15): iki başlangıç setiyle kabul, daha çok deneme, T4 yok

Durum: **çalıştırıldı, T3 tamamlanmadan bırakıldı; sonuçlar 10.7'de. Kod geri alındı (2026-12-15, kullanıcı kararı):
kurallar Exp 29'un son halinde. Exp 30'un kodu, config'leri (`exp30_team_t1..t3`) ve testi git'te `a6c5088`
commit'inde.** 10.1–10.6 koşudan önce yazılan tasarım ve hipotezdir.

14 Aralık’taki yerel testlerde `test_exp30_team.py` içindeki 9 testin tamamı ve `test_exp29_team.py` içindeki kural, controller ve config testleri geçti. Bu aşamada küme koşusu henüz başlamamıştı.

### 10.1 Neden
9.12: T2 ve T3'ün C1'deki takım kazancı bağımsız sette görünmedi. Kabul kararı ve ref aynı sabit başlangıç setinden
geliyor; o sette şanslı çıkan deneme kabul ediliyor ve şanslı puan ref'i şişiriyor. Sonra ref'e yaklaşmak için daha da
şanslı bir deneme gerekiyor (T4 s2: denemeler 50.7–54.6, ref 58.8). Darboğaz deneme sayısı değil, ölçüm gürültüsü:
aynı noktadan aynı ayarlarla eğitilen denemelerin C1 puanı kabaca ±2.5 (σ) dağılıyor (T2 s1 50.2–51.5, T4 s2
50.7–54.6, T3 s3 49.6–57.3).

Kullanıcının önerisi, her dilimi iyi bir yere gelene kadar daha çok denemekti. Tek setle bu şans etkisini büyütür:
n denemenin en iyisi ortalamanın ~σ × (1.03 / 1.54 / 1.87) üstünde (n = 4 / 10 / 20); sınırsız denemede gerçek
seviyesi ref'in 4–5 puan altındaki bir model de er geç kabul edilir, ref şişer, sonraki dilim için gereken deneme
sayısı patlar. İki setle birleşince sorun büyük ölçüde kapanıyor (10.3).

### 10.2 Ne değişiyor
| | Exp 29 | Sonraki koşu | Neden |
|---|---|---|---|
| Kabul | C1 ve C2 tek sette (A) | **A'da ve B'de**: dört koşul (aşağıda) | Seçim bir sette, doğrulama başka bir sette |
| Ref'ler | tek set: takım ref, 1v1 ref | **her setin kendi ref'leri:** takım ref_A, 1v1 ref_A (A puanlarından), takım ref_B, 1v1 ref_B (B puanlarından); kullanıcı kararı | Her set kendi ölçeğinde kıyaslanır: setlerin zorluk farkı (A'nın pozisyonları B'ninkilerden sistematik olarak kolay ya da zor olabilir) hiç devreye girmez (10.3) |
| Dilim başına deneme | 4 (3 geri sarma) | **10** (9 geri sarma) | Kullanıcı önerisi; iki setle güvenli (10.3) |
| `log_std` artışı (deneme sırasıyla) | 0 / 0 / 0.2 / 0.4 | **0, 0, 0, 0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.3** | Kullanıcı önerisi; sınır −0.6 aynı |
| Denemeler bitince | ilk dilimde forced, sonrakilerde `stage_end` | **her dilimde forced** (en iyi denemeden devam); her aşama 5 dilim eğitilir (kabul ya da forced); kullanıcı kararı | Çıktı hep son kabul edilen dilim olduğu için forced dilim müfredata sızamaz; geçici bir düşüş aşamanın ortasında da atlatılabilsin. Bedeli süre (10.4). Aşama ortasında toparlanmaya dair Exp 29'dan kanıt yok (orada denemeler bitince aşama kapandı); Exp 28'de tıkanan T2'nin devamı sürüklenme getirmişti |
| Aşamalar | T1–T4 | **T1–T3** | T4 iki koşuda da bir şey katmadı (9.12) |
| Başlangıç | T0 (c1s1, takım girişleri sıfır) | **T0, aynı** (kullanıcı kararı) | Yeni kabul kuralının etkisi Exp 29 ile aynı başlangıçtan kıyaslanabilsin |
| C1 rakipleri (A ve B) | E25T4, E28 T2b final, E28 T1@30M | **aynıları + X29 T1, X29 T2, X29 T3** (Exp 29'un aşama çıktıları, takım olarak; kullanıcı kararı) | Eski rakiplerin hepsi bizden zayıf; sayıca üstün senaryolar %98–99'da doymuş. Daha güçlü rakipler ölçüme yer açar ve "yeni kural Exp 29'un aynı aşamasından iyi bir model üretti mi" sorusunu doğrudan ölçer. Eğitimde kullanılmazlar (çapa, havuz, PFSP güç çapası değil). C1 2 kat uzar (960 → 1920 bölüm). E28 T1@30M kalıyor (kullanıcı kararı) |
| C2 rakipleri (A ve B) | c1s1, E24.4b, E24.7, E28 T2b, Stage 1.2 finali, pursuit botları | **aynıları + X29 T3** (1v1'de olduğu gibi uçar; kullanıcı kararı) | 1v1'de 45.4 ile bugünkü C2 rakiplerinin çoğundan güçlü; ölçüme yer açar. Eğitimde kullanılmaz. C2 ~%15 uzar |
| Son değerlendirme | Exp 28 ayarları (E22, E24.3@50M, E25T4, botlar; seed 20261026) + C2 seed 20261214 | **aynısı, takımda ek rakip X29 T3** (kullanıcı kararı) | Exp 29 ile doğrudan kıyas (X29 T3: 69.1) korunur; güçlü bir rakibe karşı da ölçülür. Hedefler: T0, X29 T1–T3, yeni koşunun T1–T3 çıktıları, hepsi aynı işte |

Aynı kalanlar: 5M dilim, aşama başına 25M kabul edilmiş ilerleme, top-3 ref, 1v1 tabanı formülü (ref − min(5, takım −
takım ref)), aşama çıktısı = son kabul edilen dilim (hiç kabul yoksa önceki aşamanınki), PFSP, switching, ödüller, öğrenme hızı.

**Kabul (dört koşul):**
1. A'da takım_A ≥ takım ref_A
2. A'da 1v1_A ≥ 1v1 ref_A − min(5, takım_A − takım ref_A)
3. B'de takım_B ≥ takım ref_B
4. B'de 1v1_B ≥ 1v1 ref_B − min(5, takım_B − takım ref_B)

- B yalnız 1 ve 2'yi geçen adayda ölçülür; A'da reddedilenler için ek maliyet yok.
- Kabul edilen dilimin A puanları A ref'lerine, B puanları B ref'lerine girer (her biri kendi setinin en iyi 3'ünün
  ortalaması). T0 iki sette de ölçülür; her setin ref'leri T0'ın o setteki puanlarıyla başlar.
- A setleri Exp 29'unkiler (C1 seed 20261213, C2 seed 20261017). B setleri yeni seed'ler (C1 20270113, C2 20270117);
  son değerlendirmenin seed'leri (takım 20261026, 1v1 20261214) eğitimde hiç kullanılmaz, sonraki koşunun son
  değerlendirmesi de bunlarla yapılır.
- Forced seçimi (herhangi bir dilimde 10 deneme de reddedilirse) A puanlarıyla, bugünkü kural: 1v1 tabanını geçenler arasında
  en yüksek takım puanı, yoksa en yüksek 1v1.

### 10.3 Şansla kabul olasılığı (σ ≈ 2.5 varsayımıyla, kaba)
Gerçek seviyesi ref'in 1σ altında olan, yani iyileşmemiş bir model için:

| kural | şansla kabul |
|---|---|
| Exp 29: tek set, 4 deneme | ~%50 |
| sonraki: iki set, 10 deneme | ~%22 |
| iki set, sınırsız deneme | er geç ~%100 |

Bu yüzden deneme sayısı sınırlı (10): sınırsız denemede B de bir seçim setine dönüşür.

**Tek ref mi, ayrı ref mi (simülasyon, 2026-12-14).** İlk taslakta tek ref vardı (ref'e yalnız B puanları, A da aynı
ref'le kıyaslanıyor), gerekçe "B tarafsız, ref şişmez" idi. Bu yanlış çıktı: bir dilim B'yi de ancak B'de ref'i geçerse
geçiyor, kabul edilen B puanları da o sette şanslı. Simülasyon (deneme puanı = gerçek seviye + set şansı; denemeler arası
gerçek fark σ 1, set şansı σ 2.3; 5 dilim, 10 deneme, 4000 tekrar):

| gerçek kazanç / dilim | A − B zorluk farkı | yöntem | kabul / 5 | `stage_end` | ref'in şişmesi |
|---|---|---|---|---|---|
| 0 (plato) | 0 | tek | 3.29 | %62 | +1.3 |
| 0 (plato) | 0 | ayrı | 3.26 | %65 | +1.3 |
| 0 (plato) | −1.5 | tek | 2.27 | %80 | +0.8 |
| 0 (plato) | −1.5 | ayrı | 3.26 | %65 | +1.3 |
| +1 | 0 | tek | 4.75 | %10 | −0.1 |
| +1 | 0 | ayrı | 4.83 | %7 | −0.2 |
| +1 | −1.5 | tek | 4.37 | %21 | −0.3 |
| +1 | −1.5 | ayrı | 4.81 | %8 | −0.2 |

- İki setin ref'i aynı miktarda şişiyor (platoda ref_A +1.26, ref_B +1.22): tek ref'in "temiz ref" avantajı yok.
- Tek ref setlerin zorluk farkına duyarlı (A, B'den 1.5 puan zorsa platoda %80 `stage_end`); ayrı ref'ler değil.
- İki setin asıl kazancı ref'i temizlemek değil, şansla kabulü zorlaştırmak (aynı denemenin iki sette birden şanslı
  çıkması gerekiyor); ayrı ref'ler bunu aynen sağlıyor.
- Platoda ref yine ~+1.3 şişiyor (Exp 29'un tek setli 4 denemesinde daha fazla); sınırlı deneme bunu sınırlı tutuyor.
Betik: kullanıcı oturumunun scratchpad'inde `refsim.py` (kalıcı değil; sonuçlar bu tabloda).

### 10.4 Maliyet
- Deneme başına ~17 dk (5M eğitim + C1 + C2) Exp 29'da; C1'in rakipleri 3'ten 6'ya çıktığı için (1920 bölüm) birkaç
  dakika daha. Kötü durumda bir dilim 10 deneme ≈ 3–3.5 saat. Exp 29'da ret zincirleri çoğunlukla 1–4 denemede bitti;
  artış yalnız zor dilimlerde.
- B ölçümü (C1 1920 bölüm + C2) yalnız A'yı geçen adaylarda, ~4–5 dk.
- T4'ün çıkması koşu başına ~2 saat kazandırıyor.
- Her dilimde forced olduğu için aşama erken kapanmıyor: en kötü durumda aşama başına 5 × 10 = 50 deneme ≈ 15–17
  saat, üç aşama ~50 saat (iş her 42000 sn'de exit 3 ile yeniden gönderilir). Exp 29'un tıkandığı noktalara uygulansa:
  T2 s4'ten sonra +1 dilim, T3 s3'ten sonra +2 dilim (en kötü ~10 deneme / dilim).

### 10.5 Kod (yazıldı 2026-12-14, geri alındı 2026-12-15; `a6c5088`)
- `team_rollback_policy.py`: `TeamRollbackParams.two_sets`. Her setin kendi takım ve 1v1 ref listeleri (`team_good` /
  `v1_good` A, `team_good_b` / `v1_good_b` B); `passes_a(team, v1)` (durum değiştirmez) A'da iki kuralı geçen adayı
  söyler; `on_eval(step, team, v1, team_b, v1_b)` B puanlarını tam olarak A'yı geçenler için ister (öbür durumda hata).
  Kabul edilen dilimin A puanları A'ya, B puanları B'ye girer; `Slice` B puanlarını da tutar. B'de ret nedeni log'da
  "on set B". Forced seçimi A puanlarıyla. `forced_every_slice`: her dilimde forced (`stage_end` yok); son dilim
  forced olursa aşama `stage_done` ile biter. `two_sets` kapalıyken davranış Exp 29'un birebir aynısı; Exp 29'un
  `state.json`'ı da yükleniyor.
- `team_rollback_eval.py` / `rollback_eval.py`: `run_c1`, `run_c2` ve `eval_command` için `seed` (varsayılanlar eskisi gibi:
  `C1_SEED`, `EVAL_SEED`; config'te c1 / c2 `seed`).
- `team_rollback_runner.py`: T0 iki sette ölçülür; dilim A'yı geçerse B'de ölçülür (`state.json`'da `eval_b`: B
  ölçümünden sonra kesilen iş B'yi tekrar ölçmez). Log'da eval satırlarında B bilgisi (`info.team_b`, `details_b`),
  `rollback_summary.json`'da B ref'leri. İki set, c1 ve c2'de `seed_b` varsa açılır.
- `experiment_config.py`: `team_rollback.forced_every_slice` (varsayılan false); c1 / c2'de `seed` ve `seed_b` anahtarları; `seed_b` ya ikisinde de ya hiçbirinde, `seed`'den
  farklı.
- `configs/exp30_team_t1..t3.yaml`: Exp 29'un aynısı; farklar `max_rollbacks: 9`, `deltas`, `forced_every_slice: true`, c1'de X29 T1–T3, c2'de
  X29 T3, seed'ler, `init_from` / `pool_history` Exp 30 klasörleri. X29 modelleri
  `eval_pool/targets/e29_t{1,2,3}_out.pt` olarak (Exp 29 aşamalarının `rollback_best.pt` kopyaları; kümede elle
  kopyalanır).
- `slurm_team_rollback.sh`: aşama listesi `STAGES` ile (varsayılan Exp 29'un dört aşaması).
- `test_exp30_team.py`: her setin kendi ref'i (B 10 puan zor olsa da), A geçip B'de takım ya da 1v1 reddi, B'nin
  yalnız A'yı geçenle gelmesi, 10 deneme ve delta sırası (forced / `stage_end`), her dilimde forced (çıktı yine son kabul edilen), durum dosyası (Exp 29'unki dahil),
  controller'ın B'yi yalnız A'yı geçende ölçmesi, 1v1 değerlendirmesinin seed'i, üç config (Exp 29 ile farkları).

### 10.6 Hipotez (sonraki koşu)
İki setle kabul, seçim etkisini büyük ölçüde kaldırır; kabul edilen dilimler bağımsız sette de ilerler. Son değerlendirmede (takım
seed 20261026, 1v1 seed 20261214; eğitimde hiç kullanılmayan başlangıçlar):
- (a) her aşamanın çıktısının takım puanı bir öncekinden kötü değil, ve T3 çıktısı T1 çıktısından genelde en az 2 puan
  iyi (Exp 29'da +0.2);
- (b) eğitimdeki B puanlarının T1 → T3 artışı ile son değerlendirmedeki artış arasındaki fark en fazla ~2 puan
  (Exp 29'da C1 +8.1, bağımsız set +0.2: fark 7.9). Kabul edilen B puanları da seçimle biraz şişiyor (10.3, platoda
  ~+1.3), tam eşitlik beklenmez;
- (c) 1v1'de c1s1'den en fazla 5 puan geride.
Desteklenmezse: T1'den sonraki aşamalar sabit rakiplere karşı takım becerisini artırmıyor; kabul kuralının gürültüsü
sorunun kaynağı değil. Sonraki adaylar 9.2'de ertelenenler (gamma, ödül şekillendirmesi).

### 10.7 Sonuçlar (Exp 30, 2026-12-15)
Koşu: ilk iş 593868, ikinci 594381; log T0 14 Aralık 13:51'den 15 Aralık 19:46'ya kadar (~30 saat). T3 s4'ün sekizinci
denemesi (a37) eğitilirken not alındı. **Son değerlendirme yapılmadı (kullanıcı kararı):** aşağıdaki bütün puanlar
kabul kararının verildiği setlerden. C1'e X29 T1–T3, C2'ye X29 T3 eklendiği için Exp 29'un puanlarıyla kıyaslanamaz.

| aşama | değerlendirilen deneme | kabul | çıktı | takım A | 1v1 A | takım B | 1v1 B |
|---|---|---|---|---|---|---|---|
| T0 | | | | 46.5 | 34.0 | 50.8 | 34.6 |
| T1 | 15 | 4 (s4 forced) | a11 s5 | 56.5 | 36.7 | 56.6 | 33.9 |
| T2 | 26 | 4 (s5 forced) | a12 s4 | 59.3 | 37.1 | 63.4 | 34.2 |
| T3 | 37 (yarım) | **0** (s1, s2, s3 forced) | yok (T2'ninki) | | | | |

78 deneme × 5M ≈ 390M adım; 8 kabul. A'yı geçen 14 denemenin 6'sı B'de reddedildi (3'ü takım, 3'ü 1v1).

**Kabul edilen dilimden sonra denemelerin ortalaması (A; ref 58.5, 1v1 tabanı 36.8):**

| nokta | deneme | takım | 1v1 |
|---|---|---|---|
| T2 s4 (a12'nin çıktığı nokta) | 10 | 57.8 | 34.9 |
| T2 s5 | 10 | 56.4 | 33.4 |
| T3 s1 | 10 | 56.8 | 30.1 |
| T3 s2 | 10 | 55.3 | 31.1 |
| T3 s3 | 10 | 54.8 | 32.5 |
| T3 s4 (yarım) | 7 | 54.8 | 34.8 |

**Okuma:**
- **T1 ve T2 iki sette de ilerledi** (T0 → T2: takım A +12.8, B +12.6). Kazancın bağımsız başlangıçlarda ne kadar
  kaldığı ölçülmedi.
- **T3 hiç kabul almadı.** 37 denemenin hiçbiri A'daki takım ref'ini geçemedi (en yüksek 58.2); B hiç ölçülmedi.
- **Çıta büyük ihtimalle şanslı bir puanla yükseldi.** a12 s4, on denemenin sonuncusu ve en iyisiydi (59.3 / 37.1;
  noktanın ortalaması 57.8 / 34.9). Üstüne eğitilen 47 denemenin hiçbiri ref'i iki kuralla birden geçemedi. PFSP gücü
  de 43.8'den 35.9'a düştü (ölçümün standart hatası ~4, tek başına kanıt değil). İki set şansla kabulü zorlaştırıyor,
  10 denemeyle birlikte ortadan kaldırmıyor (10.3).
- **Her dilimde forced bir kez işe yaradı, T3'te yaramadı.** T1 s4 forced edildi (a8), s5 ilk denemede iki sette kabul
  edildi ve 1v1'i 30.8'den 36.7'ye çıkardı (s3'e göre, A); eski kuralla aşama s4'te bitecekti. T3'te ise üç forced
  dilim boyunca takım 56.8'den 54.8'e indi, ~17 saat kabulsüz geçti. 1v1'in yükselmesinde seçimin payı olabilir
  (s1 ve s2'de tabanı geçen yoktu, en yüksek 1v1'li deneme seçildi).
- **B seti daha kolay** (T0'da takım +4.3): ayrı ref'ler gerekliydi.
- **X29 rakipleri T0 için eskilerden zor değil** (A: denk senaryolarda T0 galibiyeti X29'a karşı 65, eski üçe karşı 53);
  C1'i zorlaştırma beklentisi (10.2) T0 için tutmadı.
- **Deneme sırası / delta:** on denemeye varan noktalarda devam edilen deneme çoğunlukla yüksek deltadan geldi (T1 a8,
  T2 a12, T3 a7 ve a17: 0.3; T3 a26: 0.2). Son denemeler hep yüksek delta aldığı için deltanın etkisi deneme sayısından ayrılamıyor.

**Hipotez (10.6):** (a), (b) ve (c) son değerlendirme gerektirdiği için **sınanmadı**. Eğitim setlerinde T3'ün T2'ye bir
şey eklememesi (a)'nın "T3, T1'den en az 2 puan iyi" kısmını T2'nin kazancına bırakıyor.

Modeller (kümede): `train_dir/exp30_team_t1/rollback_best.pt` (a11 s5), `train_dir/exp30_team_t2/rollback_best.pt`
(a12 s4). Log: `train_dir/exp30_team/log.jsonl`.
