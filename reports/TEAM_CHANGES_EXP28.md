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
