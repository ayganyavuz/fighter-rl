# Han baseline: literatürden kural tabanlı rakip ve kıyaslama planı

Amaç: modellerimizin gücünü yalnızca kendi botlarımıza ve kendi modellerimize karşı değil, **literatürde tarifi olan bağımsız bir rakibe** karşı ölçmek ve sonucu o makalenin kendi tablosuyla yan yana koymak.

Kaynak: Han, Cheng, Lv, *Interpretable DRL-based Maneuver Decision of UCAV Dogfight*, arXiv 2407.01571 (`https://arxiv.org/abs/2407.01571`). Kod: `tasks/dogfight/han_bot.py`, `tasks/dogfight/eval_han.py`, testler `tasks/dogfight/test_han_bot.py`.

## 1. Neden Han?

| Aday | Durum |
|---|---|
| AlphaDogfight (Pope ve ark., DeMay ve ark.) | APL botlarının (Zombie, Rosie, BASIC, BUD FSM) yalnızca seviye tarifi var; kural, eşik ve sonuç yok. Heron / Lockheed ajanları yayımlanmamış. Kullanılamaz, yalnızca çerçeve olarak (`literatur/alphadf.pdf`, `36-02-DeMay.pdf`). |
| LAG / CloseAirCombat (GitHub) | Repoda hazır dogfight politikası yok (`baseline_model.pt` bir kafa-yönü kontrolcüsü). |
| TOPGUN 2026 repoları | Ağırlık yok, yarışma sunucusuna bağlı. |
| **Han ve ark.** | Kontrol yasası, 8 manevra, karar ağacı ve **tüm eşikler** makalede. **Sonuç tablosu var** (Tablo I: 8 rakip varyantına karşı kazan/kaybet/beraberlik, 400 bölüm). F-16 modeli bizimkiyle aynı veri kökenli görünüyor (JSBSim dosyası NASA TP-1538 rüzgar tüneli verisini referans veriyor, Han Stevens & Lewis kullanıyor; bu eşdeğerlik doğrulanmadı) ve yüzey sınırları aynı (kanatçık ±21.5°, elevator ±25°, dümen ±30°). Kodu açık (lisanssız, biz kopyalamadık; birimleri doğrulamak için okuduk). |

Sınırlar: tek araştırma grubu, tek ağaç ailesi, rakibi yenen ajan DDQN (8 manevradan seçen). Bizim modeller PPO ile doğrudan kumanda eden politikalar.

## 2. Han'ın rakibi

Üç katman (makale Bölüm III, kod `controller.py` / `strategy.py` ile birimleri doğrulandı).

**Manevra kütüphanesi (8):** düz uçuş, tırmanış, lopping (somersault), split-S, tutum takibi (burun hedefe), pozisyon takibi (hız vektörü hedefe = pure pursuit), high yo-yo, low yo-yo.

**Kılavuzluk formülleri (hepsi derece cinsinden hata):**
- Pozisyon takibi için istenen yol açıları LOS'tan: `χd = atan(−Δp3/√(Δp1²+Δp2²))`, `ζd = atan2(Δp2, Δp1)`; tutum takibinde aynı açılar Euler açısı (θ, ψ) ile karşılaştırılır.
- Yük: `pitch_yük = V·clip(0.02·hata_pitch°, ±1) + g·cosχ`, `yaw_yük = V·clip(0.02·hata_yaw°, ±1)·cosχ`; hız çerçevesine döndürülüp `yük = clip(−yük_z/g, −1, 5)` (5 g tavanı), `αd = clip(4·yük, −4°, 20°)`, istenen yatış `φd = atan2(yaw_yük, pitch_yük)`.
- Yo-yo: pozisyon takibi, dikey ofsetle (`+` high, `−` low): `Δh = 0.1·V²/(2g)` (makalede `V²/g` yazıyor, kodda `/2g`; kodu esas aldık).
- Lopping: `α=30°`, yatış 0 (ya da ters ise 180°). Split-S: aşama 1 `α=0°`, yatış 180°'ye; aşama 2 `α=30°` pitch > 2°'ye kadar; sonra düz uçuş.

**Alt seviye:** α için PID (elevator), yatış için P (aileron), kayma β için PD (rudder), gaz: Mach < 0.9 ise tam, değilse sıfır; lopping ve split-S'te hep tam (makaledeki P-kazancı yerine kodda aç-kapa var).

**Karar ağacı (sıra: koruma → kaçış → yo-yo → takip), eşikler makaleden; tek sapma yükseklik koruması (1500 m):**

| Adım | Koşul | Manevra |
|---|---|---|
| Yükseklik koruması | irtifa < **1500 m** (makalede 1000 m, bkz. bölüm 3) | tırmanış |
| Hız koruması | Mach < 0.3 | düz uçuş |
| Yo-yo | mesafe > 3000 m, ATA < 30°, 30° < AA < 60° | yer hızım < hedefinki ise low, değilse high |
| Kaçış | mesafe ≤ 3000 m, ATA > 120° ve AA > 120° | benim irtifam > hedef ise lopping, değilse split-S |
| Takip | mesafe > 3000 m **ya da** ATA > 30° | pozisyon takibi, aksi halde tutum takibi |

**8 varyant** (`han_<SP><ES><YY>`, bit = 1 açık): SP = iki koruma birlikte, ES = kaçış, YY = yo-yo. Satır–anahtar eşlemesi PDF'teki tablonun ✓ işaretleriyle **teyit edildi**. Makalenin yorumuyla uyumlu: koruma en etkili, kaçış yalnızca korumayla birlikte işe yarıyor, yo-yo neredeyse etkisiz.

Takip (pozisyon / tutum takibi) her varyantta açık; diğer üç kural açılıp kapanarak 8 varyantı verir. Satır numaraları makalenin Tablo I'indekiyle aynı:

| Satır | `han_SPESYY` | Açık kurallar | Bot ne yapar |
|---|---|---|---|
| 1 | `000` | yalnız takip | Zemini ve rakibin arkasına geçmesini umursamadan ajanı körü körüne takip eder. |
| 2 | `100` | SP | Takip eder; irtifa < 1500 m ise tırmanır, Mach < 0.3 ise düz uçup hız toplar. |
| 3 | `010` | ES | Rakip kuyruğuna oturunca (mesafe ≤ 3000 m, ATA > 120°, AA > 120°) lopping ya da split-S yapar; zemin koruması yok. |
| 4 | `001` | YY | Uzaktan (> 3000 m) nişan alırken (ATA < 30°, 30° < AA < 60°) yaklaşma hızını ayarlamak için high / low yo-yo yapar. |
| 5 | `011` | ES + YY | Koruma yok; kaçış ve yo-yo açık. |
| 6 | `101` | SP + YY | Koruma ve yo-yo açık, kaçış yok. |
| 7 | `110` | SP + ES | Koruma ve kaçış açık, yo-yo yok. |
| 8 | `111` | SP + ES + YY | Hepsi açık, botun en tam hali. |

Han Tablo I (DDQN ajanı, kazan / kaybet / beraberlik %, 400 başlangıç):

| SP | ES | YY | Kazan | Kaybet | Beraberlik |
|---|---|---|---|---|---|
| – | – | – | 54.00 | 30.50 | 15.50 |
| ✓ | – | – | 70.75 | 15.25 | 14.00 |
| – | ✓ | – | 56.50 | 30.50 | 13.00 |
| – | – | ✓ | 53.00 | 31.50 | 15.50 |
| – | ✓ | ✓ | 55.75 | 31.25 | 13.50 |
| ✓ | – | ✓ | 70.00 | 15.25 | 14.75 |
| ✓ | ✓ | – | 85.50 | 9.50 | 5.00 |
| ✓ | ✓ | ✓ | 85.75 | 9.25 | 5.00 |

Sekiz satırın kazanma ortalaması 66.4.

## 3. Bizim ortama uyarlama: verilen kararlar

| Konu | Karar | Neden |
|---|---|---|
| Karar sıklığı | Bot manevrayı **her adımda (15 Hz)** seçer. Lopping, split-S ve yo-yo seçildikten sonra **en az 1 sn** (15 adım) sabit kalır. | Bizim modeller 15 Hz karar veriyor; 1 sn'lik botu zayıflatırdı. Çok aşamalı manevralar her adım yeniden değerlendirilirse yarıda kesilir. |
| Başlangıç koşulları | Makalenin üreteci, **bizim eğitim dağılımımızla kesişen aralığa** kırpıldı (`ic_mode="han"`): her uçak bağımsız, kuzey/doğu ±3 km, **irtifa 10-20 bin ft** (makalede 3-8 km), **Mach 0.5-0.9** (makalede 0.3-0.9), pitch=roll=0, yaw ±180°, iki uçak arası **> 2220 m (7283 ft)** (makalede 500 m); Mach → CAS çevrimi ISA ile. | Makalenin tam aralığı bizim eğitim desteğimizin dışına taşıyor: başlangıçların %34'ü Mach 0.5 altında, bizim eğitim başlangıçlarında en düşük Mach ~0.47-0.50 (medyan 0.78). Kırpma makalenin Mach/irtifa desteğinin ~%41'ini tutuyor. Mesafe de kırpıldı: 500 m ile başlangıçların %22'si 7283 ft'ten yakındı (eğitim karışımında %6; < 5000 ft: %8.9'a karşı %0.4), 2220 m eşiği eğitimdeki en yakın yapılandırılmış başlangıçla (offensive/defensive, IC ofseti 0.02°) aynı. Açı geometrisi dağılımı (yaw ±180°) makaledeki gibi. Tek başlangıç seti, ayrı ad yok. |
| Bitirme / kill kuralı | **Bizimki:** WEZ 3000 ft, 15°, 16 adım tut; yere çakılma < 1000 ft; sınır dışı; 180 sn zaman aşımı. | Modellerimiz bu kurallar için eğitildi; Han'ın kuralı (ATA<2°, 100-1000 m, sürekli hasar) neredeyse hiç kill vermez. |
| g sınırı | Bot, bizim politikalarımızın cezalandığı eşiğe bağlı: **9 g** (`g_limit_penalty` g > 9 ya da g < −3'te). Bot çekişini 9 ile 10.5 g arasında söndürür; başka bot-yanlı sınırlayıcı yok (aynı uçak, aynı stick aralığı). Han'ın kendi tavanı 5 g'lik yük kırpması ve α ≤ 20°, bu botun tasarımında aynen duruyor. | Adillik: iki taraf da aynı uçak ve aynı g sınırıyla uçsun. Bizim modellerde bu sınır sert değil, eğitimdeki ceza; bot için sert sınır. Rapor her iki tarafın G > 9 (ya da < −3) adım oranını ayrı gösteriyor. (İlk tasarımda 8 g ve dinamik basınca bağlı stick sınırı vardı, botu modellerden daha kısıtladığı için kaldırıldı.) |
| Kontrol arayüzü | JSBSim F-16 fly-by-wire: aileron komutu = yuvarlanma hızı komutu, elevator komutu = g/pitch-rate komutu (negatif = çek). Han'ın yüzey sapması PID'leri bu arayüze göre ölçeklendi: aileron `0.07/21.5` per derece (Han'ın oranı), elevator α-PI `Kp=0.05, Ki=0.15` (türev terimi 0: FBW zaten sönümlüyor, türev döngüyü bozdu), rudder `12/30`, `4/30`. | Ölçümle ayarlandı (`test_han_bot.py`): α adım cevabı salınımsız, ±1.5° içinde. |
| Yükseklik koruması (B) | Koruma eşiği **1000 m → 1500 m** (tek bot ailesi `han_*`; başka seviye yok, split-S irtifa kapısı gibi ek kural eklenmedi). Yalnızca SP açık varyantları etkiler. | Bizim F-16 kurtarmada Han'ın açık döngü modelinden daha az g çekiyor (8 g tavan, stick dinamik basınca bağlı) ve çakılma zeminimiz Han'dan ~300 m yüksek. Eşik değeri kullanıcı kararı. |
| Botun kill'i | Han'ın DT'si ateş ediyor (kendi tablosunda kayıp %9-31). Scriptli botlarımızın kill kuralı yoktu (`symmetric_wez` yalnızca league). Han botunda aynı simetrik kural açık: rakip 3000 ft / 15° / 16 adım tutarsa bizim `defeat`'imiz; bizim sayacımız gibi botun sayacı da biz onu kendi WEZ'imizde tutuyorsak ilerlemez (yüz yüze kural, bkz. bölüm 5 madde 5). Eski botlar ve eğitim değişmedi. Testle doğrulandı (`test_bot_can_kill_with_symmetric_wez`, `test_mutual_lock_stalls_the_bots_counter_too`). | Aksi halde "Kaybet" yalnızca kendi çakılmamızdan gelirdi ve kazanma oranı şişerdi (ilk koşu bu yüzden çöpe atıldı). |
| Algı | Bot mükemmel durum bilgisiyle çalışır (makaledeki gibi). Gürültü yok. | Karşılaştırma temiz kalsın. |
| Eğitim botlarına dokunmama | `han_*` davranışları `SCRIPTED_BEHAVIORS`'ta **değil**; `mixed` ve eski eğitimler hiç görmez. Testle doğrulandı. | Eski deneylerin sonuçları değişmesin. |

## 4. Kıyaslama düzeni

- **Kim kime karşı:** her model (agent_1, deterministik) × 8 varyant × **20 bölüm**. Aynı 20 başlangıç her modele ve her varyanta uygulanır (tohum yalnızca bölüm indeksine bağlı), yani tam eşleşik.
- **Sonuç eşlemesi (makaledeki gibi):** Kazan = bizim kill'imiz ya da rakibin çakılması; Kaybet = rakibin kill'i ya da bizim yere çakılmamız; Beraberlik = zaman aşımı, havada çarpışma (makalede iki taraf da düşüyor, beraberlik), karşılıklı çakılma, sınır dışı. Raporda tam sonuç sınıfları da var; kill ile rakip çakılması ayrı sütun.
- **Karşılaştırma:** 8 varyantın havuzlanmış kazanma oranı (n=160, ±~7 puan) Han'ın 8 satır ortalaması 66.4 ile; varyant başına n=20 tek başına yorumlanmaz (±~18 puan). Ayrıca varyant-varyant profil (koruma ne kadar etkili vb.) yan yana.
- **Model listesi:** Stage 4/5 (N50, N100, R30, R50, R75; 12 checkpoint) önce. Sonra Exp 11'den itibaren her koşunun **son + pik** checkpoint'i (liste onaya sunulacak).
- **Komutlar:**
  ```
  python -m tasks.dogfight.test_han_bot
  python -m tasks.dogfight.eval_han run    --spec tasks/dogfight/eval_specs/han_stage5.json --out tasks/dogfight/eval_results/han/stage5.jsonl --workers 4
  python -m tasks.dogfight.eval_han report --results tasks/dogfight/eval_results/han/stage5.jsonl --spec tasks/dogfight/eval_specs/han_stage5.json --out tasks/dogfight/eval_results/han/stage5.md
  ```

## 5. Bilinen farklar ve uyarılar (rapora yazılacak)

1. **Uçak modeli:** Han kendi 6-DOF F-16'sı (Stevens & Lewis, açık döngü), biz JSBSim F-16 (muhtemelen aynı veri kökeni, doğrulanmadı; ama kendi FBW kumanda katmanı var). Kazançlar yeniden ayarlandı.
2. **Ajan türü:** onların ajanı 8 manevradan seçen DDQN (1 sn), bizimkiler doğrudan kumanda eden PPO (15 Hz). Bu yüzden "aynı rakip mantığına karşı aynı tür tablo", sayıların birebir eşitliği değil.
3. **Kill kuralı ve süre:** bizim kural (15°, 16 adım, 180 sn); Han'da ATA<2°, 100-1000 m, sürekli hasar, 300 sn.  -> 3 derecelik v2'de de bu test yapılacak, asil adil kıyaslama orada
4. **Çakılma eşiği:** bizde 1000 ft (Han'da ~10 ft), bot daha kolay "çakılmış" sayılır; bunu dengelemek için botun yükseklik koruması eşiğini 1000 m'den 1500 m'ye çıkardık (yalnızca SP açık varyantları etkiler).
5. **Kill sayacı simetrisi (yüz yüze kural):** bizim sayacımız yalnızca rakip bizi kendi WEZ'inde tutmuyorken artar (karşılıklı kilitte ilerlemez). Han botunun sayacına da aynı kural uygulandı: bot bizi 3000 ft / 15° içinde tutuyor ama biz de onu tutuyorsak ikisinin de sayacı ilerlemez, sadece birinin kilidi tek taraflıysa o taraf kill'e ilerler. Bu düzeltme yalnızca han botu için geçerli (`dogfight.py`, `_han_bot` kontrolü); lig rakiplerinin eski tek yönlü sayacı eğitim davranışını değiştirmemek için olduğu gibi duruyor.
6. **g sınırı asimetrisi:** bizim modellerde 9 g bir eğitim cezası (sert sınır değil, G > 9 adımları %3-9 civarında olabiliyor), botta ise 9 g'den sonra sert söndürme var. Bot bu yüzden biraz daha kısıtlı olabilir; farkı görmek için rapor her iki tarafın G > 9 adım oranını ayrı sütunda veriyor.
7. **Botun kendi çakılması (ağacın doğal zayıflığı):** modelimiz botun kuyruğuna oturunca (ATA > 120°, AA > 120°) bot yüksek hızda (Mach 0.9+) alçak bir dalışta split-S'e giriyor (yarıçap ~2 km) ve çıkamıyor. Kontrollü testte split-S 25 000 ft'ten başlayınca bot zeminin çok üstünde kalıyor (en düşük ~8 000 ft üstü), 15 000 ft'ten başlayınca ~9 300 ft kaybediyor. Han'ın Tablo I'indeki eğilimle (koruma ve kaçış açıkken ajanın kazanması artıyor) olası ama **kanıtlanmış bir bağ değil**: Han kendi yorumunda bunu irtifa korumasını ve kaçışı sömüren "Dive and Chase" taktiğiyle açıklıyor; kendi zemin eşikleri de bizimkinden çok daha düşük (~10 ft). Han'ın "Kazan" sütunu rakibin zemine çarpmasını da kazanma sayıyor, bizim "Kazan" tanımımız aynı (kill + rakip çakıldı), yani karşılaştırma bu açıdan eşit; saf kill oranı ek sütun. Bu yüzden raporda **kill** (`victory`) ile **rakip çakıldı** (`opp_crash`) ayrı gösteriliyor.
8. **Bot gürültüsüz mükemmel bilgiyle çalışıyor.** Başlangıç seti makalenin dağılımının bir alt kümesi (Mach 0.5-0.9, 10-20 bin ft, ikili arası > 2220 m); makalenin tam aralığıyla sonuçlar birebir aynı olmayabilir. Tam aralıkta (Mach 0.3-0.9, 3-8 km) ön ölçümde N100'ün adım-Mach medyanı 0.89'dan 0.65'e düşüyordu (eğitimde seyrek görülen rejim), bu yüzden kırpma yapıldı; bu yorum nedensel olarak sınanmadı.
