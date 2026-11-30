# Takım Eğitimi Tasarımı (Stage 1.5: NvM IPPO) — TASLAK

Durum: tasarım onaylandı (2026-10-14, aşağıda "Kararlar"). Uygulama Sample Factory spike'ıyla başlıyor. İlgili: `TEAM_ENGAGEMENT.md` (aşamalar), `META_POLICY_DESIGN.md` (Stage 2 meta policy, düşük seviye eğitimde hedef atayıcısı), `EXPERIMENTS.md` Exp 21 (başlangıç politikası).

Kapsam: Exp 21'in 1v1 politikası (Stage 1.4 final) üzerine, mavi takımın 2 veya 3 uçak, kırmızı takımın 1-3 uçak olduğu senaryolarda eğitim: **2v1, 2v2, 2v3, 3v1, 3v2, 3v3**. Düşük seviye "engagement" politikası: atanmış bir hedefle dövüşen tek uçak. Hedefi politika seçmez (Stage 2'de meta policy seçecek), bir atayıcı verir.

## Kararlar (kullanıcı, 2026-10-14)

- **Self-play ilk aşamadan:** kırmızı takım en baştan kendi snapshot'larından oluşan bir ligden (başlangıç havuzu = warm-start politikası, Exp 21 final). **Çapalı lig (onaylandı):** kırmızı bölümlerin sabit ~%40'ı çapa rakiplere (Exp 21 1v1 final, eski havuz, takım halinde scripted botlar) ayrılır, kalan ~%60 kendi snapshot'larından. Gerekçe: Exp 21 Stage 1.4 self-play'inde pasiflik (bölüm ~1500 adım, timeout ~%37) ve self-play'de %1 iken eski havuza karşı %7.6 çarpışma ("rakip de kaçar" varsayımı).
- **Tüm düşmanlar vurulabilir** (her atıcı-düşman çifti için ayrı sayaç); WEZ / ofansif şekillendirme yalnız atanan hedefte.
- **Takım ödülü eklenecek** (bölüm 6'daki paylaşımlı terimler).
- **Dostla çarpışma -300** (düşmanla çarpışmayla aynı).
- **Altı senaryo en baştan karışık** (aşamalı müfredat yok; bölüm 9 buna göre tek aşama).
- **Bölüm süresi 450 s** (6750 adım; 1v1'de 180 s).

## 1. Öğrenme düzeni

- **IPPO, parametre paylaşımlı:** mavi takımdaki her uçak aynı politikayı kullanan ayrı bir ajan. Her uçak kendi gözlemini görür, kendi eylemini seçer. Merkezi eleştirmen yok (ilk sürüm).
- **Kırmızı takım self-play ligi:** kırmızı uçakları havuzdan çekilen donmuş politikalar uçurur; havuz baştan Exp 21 final'iyle başlar ve takım eğitiminin kendi snapshot'larıyla büyür (Exp 21 Stage 1.4'teki lig gibi, artık takım halinde). Önerilen çapa payı için "Kararlar"a bak.
- **Başlangıç:** Exp 21 Stage 1.4 final'inden warm-start (gözlem v3, eylem 4 kanal, kurallar Exp 21).

## 2. Ortam: `TeamDogfightEnv` (yeni)

- N mavi + M kırmızı uçak, her biri kendi JSBSim modeli. Adımlama `base_env` ile aynı (60 Hz x 4 alt adım, aktüatör gecikmesi 0.25).
- Ödül ve geometri kodu `SelfPlayDogfightEnv`'den, uçak çifti bazında çalışan fonksiyonlara ayrılarak yeniden kullanılır.
- **Regresyon testi (şart):** N = M = 1 iken yeni ortam, aynı tohumlarla `SelfPlayDogfightEnv` ile bit-bit aynı ödül, bitiş ve gözlemi üretmeli. Yoksa 1v1 sonuçlarıyla karşılaştırma anlamını yitirir.

## 3. Hedef atayıcısı (meta policy yerine geçici)

`META_POLICY_DESIGN.md`'deki karar: hedef rastgele ama süreklilikle atanır, meta'nın ileride vereceği dağılımı düşük seviye politika görmüş olsun.

- **Ne zaman:** bölüm başında, hedef ölünce ve her K saniyede bir (ör. 10-20 s, rastgele), aksi halde hedef sabit.
- **Kimi:** canlı düşmanlar arasından karışım: en yakın %50, en tehditli (burnu bize ya da bir dostumuza dönük olan) %25, rastgele %25.
- Aynı hedefe birden fazla mavi atanabilir.
- Hedef değişince hedef bloğunun geçmişi (lag çerçeveleri) sıfırlanır.

## 4. Gözlem (v3, değişmiyor)

- **Slot 0 (hedef):** atanan düşman, geçmişli (100/50/2/1/0 adım).
- **Ek düşmanlar:** hedef hariç en yakın 2 canlı düşman, yalnız anlık çerçeve.
- **Dostlar:** en yakın 2 canlı dost (10 özellik: LOS, mesafe, kapanma, yön, hız, irtifa farkı).
- **Geçerlilik bayrakları:** boş ya da ölü yuvalar 0.
- **Warm-start düzeltmesi:** 1v1 eğitimde ek düşman ve dost yuvaları hep sıfırdı, bu girdilerin ilk katman ağırlıkları hiç eğitilmedi (rastgele başlangıç değerinde). Yükleme sırasında bu ağırlıklar (pi ve vf) **sıfırlanır**: başlangıçta politika 1v1 ile aynı davranır, yeni girdileri eğitimle öğrenir. Testle doğrulanır.

## 5. Kurallar

- **Kill:** Exp 21 kuralı (500-3000 ft, 3 derece koni, 5 ardışık adım, hedefin ATA'sı >= 45 derece), her (atıcı, düşman) çifti için ayrı sayaç. Öneri: **herhangi bir düşman** vurulabilir, sadece atanan hedef değil.
- **Şekillendirme hedefe özel:** WEZ ödülü, `offensive_reward` ve yönlendirme sadece atanan hedef için. Hedefin anlamı korunur.
- **Tehdit tüm düşmanlardan:** danger penalty, bize burnu dönük olan en tehlikeli düşmandan (max).
- **Çarpışma riski tüm uçaklardan:** CPA uyarısı ve 200-500 ft bant cezası dost ve düşman tüm uçaklara karşı (en kötüsü). Herhangi iki uçak 200 ft içinde: ikisi de düşer.
- **Crash:** 1000 ft altı. Sınır dışı: takım merkezinden çok uzaklaşma (değer açık).
- **Bitiş:** bir takım tamamen düşerse ya da süre dolarsa. Süre 450 s (karar). Süre dolması berabere.

## 6. Ödül

- **Bireysel (Exp 21 seti):** kill +300 atıcıya, ölüm -300 ölen uçağa (vurulma, çarpışma, crash), diğer tüm terimler Exp 21 ile aynı.
- **Takım terimleri (yeni, config'te ağırlıklı):** bir dost kill alınca diğer canlı mavilere +50, bir dost ölünce diğer canlı mavilere -50, bölüm sonunda takım kazanırsa canlı mavilere +100.
- **Dostla çarpışma:** düşmanla çarpışmayla aynı (-300 ikisine de).
- Amaç: saf bireysel ödülde IPPO bencil davranır (aynı düşmana herkes saldırır, dostu korumaz). Küçük paylaşımlı terimler işbirliğine yön verir, bireysel kredi hâlâ baskın kalır.

## 7. Ölü uçaklar (Sample Factory) — spike sonucu (2026-10-14)

Kaynak kod ve oyuncak bir 3 ajanlı ortamla doğrulandı (`sample_factory` `3d48f55`, non-batched sampling, eğitimlerimizin kullandığı varsayılan):

- **Ölü ajan:** env o ajan için `info["is_active"] = False` döndürür; Sample Factory sonraki adımlarını `policy_id = -1` ile işaretler, öğrenici bunları maskeler (`valids`). Ölüm adımı (terminated=True, -300) normal öğrenilir. Senkron ve asenkron modda çalışıyor.
- **Ajan sayısı ortam başına sabit = 3** (tüm ortamlarda aynı olmalı). Çoklu ajan ortamı bölüm sonunda kendini sıfırlar (oto-reset).
- **Baştan pasif ajan** (2 mavili senaryoda boş 3. yuva) asenkron modda eğitimi kilitliyor (0 örnek), senkron modda çalışıyor. Çözüm (iki modda da çalışıyor): boş yuva sıfırlamada aktif, ilk adımda terminated + `is_active=False`. Bölüm başına 1 boş geçiş, önemsiz.
- **Senkron mod batch kuralı:** `num_workers x num_envs_per_worker x 3 x rollout` = `batch_size x num_batches_per_epoch` (tam kat) olmalı; config'ler buna göre.
- Oyuncak ortam: oturum scratch'inde `spike/toy_ma.py` (repo dışı).

## 8. Senaryolar ve başlangıç koşulları

- **Senaryo çekimi:** her bölümde (N, M), {2v1, 3v1, 2v2, 3v2, 2v3, 3v3} arasından ağırlıklı, artı küçük bir 1v1 payı (%10, unutmamak için).
- **Takım başlangıcı:** takımlar 3-15 nm arası, her takım kendi içinde formasyon ya da dağınık (1500-10000 ft aralık), takım bazında kafa kafaya / ofansif / defansif / rastgele (1v1'deki mixed IC'nin takım hali), enerji yayılımı 1v1'deki gibi.
- **Dostlar arası başlangıç mesafesi en az 1500 ft** (başlangıçta dost çarpışması olmasın).

## 9. Aşama (karar: tek aşama, altı senaryo karışık)

| Deney | Senaryolar | Kırmızı takım | Süre | Kapı |
|---|---|---|---|---|
| Exp 22 (Stage 1.5) | 2v1, 3v1, 2v2, 3v2, 2v3, 3v3 karışık (+1v1 %10) | çapalı self-play ligi: ~%60 kendi snapshot'ları, ~%40 çapa (Exp 21 final, eski havuz, takım botları) | ~200M ajan adımı | sabit rakiplere karşı senaryo başına win oranı (değer açık) |

Self-play'de eğitim içi win oranı ilerlemeyi göstermez (rakip de güçlenir); ilerleme `eval_team.py` ile sabit rakiplere karşı ölçülür ve pasiflik (timeout payı, bölüm uzunluğu) baştan izlenir.

## 10. Ölçütler

Senaryo başına: win / berabere / yenilgi, kill/kayıp oranı (exchange ratio), dost-dost çarpışma, düşmanla çarpışma, crash, ilk kill'e kadar süre, hayatta kalma, iki mavinin aynı düşmana aynı anda saldırma oranı, "karşılıklı destek" (bir mavinin, dostuna saldıran düşmanı vurma oranı). Hepsi `episode_extra_stats` ile senaryo etiketli loglanır.

## 11. Değerlendirme

- `eval_team.py` (yeni): mavi politika, senaryo başına 50-100 bölüm, deterministik. Kırmızı setleri: (a) Exp 21 1v1 final, (b) eski havuz (12.3.4 final vb.), (c) takım halinde scripted botlar.
- Taban çizgisi: aynı senaryolarda Exp 21 1v1 final'inin kendisi (takım eğitimi olmadan). Takım eğitiminin kazancı bununla ölçülür.
- Görselleştirme: `watch_2v2.py` (zaten NvN, takım başına farklı politika).

## 12. Hesaplama

Her ortam adımında N+M uçak (en fazla 6) simüle edilir, N örnek üretir. 3v3'te 6 model / 3 örnek, 1v1 ile aynı oran (2/1). 2v3'te 5/2 (%25 daha pahalı), 2 mavili senaryolarda boş üçüncü ajan yüzünden ek kayıp. Tahmini: ~12-18k örnek/s, 100M örnek ~2 saat.

## 13. Uygulama sırası

1. Sample Factory çoklu ajan spike'ı (bölüm 7).
2. `TeamDogfightEnv` + N = M = 1 regresyon testi.
3. Hedef atayıcısı + testleri.
4. SF çoklu ajan sarmalayıcısı (ölü ajanlar, sabit ajan sayısı, senaryo etiketli metrikler).
5. Warm-start'ta yeni girdi ağırlıklarının sıfırlanması + test (1v1 davranışı değişmiyor).
6. `eval_team.py`, ölçütler, config'ler (`exp22_*`).
7. Kısa duman testi (birkaç milyon adım), sonra Exp 22.

## 14. Riskler

- Sample Factory çoklu ajan entegrasyonu (ölü ajanlar, sabit ajan sayısı) beklenenden zor olabilir. Alternatif: tek ajanlı sarmalayıcı (her env örneği tek bir maviyi öğrenir, diğer maviler aynı politikanın donmuş kopyası). Daha basit ama on-policy değil.
- Ödül kredisi gürültüsü: takım terimleri bireysel krediyi bulanıklaştırabilir.
- Atayıcının oynaklığı: hedef değişimleri öğrenmeyi zorlaştırabilir.
- Dost çarpışmaları ilk dönemde baskın olabilir (2v6 görselleştirmede gördük).
- Donmuş kırmızı rakipler zayıf kalırsa kolay zafere aşırı uyum. Lig gerekli.
- Gözlem en fazla 3 düşman ve 3 dost (kendi dahil) taşıyor. 3v3'ün ötesi yeni tasarım ister.
