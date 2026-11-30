# Self-play tasarımı (E24.3 Stage 1.4'ün yerine): güç ağırlığı + PFSP

Durum: uygulandı ve test edildi (bölüm 11), üç koşu (A, B, C) kümede başlatılmayı bekliyor.
Kapsam: PFSP (A, bölüm 2-9), switching (B, bölüm 10) ve ikisi birden (C). Config'ler, dosya değişiklikleri ve komutlar bölüm 11'de.

## 1. Amaç ve hipotez

E24.3 Stage 1.4 (league self-play) şu sorunları gösterdi: 50M'de en iyi nokta, sonra pasifliğe kayma (zaman aşımı %5.9 → %19.4,
çoğu defansif başlangıçta) ve yol vermeyen rakibe karşı kör nokta. Yeni koşu Stage 1.2 finalinden başlar ve Stage 1.4'ün yerine geçer.

**Hipotez:** Havuz rakiplerini (a) kendi başına güçlü olanlara ve (b) öğrencinin o an yenemediklerine doğru ağırlıklandırırsak,
ve sabit bir bot katmanını çıpa olarak tutarsak, pasifliğe kayma durur, öğrencinin unuttuğu/yenemediği rakipler görülmeye devam eder
ve yol vermeyen rakibe karşı performans Stage 1.4'ten iyi olur.
Çürütme ölçütü: Stage 1.4 ile kıyaslandığında zaman aşımı oranı yine artıyorsa veya defansif başlangıçlarda ve pursuit botlara karşı
eşli maçlarda iyileşme yoksa hipotez desteklenmez.

## 2. Rakip dağılımı: iki katman

İsimler (karışmasın diye):
- `P_bot(i)`: havuzdaki **cp'lerin** botlara karşı skoruna göre seçilme olasılığı (kullanıcının formülündeki eski `P_Han`).
- `P_PFSP(i)`: öğrencinin yenemediği cp'lere göre seçilme olasılığı.
- `scripted_prob`: bölümlerin ne kadarında rakibin **script'li bot** (cp değil) olduğu payı (ayrı bir katman).

```
P(rakip) = scripted_prob · P_script_bot  +  (1 - scripted_prob) · P_havuz
P_havuz(i) = 0.5 · P_bot(i) + 0.5 · P_PFSP(i)
```

İki bileşen de karıştırılmadan önce kendi içinde olasılığa normalize edilir. Sebep: ölçekleri farklı (P_bot ağırlıkları 0.02-0.3,
PFSP ağırlıkları 0.02-1.0), normalize etmezsek biri diğerini ezer.

- **Script'li bot bölümleri (`scripted_prob`)** havuzdan ayrı bir katman olarak kalır. Sebep: sabit bir çıpa. Bot ağırlıkları bir kez
  belirlenir (1/3 pure pursuit, 1/3 lead pursuit, 1/3 eski altı bot) ve öğrenci değiştikçe oynamaz. Pasifliğe kaymaya ve kör noktaya
  karşı koruma bu katmandan gelir.
- **`scripted_prob` = 0.15, değişmiyor (kullanıcı kararı):** eski altı bot %5, pure pursuit %5, lead pursuit %5, yani E24.3 Stage 1.4'teki
  ayarın aynısı (`scripted_weights: [1,1,1,1,1,1,6,6]`). Sebep: A koşusunun Stage 1.4'ten tek farkı havuz örneklemesi
  (`P_bot` + PFSP) olsun, bot payını da oynarsak fark hangisinden geldi bilemeyiz. Risk: Stage 1.4'te bu pay pasifliğe kaymayı
  engellemedi (ama o koşuda havuz düz örnekleniyordu). A yine kayma gösterirse bot payı sonraki koşuda artırılır.

## 3. P_bot(i): cp'nin botlara karşı gücü, Han'ın yerini alır

Fikir: bir cp botları çok yeniyorsa güçlüdür, o yüzden seçilme olasılığı yüksek olur.

23.2'de her havuz üyesi (cp) Han ağacına karşı bir kez oynatılıyor ve ağırlığı `max(han_win - 0.5, 0.02)` oluyordu
(`pool_gate.py`, `pool_weights.py`). Yeni düzen:

- Han eğitimden **tamamen çıkar**. Sebep: Han'ı eğitimde hiç kullanmayıp yalnızca eğitim sonunda test seti olarak kullanmak istiyoruz
  (eğitim dışı, temiz bir genelleme ölçüsü; AlphaStar'daki 17 doğrulama stratejisiyle aynı fikir).
- Yerine üç grup: **pure pursuit, lead pursuit ve scripted (altı eski botun ortalaması)**. Her cp bu üç gruba karşı, grup başına 100 eşli
  başlangıçla, havuza girerken bir kez ölçülür (cp sabit olduğu için tekrar ölçmeye gerek yok).
- Skor = üç grubun zafer oranının ortalaması. Ağırlık: `w = max(skor - 0.7, 0.02)`.
  - Sebep: "0.7 üstüyse orantılı, altıysa 0.02" isteğini sert eşik yerine sürekli forma çevirmek (`weighting: {base: 0.7, floor: 0.02}`,
    mevcut koddaki fonksiyonla aynı). Sert eşik, 60-100 bölümlük ölçüm gürültüsünde (SE ≈ 0.05-0.06) 0.7 civarında titreşirdi.
  - Taban 0.02: zayıf cp havuzdan tamamen çıkmaz, ama çok seyrek görülür (çeşitlilik/unutma kontrolü için).
- Karar (kullanıcı): skor üç grubun ortalaması olarak kalır, scripted grubu çıkarılmaz. Bilinen sonuç: altı eski bot hep ≈%100
  olduğundan ortalama fiilen `(pure + lead + 1) / 3` olur ve 0.7 tabanı pure ve lead ortalaması için yaklaşık 0.55'e denk gelir.
- Dikkat: botlara karşı skorlar doygun olabilir (%90+). Eşik ve taban, mevcut cp'lerin bu üç gruba karşı gerçek skor dağılımına bakılarak
  doğrulanmalı (kodlamadan önce).

## 4. PFSP bileşeni (P_PFSP)

Her 5M adımda öğrencinin **o anki** snapshot'ı havuzdaki her üyeye karşı arka planda oynatılır (`pfsp_gate.py`; kuyruk ve alt süreç
yapısı `pool_gate.py`'nin aynısı, maçlar `eval_matchups.play_cell` ile `pfsp_eval.py` üzerinden).

- **p_i = öğrencinin cp_i'ye karşı zafer oranı**. Zaman aşımı ve çarpışma zafer sayılmaz. Sebep: bizde zaman aşımı zaten cezalı
  (`truncation_penalty`: -100, yenilgi -300), yani kötü bir sonuç. PFSP'nin görevi "öğrencinin hâlâ bitiremediği rakibi bul"; kaçan veya yol
  vermeyen rakip bu yüzden yüksek ağırlık alır. Bu, Exp 24.1 fiyatlamasıyla tutarlı.
- **Ağırlık: `w_i = max((1 - p_i)^2, 0.02)`** (AlphaStar'ın f_hard'ı, p=2). Tipik p aralığında (0.1-0.6) zor rakip kolay rakibe göre
  yaklaşık 3-5 kat sık çıkar, kolay olan tamamen kaybolmaz. Üs config'te `pfsp.power`.

  | p | 0.9 | 0.6 | 0.5 | 0.3 | 0.1 | 0 |
  |---|---|---|---|---|---|---|
  | w | 0.02 | 0.16 | 0.25 | 0.49 | 0.81 | 1.0 |

- **Üye başına üst sınır %25**, kırpıp fazlalığı diğerlerine kendi paylarıyla orantılı dağıtır (gerekirse tekrarlar). Sebep: p≈0 olan tek
  bir üye (ör. sürekli kaçan bir snapshot) tüm havuz payını yutmasın. Küçük havuz: 4'ten az üyede %25 ulaşılamaz, sınır `max(%25, 1/n)`
  olur. Havuz tek üyeyle başladığı için (bölüm 5) 4. üyeye kadar (15M adım) eşit olasılıklıdır, %25 sınırı 5. üyeden (20M) itibaren
  geçerli. Sınır küçük havuzda sıkı kaldığı için PFSP'nin etkisi ilk ≈35M adımda (8 üyeye kadar, pay farkı en fazla 2 kat) hafiftir,
  havuz büyüdükçe artar.
- **Yumuşatma:** `p_yeni = 0.5·ölçüm + 0.5·p_eski`. Sebep: rakip başına 60 bölümde p'nin SE'si ≈ 0.065, tek şanssız tur ağırlığı
  zıplatmasın. Bedel: öğrenci bir cp'yi gerçekten unuttuğunda p yaklaşık 2 turda (10M adım) yetişir.
- **Yeni snapshot p = 0.5 ile girer.** Önce havuzdaki herkese karşı ölçülür, sonra havuza girer (kendisiyle ölçülmez). İlk ölçümde
  0.5 varsayımıyla karışır. Sebep: önceki ölçüm yok, nötr bir başlangıç gerekli.
- **Ölçüm kuralları:** rakip başına 60 bölüm, eğitim kuralları (area, 180 sn, mixed başlangıç dağılımı), tüm rakiplere **aynı eşli
  başlangıç seti**, öğrenci deterministik, gürültü kapalı. Sebep: rakipler arası p farkı başlangıç şansından değil rakipten gelsin.
- **İlk tur** eğitim başlamadan, bloke edici olarak yapılır (havuzun tek üyesi olan başlangıç politikası botlara karşı ve kendisine karşı
  oynar): ilk ağırlıklar hazır olsun.
- Ağırlıklar bir tur gecikmeli uygulanır (değerlendirme bitene kadar eskiler geçerli). 5M'lik turda sorun değil.

## 5. Havuz bileşimi

Kullanıcı kararı: **anchor yok, havuz yalnızca öğrencinin kendisiyle başlar.** Bu ilk self-play koşusu; başka deneylerden rakip getirmiyoruz,
böylece A, B ve C Stage 1.4'ten yalnızca kendi blokları kadar ayrılır (A'nın tek farkı havuz örneklemesi). Havuzda şunlar bulunur:

- **Başlangıç:** yalnızca Stage 1.2 finali (başlangıç politikası, `snap_000000000000`); `league_extra_seeds` yok.
- **Her 5M'de bir snapshot, hiçbiri silinmez** (budama yok, 100M'de 20 snapshot + başlangıç politikası = 21 üye; "hepsini alalım" kararı).
  Böylece eski snapshot'lar da kalır: sebep, öğrencinin "eskiden yenip unuttuğu" rakipleri yakalamak ancak eski cp'ler havuzda kalırsa
  mümkün. "Geometrik aralıklı" ayıklama gerekmedi.
- E22@100 ve E24.2 finali havuzda **değil**: eğitimde hiç görülmeyen değerlendirme rakipleri olarak kalırlar (bölüm 6). İleride anchor
  istenirse `league_extra_seeds` ile eklenir, gate'te değişiklik gerekmez.

Maliyet: PFSP turu = üye sayısı × 60 bölüm × 180 sn, havuz büyüdükçe artar. Üye sayısına sert tavan koymuyoruz (kullanıcı kararı),
ama tur süresini ilk 2-3 turda izleyip gerekirse yeniden konuşacağız.

## 6. Değerlendirme ve test bütünlüğü

- Han yalnızca **final raporunda** kullanılır. **Checkpoint seçimi Han'la yapılmaz** (yoksa test seti eğitime sızar).
- Seçim/doğrulama seti: E24.2, E22@100 ve pursuit botlara eşli maçlar (Eval X3 protokolü). E24.2 ve E22@100 havuzda olmadığı için
  eğitimde hiç görülmemiş rakiplerdir (temiz bir ölçü).
- Botlar hem eğitimde hem güç ağırlığında kullanıldığı için bu setin dağılım içi olduğu bilinmeli, seçimi bot skoruna dayandırmayız.
- Eğitim sırasında loglanacak: ağırlıklar, `effective pool size`, başlangıç tipi başına (özellikle defansif) kazanma/zaman aşımı oranları.

## 7. Koşu planı

Karar (kullanıcı):

1. **Koşu A: PFSP** (bu dosya). Stage 1.4 ile kıyas. `pfsp` bayrağı açık.
2. **Koşu B: sadece switching** (Stage 1.4'ün düz havuz örneklemesi + episode içi rakip değiştirme, tasarımı bölüm 10).
   B'yi Stage 1.4 ile kıyaslayarak switching'in tek başına katkısı ölçülür.
3. **Koşu C: PFSP + switching** (ikisi birden) B ve A'nın sonucuna göre karar verilecek.
4. Her parça config bayrağıyla kapatılabilir olacak, böylece koşular arasında yalnızca bir bayrak değişir.

## 8. AlphaStar PFSP'si ile karşılaştırma (Vinyals ve ark., Nature 2019)

| AlphaStar | Bizim plan |
|---|---|
| `f_hard(x) = (1-x)^p`, x = ajanın rakibi yenme olasılığı | `max((1-p)^2, 0.02)` |
| Ödeme matrisi evaluator'larla sürekli yeniden tahmin | Her 5M'de arka planda taze değerlendirme |
| 17 eğitimde olmayan doğrulama stratejisi | Han eğitim dışı, yalnızca test |
| Exploiter havuza ancak ligi >%70 yenerse giriyor | Güç bileşeninde 0.7 tabanı (yumuşak ağırlık) |
| Ana ajan: %35 self-play, %50 PFSP, %15 unutulan oyunculara PFSP | Ayrı self-play payı yok (kullanıcı kararı, havuz 0.5 `P_bot` / 0.5 PFSP), unutulanlar `(1-p)^2` ile kapsanıyor |
| Exploiter ajanlar | Yok. Sabit bot katmanı ucuz karşılığı |
| Beraberlik ödülü 0 | Bizde zaman aşımı cezalı (-100), p'de zafer sayılmıyor |

Önemli bulgu (Fig. 3): PFSP tek başına Elo 1273, PFSP + self-play 1540. Saf PFSP, self-play ile karıştırılan kadar iyi değil;
geçmişe karşı minimum kazanma oranı da PFSP+SP'de %71, saf SP'de %46.

## 9. Açık kararlar

1. ~~`scripted_prob`~~ **Karar verildi:** 0.15 (5/5/5), Stage 1.4 ile aynı.
2. ~~Self-play payı~~ **Karar verildi:** yok. Havuz içi dağılım 0.5 `P_bot` / 0.5 PFSP. (Not: AlphaStar'da PFSP+SP, saf PFSP'den güçlü çıktı:
   Elo 1540 vs 1273. A'da unutma ya da yavaş öğrenme görülürse ilk aday bu pay.)
3. ~~Koşu sırası~~ **Karar verildi:** A (PFSP) → B (sadece switching, tasarımı ayrı) → C (ikisi birden, sonuçlara göre).
4. ~~Bot skoru~~ **Karar verildi:** üç grubun ortalaması, scripted grubu dahil. 0.7 tabanını gerçek pure/lead cp skorlarıyla
   doğrulamak hâlâ isteğe bağlı bir ölçüm (kodlamadan önce).
5. ~~`eval_matchups` kontrolü~~ **Yapıldı ve uygulandı:** `eval_matchups.play_cell` öğrenci-vs-cp maçını, v2 kurallarını, pursuit botları ve
   eşli başlangıcı zaten destekliyordu; yeni maç motoru yazılmadı. Eklenen: `pfsp_eval.py` (spec → `play_cell` hücreleri → sonuç dosyası),
   `pfsp_gate.py` (kuyruk, ağırlıklar), rakip başına 60 bölümü eğitim başlangıç karışımına (random .55 / offensive .10 / neutral .15 /
   defensive .20 → 33/6/9/12) bölen `split_episodes`. Farklı gözlem boyutlu cp'ler bu üç koşuda yok (havuzda yalnızca öğrencinin kendi
   snapshot'ları var, hepsi v3 / 308 girdi).
6. **Bot skoru tabanı (0.7):** gerçek pure/lead cp skorlarıyla doğrulanmadı; ilk kayıtlar `pfsp_gate.jsonl`'da (`bot_rates`) görülecek.
7. ~~Anchor'lar~~ **Karar verildi:** yok. Bu ilk self-play, havuz yalnızca öğrencinin kendi başlangıç politikasıyla başlar. E22@100 ve E24.2
   eğitimde görülmez, değerlendirme rakibi olarak kalır.

## 10. Switching (episode içi rakip değiştirme, B koşusu)

Durum: uygulandı (`dogfight.py`: `switch_prob`, `switch_bot_s`, `switch_other_s`; config bloğu `switching`; bölüm 11). Değerlendirme/ölçüm
tek rakipli kalır.

**Amaç:** rakibi tekdüzelikten çıkarmak. Öğrenci rakibin tarzına bölüm boyunca uyum sağlamasın, rakip değiştiğinde yeniden okuyabilsin.

**Hipotez:** Bölüm içinde rakip değişirse öğrenci rakibe özgü alışkanlık geliştirmez, yol vermeyen rakibe ve defansif başlangıçlara karşı
dayanıklılığı artar. Çürütme ölçütü: Stage 1.4'e göre zaman aşımı oranı artıyorsa veya pursuit botlara karşı çarpışma/yenilgi artıyorsa.

**Kararlar (kullanıcı):**

1. **`switch_prob: 0.5`:** bölümlerin yarısı tek rakipli, yarısı switching'li. Sebep: ölçümlerimizin hepsi tek rakipli (Eval X3, PFSP ölçümü,
   Han testi), eğitimin yarısı da böyle kalırsa eğitim ve ölçüm dağılımı ayrışmaz. Tek rakipli bölüm, 180 sn'lik süregelen düelloyu da öğretir.
2. **Segment süresi rakip türüne göre:**
   - altı eski script'li bot: **U(5, 20) sn** (basit ve durumsuz, çeşitlilik hızlı gelsin),
   - pure pursuit, lead pursuit ve cp modelleri: **U(30, 80) sn** (öğrencinin ~6-7 sn'lik zaman yığınının rakibi okuyabilmesi için uzun).
   Önce rakip çekilir, süresi türüne göre çekilir. Bölüm bitince son segment kesilir.
3. **Adaylar:** normal rakip dağılımının tamamı (havuzdaki cp'ler + 8 bot). Her segmentte bağımsız çekilir. Aynı rakip arka arkaya
   gelirse yeniden çekilir. Bot geçişinde bot durumu (`_scripted_state` / `_aml_bot`) geçiş anında kurulur; politika geçişinde
   `_opp_policy` değişir, `_obs_builders["agent_2"]` geçmişi korunur. Yalnızca env'in gözlem boyutuyla uyumlu cp'ler arasında geçiş olur.
4. **Seçim yöntemi:** B'de (sadece switching) Stage 1.4'ün düz havuz örneklemesi (havuz eşit olasılıklı). PFSP/`P_bot` karışımı yalnızca
   C'de (PFSP + switching) devreye girer. Sebep: B'nin A'dan ayrışması, switching'in tek başına etkisinin ölçülebilmesi.
5. **Bot oranı Stage 1.4'teki gibi (`scripted_prob 0.15`, 5/5/5), segment çekim olasılığı olarak:** her segmentte altı eski bot %5,
   pure %5, lead %5, kalanı cp. Segment süresi için telafi YOK (kullanıcı kararı): altı bot kasıtlı kısa tutuldu ki düz bot gibi
   basit rakipler uzun kalmasın. Sonuç: switching'li bölümlerde zaman payı altı bot ≈%1.2, pure ≈%5.2, lead ≈%5.2, cp ≈%88
   (tek rakipli bölümlerde altı bot %5; genel toplamda altı bot ≈%3).
6. **Test (kod yazılınca):** switching kapalıyken eski env ile adım adım birebir; geçiş anında rakip gerçekten değişiyor ve geçmiş
   korunuyor; zaman payı beklenen oranda; aynı rakip arka arkaya gelmiyor.

## 11. Üç koşu: A, B, C (config'ler ve uygulama)

Üç config de `exp24_3_stage1_4_stage4.yaml`'ın kopyası: Stage 1.2 finalinden (`exp24_3_stage1_2_mixed/final_policy.pt`) başlar, 100M adım,
5M'de bir snapshot, gürültü yok, bot katmanı Stage 1.4'ün aynısı (`scripted_prob 0.15`: altı eski bot %5, pure %5, lead %5). Aralarındaki
tek fark aşağıdaki bloklardır (`test_pfsp_gate.py::test_the_three_runs_differ...` anahtar anahtar doğrular).

| Koşu | Config | Havuzdan rakip nasıl seçilir | Switching |
|---|---|---|---|
| **A** | `exp24_4a_stage1_4_pfsp` | **PFSP ile**: `0.5·P_bot + 0.5·P_PFSP` (ağırlıklı) | yok |
| **B** | `exp24_4b_stage1_4_switch` | **Rastgele**: Stage 1.4'ün düz havuzu (hepsi eşit olasılık) | var (`prob 0.5`) |
| **C** | `exp24_4c_stage1_4_pfsp_switch` | **PFSP ile**: her segmentte A'nın olasılıkları | var (`prob 0.5`) |

Üçünde de havuz aynı şekilde başlar: yalnızca öğrencinin kendi başlangıç politikası (Stage 1.2 finali), sonra her 5M'de bir snapshot. Anchor yok.

- **A = PFSP.** Rakip bölüm başına bir kez seçilir; havuz `0.5·P_bot + 0.5·P_PFSP` ile ağırlıklandırılır (bölüm 2-5), %15'i bot.
  Hipotez: pasifliğe kayma durur, yenilemeyen rakipler görülmeye devam eder. Stage 1.4 ile karşılaştırılır.
- **B = sadece switching, rakipler rastgele seçilir.** Havuz Stage 1.4'tekiyle aynı ve düz örneklenir (PFSP ağırlığı yok).
  Bölümlerin yarısında rakip bölüm içinde değişir; her yeni segmentte rakip yine rastgele çekilir (havuz eşit olasılıkla, %15 bot).
  Hipotez: rakibe özgü alışkanlık gelişmez (bölüm 10). Stage 1.4 ile karşılaştırılır, yani B'nin farkı yalnızca switching'dir.
- **C = PFSP + switching, rakipler PFSP ile seçilir.** A'nın havuzu ve ağırlıkları, B'nin switching'i. Switching'li bölümde her segmentin
  rakibi PFSP olasılıklarıyla çekilir. A ve B ile karşılaştırılır: C'nin A'dan farkı switching, B'den farkı PFSP.

### Uygulama (hangi dosya ne yapar)

| Dosya | Değişiklik |
|---|---|
| `pool_weights.py` | `pfsp_weight`, `normalised`, `mixture`, `cap_shares`, `share_cap` (ağırlık aritmetiği; dosya biçimi aynı) |
| `pfsp_gate.py` (yeni) | `PfspGate`: ilk tur (`check`), her snapshot için arka plan değerlendirme, p yumuşatma, `P_bot`, ağırlık dosyası, kayıtlar |
| `pfsp_eval.py` (yeni) | spec → `eval_matchups.play_cell` hücreleri (eşli başlangıç, eğitim karışımı) → sonuç dosyası |
| `dogfight.py` | `switch_prob`, `switch_bot_s`, `switch_other_s`; segment zamanlayıcı, `_switch_opponent`, bot durumunun anında kurulması, gözlem geçmişinin korunması / bot segmentinde sürdürülmesi; `_sample_opponent_path` (davranış aynı) |
| `episode_metrics.py` | `winrate/start_bot\|pool`, `winrate/switch_on\|off`, `metrics/opp_switches` (+ ilgili `outcome/...`) |
| `experiment_config.py`, `train.py` | `pfsp` ve `switching` blokları, doğrulama, env'e aktarım, `PfspGate` bağlantısı; `eval_only` yüklemede iki blok atılır |
| `configs/exp24_4{a,b,c}_*.yaml` (yeni) | A, B, C |
| `test_pfsp_gate.py`, `test_switching.py` (yeni) | testler |

### Çalışma şekli ve dikkat edilecekler

1. **Ağırlık dosyası:** gate `<run_dir>/pool_weights.json`'a son olasılıkları yazar; env işçileri her reset'te okur (23.2'deki mekanizma),
   yani env tarafında PFSP'ye özel kod yok. Ayrıntı: `pfsp_state.json` (üye başına bot skoru, p, `w_bot`, `w_pfsp`, pay), her tur
   `pfsp_gate.jsonl`'a eklenir (süre dahil).
2. **İlk tur eğitimden önce, bloke edici:** havuzun tek üyesi olan başlangıç politikası botlara karşı (3 grup, 302 bölüm) ve kendisine karşı
   (60 bölüm) oynar: yaklaşık 360 bölüm, tüm çekirdekler boşken.
3. **Eğitimde her 5M'de:** yeni snapshot botlara karşı bir kez (`P_bot`) ve havuzdaki her üyeye karşı (60 bölüm, `p` güncellenir) oynar,
   sonra havuza girer (kimse reddedilmez). Değerlendirme bozulursa snapshot yine girer (skorsuz), uyarı logda.
4. **Değerlendirme kuralları:** config'in değerlendirme kuralları (50 ft çarpışma, area kill, kilit yok, 180 sn), deterministik politikalar
   (rakip de), tüm rakiplere aynı eşli başlangıçlar. Eğitimde rakip stokastik oynar, ölçümde deterministik.
5. **Üç koşuda da anchor yok** (kullanıcı kararı, bölüm 5). A, B ve C'yi Stage 1.4'ten yalnızca kendi blokları ayırır. Havuz tek üyeyle
   başladığı için ilk ≈15M adımda PFSP düz örnekleme gibi davranır (sınır `max(%25, 1/n)`, bölüm 4); etkisi havuz büyüdükçe artar.
6. **Resume yok:** eğitim yarıda kesilirse PFSP durumu geri yüklenmez (PoolGate de yüklemiyordu).
7. **Gecikme:** değerlendirme tek seferde bir tane çalışır. Havuz büyüdükçe tur uzar (~21 üye × 60 bölüm + botlar); log satırı
   `[pfsp_gate] <snapshot>: ... joined the pool in N s` süreyi gösterir. Süre 5M adımlık eğitim turundan uzun olursa ağırlıklar geriden
   gelir; çözüm `pfsp.workers` artırmak.
8. **Switching'de bot segmenti:** bot, rakibin o anki durumundan (irtifa tutma hedefi dahil) başlar; politikanın bıraktığı agresif bir
   durumdan düzelirken düşme (`opponent_crash`) bu bölümlerde biraz artabilir. `outcome/switch_on_opponent_crash`'e bakılmalı.
9. **Test durumu:** `test_pfsp_gate.py` 16/16, `test_switching.py` 7/7; mevcut `test_pool_gate`, `test_noise_wiring`, `test_area_kill`,
   `test_pursuit`, `test_observation`, `test_eval_protocol`, `test_team_dogfight` geçti. Switching kapalıyken yeni env, git HEAD'deki
   env ile 6 bölümde (3'ü botlu) adım adım birebir aynı (gözlem, ödül, bitiş, özet). Yerelde çalışmayanlar: Sample Factory eğitiminin
   kendisi (yerel venv'de yok; ilk gerçek deneme kümede), kümede olan dosyalara bağlı `test_exp25_team` ve `test_exp24_1`'in SF import eden testi.

### Kümede başlatmadan önce

- `train_dir/exp24_3_stage1_2_mixed/final_policy.pt` olmalı (üçü için; tek gereken dosya, anchor yok). `.pt` git'te yok, scp ile gider.
- Komutlar (süreler öneri; PFSP turları ekstra zaman alır):

```bash
export REPO=$HOME/fighter-rl CONDA_ROOT=$HOME/miniconda3 && mkdir -p ~/logs && cd ~/logs
sbatch -J exp24_4a -t 10:00:00 --export=ALL,STAGE=exp24_4a_stage1_4_pfsp $REPO/tasks/dogfight_sf_scratch/slurm_stage.sh
sbatch -J exp24_4b -t 07:00:00 --export=ALL,STAGE=exp24_4b_stage1_4_switch $REPO/tasks/dogfight_sf_scratch/slurm_stage.sh
sbatch -J exp24_4c -t 10:00:00 --export=ALL,STAGE=exp24_4c_stage1_4_pfsp_switch $REPO/tasks/dogfight_sf_scratch/slurm_stage.sh
```

## 12. Çapalı lig (Exp 24.7)

Kayma (Exp 24.4-24.6) havuzun öğrencinin kendi snapshot'larından oluşmasından besleniyor olabilir: öğrenci pasifleşince yeni snapshot'lar da pasif. Çözüm: başlangıç politikası (Stage 1.2 final, `snap_000000000000.pt`) havuzda **çapa** olarak sabit pay alır.

- **Pay:** çapanın havuz çekilişlerindeki payı `max(anchor_min_share, 1/n)` (n = çapa dahil üye sayısı). `anchor_min_share: 0.20` ile n >= 5'ten sonra havuzun %20'si; bot katmanı %25 olduğu için bütün bölümlerin %15'i. İlk 5M adımda çapa tek üyedir (havuzun %100'ü, bölümlerin %75'i).
- **Dağılım (n >= 5):** bot %25 (pure %10, lead %10, altı eski bot %5), çapa %15, kendi snapshot'ları %60 (PFSP ağırlıkları, üye başına tavan `max(%25, 1/m)` snapshot diliminin içinde).
- **Uygulama:** sadece `PfspGate.weights()` ve `pool_weights.anchor_share`; çapa P_bot, P_PFSP ve tavandan bağımsız sabit payla `pool_weights.json`'a yazılır. Env, switching ve `train.py` değişmez: seçim zaten bu dosyadaki ağırlıklarla yapılıyor, switching'de her segment sonu aynı çekilişi kullandığı için çapa orada da aynı payla gelir (aynı rakip art arda gelmez: çapa payı switching'li bölümlerde ~%13-14).
- **İzleme:** çapa her turda ölçülmeye devam eder (`pfsp_gate.jsonl`'da öğrencinin çapaya karşı kazanma oranı), ağırlığı etkilemez.
- **Eval notu:** X3'teki `S1.2-start` hücreleri artık eğitimde görülen rakip; karar E22@100 ve pursuit botlara göre verilir.
- **Anahtar yoksa** (`anchor_min_share` verilmezse) davranış Exp 24.4-24.6'daki gibi.

## 13. Rastgele başlangıç geometrisi ve beş kol (Exp 24.9)

- `ic_geometry` (env + config): savunma / hücum mesafesi U(7000, 20000) ft, nötr U(10000, 20000) ft, burun sapması +-20°, konum açısı +-30° (rakip altı / on iki hizasından en fazla 30° kayık; temel yönler paralel, nötrde karşılıklı). Anahtar yoksa eski sabit geometri birebir.
- Dağılım: rastgele / hücum / nötr / savunma = 35 / 15 / 25 / 25.
- Kollar: sade, PFSP, switching, PFSP+switching, PFSP+switching+rollback; çapa yok; kol başına tek seed.
- Eval iki kez: eski başlangıçlar (`exp24_3_stage1_4_stage4`) ve yeni (`exp24_9_eval_wide`). Ayrıntı ve hipotez: EXPERIMENTS.md, Exp 24.9.
