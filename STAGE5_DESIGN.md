# Stage 5: Gürültü, Rüzgâr ve Türbülans Altında Eğitim

Bu belge, Stage 5 için anlaştığımız tasarımı tek yerde özetler: seçilen sabitler, yöntemler, tablolar ve eğitim süreci. Henüz kod yazılmadı; uygulamadan önce referans metin olarak kullanılacak.

## 1. Amaç

Proje formu (Form-2) Objective 3 ve Output 3 şunu ister: sensör gürültüsü, kontrol gürültüsü ve rüzgâr benzeri dış bozucular altında öğrenme, ve bozucu olan/olmayan modelin karşılaştırmalı robustluk analizi.
Stage 5 bunu 12.3.4@100M (t-100 + t-50 temporal stack, 168 girdi, "normal model") üzerine kurar. Normal model hiçbir bozucu görmeden eğitildi; Stage 5 modeli aynı görevi bozucu altında öğrenir. İkisi aynı bozucu süpürmeleriyle karşılaştırılır.

## 2. Genel kurallar

- **Dağılımlar:** Büyüklükler Gaussian (sensör bias/gürültü, kontrol bias/gürültü, rüzgâr bileşenleri). Sınırlı ve ayrık seçimler (severity, gecikme) belirli ağırlıklarla örneklenir.
- **Bias** episode başına bir kez, **gürültü** her step'te çekilir.
- **Ramp:** Tüm "katsayılı" faktörler 0'dan başlar, 30M adımda üst sınırına ulaşır, sonra sabit kalır. Her episode'da her faktör için bağımsız bir ölçek `s ~ U(0,1)` çekilir; uygulanan değer `s × o anki üst sınır`'dır. Böylece düşük seviyeler hep görülür.
- **Kapalı hook:** Tüm bozucular kodda varsayılan kapalıdır; hepsi kapalıyken davranış birebir eskisiyle aynı olmalıdır (regresyon testi).
- Karar hızı 15 Hz (1 step = 0.067 s, 60 Hz sim × 4 substep).

## 3. Sensör gürültüsü

24 girdiye uygulanır (28 girdiden 4 iç komut girdisi hariç: elev, ail, rud, thr komutları gürültüsüz kalır).

```
gözlenen_i = clip( x_i + b_i + η_i,t , -1, 1 )
b_i   ~ N(0, (β · std_i)²)    episode başına bir kez
η_i,t ~ N(0, (ε · std_i)²)    her step
```

- ε ve β üst sınırı **0.1**, her episode kendi ölçeğini çeker.
- Gürültü, normalize edilmiş son girdi değerlerine, `_raw_obs_history`'ye frame itilmeden **önce** eklenir (t-50, t-100 kareleri de gürültülü gözlemden gelir).
- **Gecikme:** episode başına tek bir tamsayı `d ∈ {0,1,2}` step (0, 0.067, 0.133 s), tüm sensör kanallarına ortak. Her gürültülü ajan kendi gecikmesini bağımsız çeker.

### Sabit std tablosu (`std_i`)

Ölçüm: 12.3.4@100M (agent_1) vs 55M (agent_2), temiz koşul, savaş modları neutral/offensive/defensive (eğitimdeki ic_mode ağırlıkları 15/10/20 ile birleştirildi), 87k step. Random mod hariç tutuldu (başlangıç mesafesi çok büyük olduğu için `dist` std'sini şişiriyordu).

| Girdi | std_i (kodda) | Max σ (ε=0.1) | Not |
|---|---|---|---|
| alt | 0.0490 | 245 ft | ölçülen 0.1224 × **0.4** |
| vc | 0.0453 | 6.8 kts | |
| mach | 0.0638 | 0.013 | |
| roll | 0.3389 | 6.1° | |
| pitch | 0.1512 | 2.7° | |
| p | 0.2299 | 4.1 °/s | |
| q | 0.0294 | 0.53 °/s | |
| r | 0.0112 | 0.20 °/s | |
| climb | 0.2625 | 26 fps | |
| alpha | 0.0297 | 0.53° | |
| beta | 0.0134 | 0.24° | |
| Nz | 0.1586 | 0.19 g | |
| qbar | 0.0540 | 13.5 psf | |
| thrust | 0.3662 | 1.1k lbf | |
| dist | 0.0237 | 237 ft | |
| d_alt | 0.0582 | 174 ft | |
| ATA | 0.2409 | 4.3° | en etkili girdi, sweep'te yakından izlenecek |
| AA | 0.2500 | 4.5° | |
| opp_vc | 0.0822 | 8.2 kts | |
| opp_roll | 0.3523 | 6.3° | |
| opp_pitch | 0.1530 | 2.8° | |
| my_E | 0.0298 | 358 ft | ölçülen 0.0596 × **0.5** |
| opp_E | 0.0319 | 383 ft | ölçülen 0.0638 × **0.5** |
| dE | 0.0703 | 351 ft | |

**Neden alt/my_E/opp_E düşürüldü:** Ajan trendi t, t-50 ve t-100 karelerinin farkından okur. Bias farklarda sönüp gürültü sönmediği için her kanalda `std(x_t − x_{t-100}) / (√2·σ_gürültü)` oranına (SNR100) baktık. Tüm kanallar ≥ 4.2 çıktı, tek istisna alt (1.97), my_E (2.16), opp_E (2.11). Bu kanallar enerji trendini taşıyor ve alt'ın mutlak bias'ı zemin tahminini bozuyor (çarpma eşiği 1.000 ft). Düşürülmüş std'lerle SNR100 yaklaşık 4.9 / 4.3 / 4.2 olur.

**Yan etki:** Kısa gecikmeli farklar (t − t-3) çoğu yavaş kanalda gürültüyle ezilir (SNR3 0.06–0.5); p, q, r, Nz, roll, beta gibi doğrudan hız/ivme kanalları sağlam kalır. Ajan 4 kareyi ortalayarak gürültüyü azaltabilir. Beklenen bir sonuç, engel değil.

## 4. Kontrol gürültüsü

Kanallar: **aileron, elevator, throttle** (action 3 boyutlu, hepsi [-1,1]; rudder action'da yok).

```
a_uygulanan = clip( a + b + η_t , -1, 1 )
b   ~ N(0, 0.05²)   episode başına bir kez, her kanal için ayrı
η_t ~ N(0, 0.05²)   her step
```

- Üst sınır 0.05, ramp 0 → 0.05, her episode ölçek çeker.
- Gürültü, `lib/base_env.py` içindeki aktüatör gecikme filtresinin (`_actual_actions`) **önüne** konur.
- Etkinlik çarpanı `g` eğitimde yok. Sadece değerlendirmede opsiyonel stres testi (`g = 0.8`).
- Referans noktası: Isaac Lab örnek konfigürasyonundaki bias 0.015 / gürültü 0.05. Bu bir örnek config, kanıtlanmış bir optimum değil; sweep'te karşılaştırma işareti olarak kullanılır.

## 5. Rüzgâr

```
w_kuzey, w_doğu ~ N(0, σ_w²),  σ_w = 10 kts (Exp 14: 8) ;  w_dikey = 0
```

- Hız Rayleigh dağılır: σ_w=10 kts için ortalama ~12.5 kts, %95 ~24.5 kts, %99 ~30.3 kts (Exp 14'te σ_w=8: 10 / 19.6 / 24.3). Yön kendiliğinden eşit dağılır.
- **İki uçağa aynı vektör**, `run_ic()`'ten önce IC property'leriyle (`ic/vw-mag-fps`, `ic/vw-dir-deg`) verilir. Ölçüm: `atmosphere/wind-*` `run_ic()`'ten önce set edilirse JSBSim sessizce yok sayar, sonra set edilirse ilk saniyede hava hızı sıçrar. IC hızı yer hızı olarak yorumlanır; bu yüzden başlangıç hava hızı rüzgârın burun doğrultusundaki bileşeni kadar kayar (%95 rüzgârda ≤ ~25 kts, IC'nin zaten geniş olan hız aralığının içinde).
- Ramp: σ_w 0 → 10 kts (Exp 14: 8). Rüzgâr hiçbir modeli etkilemediği için (σ 16–48 kts süpürmesi: kazanma oranı değişmedi) bu değişiklik kıyası bozmaz.
- Sabit rüzgâr göreli konumu etkilemez ama ATA/AA yere göre hız vektöründen hesaplandığı için yengeç açısı kadar kayar (~2.8° @500 kts, ~9.4° @150 kts, σ_w=10'da %95 rüzgârda).
- Sinüs/darbeli rüzgâr eğitime eklenmedi; darbeli bileşen türbülans.

## 6. Türbülans

- JSBSim MIL-spec (`atmosphere/turb-type = 3`), severity `atmosphere/turbulence/milspec/severity`. Kurulu sürümde ölçüldü: severity 1–6 tablo σ_w'sinin sabit bir oranını (~0.83) verir, 2.000 ft altında `windspeed_at_20ft_AGL-fps` ile ölçeklenir; tip 3 ve 4 aynı σ'yı üretir.
- İki uçak aynı severity'de uçar. **Tohum (seed):** JSBSim her FDM'i aynı varsayılan tohumla başlatır; ölçüm: iki FDM'in türbülansı birebir aynı (korelasyon 1.0), yani iki uçak ve her yeni episode aynı realizasyonu alırdı. Bu yüzden her FDM için her reset'te `atmosphere/randomseed` ayrı rastgele çekilir (ölçüm: farklı tohumlarda korelasyon 0.07, aynı tohumda birebir aynı).
- **Alçak irtifa:** `windspeed_at_20ft_AGL-fps` (W20) alçak irtifa modelinin σ'sını belirler: 1.000 ft altında σ ≈ 0.078·W20, 1.000–2.000 ft arası iki model harmanlanır, 2.000 ft üstünde W20 etkisizdir. W20 = 0 bırakılırsa 1.000 ft altında türbülans 0, 1.500 ft'te yüksek irtifadakinin yaklaşık yarısıdır (sev 4: 3.4 vs 6.8 ft/s). Süreklilik için W20 severity'ye göre yaklaşık σ(2.000 ft)/0.078 olarak ayarlanır: {0: 0, 1: 18, 2: 36, 3: 63, 4: 88} fps. Kodlarken 1.500 ft'te σ'yı yeniden ölçen test eklenecek.
- Aşağıdaki σ değerleri 15–25 s'lik pencerelerden ölçüldü, yaklaşık ±%15 belirsizlik taşır.
- Severity ve gecikme **kademeli** artar: izin verilen küme genişler, küme içinden son ağırlıkların oranıyla seçilir.

| Adım aralığı | İzin verilen severity | Sev 0 | Sev 1 | Sev 2 | Sev 3 | Sev 4 |
|---|---|---|---|---|---|---|
| 0 – 7.5M | {0} | %100 | – | – | – | – |
| 7.5M – 15M | {0,1} | %60 | %40 | – | – | – |
| 15M – 22.5M | {0..2} | %42.9 | %28.6 | %28.6 | – | – |
| 22.5M – 30M | {0..3} | %33.3 | %22.2 | %22.2 | %22.2 | – |
| **30M sonrası** | {0..4} | **%30** | **%20** | **%20** | **%20** | **%10** |

| Adım aralığı | İzin verilen gecikme | d=0 | d=1 | d=2 |
|---|---|---|---|---|
| 0 – 10M | {0} | %100 | – | – |
| 10M – 20M | {0,1} | %53.3 | %46.7 | – |
| **20M sonrası** | {0,1,2} | **%40** | **%35** | **%25** |

Ölçülen türbülans std'si (ft/s, MIL-spec, 400 kts):

| İrtifa | Sev 1 | Sev 2 | Sev 3 | Sev 4 | Sev 6 |
|---|---|---|---|---|---|
| 3.000 ft | 1.4 | 2.8 | 5.9 | 8.3 | 17.1 |
| 7.000 ft | 0.2 | 1.5 | 5.6 | 8.4 | 19.4 |
| 15.000 ft | 0 | 0 | 3.8 | 6.7 | 18.5 |
| 25.000 ft | 0 | 0 | 2.3 | 5.6 | 17.1 |

Sev 1/2 yüksek irtifada sıfırlanır (sev 1 ~10k ft, sev 2 ~15k ft üstü). Ajan zamanının ~%55'ini 10.000 ft altında geçirdiği için pratikte etkililer. Sev 4 gürültülü episode'ların yalnızca %10'unda çıkar. Sev 6 ve gecikme 3 yalnızca değerlendirmede stres testi.

## 7. Eğitim süreci

**Başlangıç:** 12.3.4@100M ağırlıklarından devam (168 girdi, t-100 + t-50). Toplam rampın süresi 30M adım, sonra tavan sabit.

**Rakip dağılımı:** %92 league, %8 dummy (scripted).
- Dummy: %5 ajan gürültülü, %3 gürültüsüz (dummy'nin kendi sensörü ve kontrol gürültüsü yok, otopilot gerçek durumu okur; rüzgâr/türbülans yine ortak). Rollout başına yaklaşık 22 dummy episode (14 gürültülü, 8 temiz). Dummy scripted olduğu için ölçüm: türbülans + rüzgâr altında 180 episode'da hiç düşmedi.
- League havuzu başlangıçta 4–5 iyi eğitilmiş t-100/t-50 checkpoint ("eski", gürültüsüz eğitilmiş) ile doldurulur. Her 5M adımda yeni snapshot eklenir, eski üye silinmez.
- Rakip havuzdan **eşit olasılıkla** seçilir (yeniler ağırlıklandırılmaz; havuz büyüdükçe payları zaten artar: 100M'de eski %20, 0–30M snapshot'lar %24, 30M+ snapshot'lar %56).

Rakibin grubuna göre koşul dağılımı:

| Rakip grubu | Hepsi temiz | Ben gürültülü, rakip temiz | İkimiz de gürültülü |
|---|---|---|---|
| Eski (gürültüsüz eğitilmiş) | %20 | %50 | %30 |
| 0–30M snapshot'lar | %20 | %30 | %50 |
| 30M+ snapshot'lar | %20 | %10 | %70 |

- "Hepsi temiz": sensör, kontrol, rüzgâr, türbülans, gecikme kapalı.
- "Ben gürültülü, rakip temiz": rakibin sensör ve kontrol gürültüsü yok; rüzgâr ve türbülans iki uçak için ortak olduğundan açık.
- Eski modelleri gürültülü çalıştırmanın sebebi: rakip saçmalasa da ajan saçmalamayı değil, saçmalamamayı öğrensin. Risk: ajan beceriksiz rakibi sömürüp sahte winrate kazanabilir; bunu loglarla izleriz (aşağıda).
- 100M civarında beklenen toplam dağılım (dummy dahil): temiz ~%21, ben gürültülü/rakip temiz ~%21, ikimiz de gürültülü ~%53, ben gürültülü/rakip dummy ~%5.

**Loglama (tensorboard):** winrate'i koşula (hepsi temiz / B / C), rakip grubuna ve dummy temiz/gürültülü olarak ayrı yaz; çarpma oranını ve ramp seviyesini yaz. Eski modellerde B ile C winrate'i belirgin ayrışıyorsa sömürü işaretidir.

## 8. Değerlendirme (normal model ile karşılaştırma)

Her bozucu tek başına ve hepsi birden, aynı 200 senaryo (4 ic_mode × 50) üzerinde, normal model (12.3.4@100M) ve Stage 5 modeli için:

| Eksen | Seviyeler |
|---|---|
| Sensör ε = β | 0, 0.05, 0.1, **0.2, 0.4** (son ikisi eğitimde görülmemiş stres) |
| Gecikme | 0, 1, 2, **3** (stres) |
| Kontrol (bias=gürültü σ) | 0, 0.015/0.05 (Isaac Lab), 0.05 (eğitim tavanı), 0.1 (stres); `g = 0.8` stres testi henüz yok |
| Rüzgâr σ_w | 0, 4, 8, 10 (Exp 14.1 tavanı), 16 (stres) kts |
| Türbülans severity | 0, 1, 2, 3, 4, **6** (stres) |

Raporlanacaklar: pool-bağımsız mutlak ölçümler (dummy winrate, sabit eski havuza winrate, head-to-head), çarpma ve stall oranı, bozulma eğrisi.

## 9. Kod organizasyonu (uygulandı)

Ayrı bir `ppo_noisy` kopyası **yazılmadı** (SB3 ve Sample Factory trainer'ları zaten var, üçüncü kopya drift riski). Her şey env + config + küçük bir callback olarak eklendi, varsayılan kapalı:

| Dosya | İçerik |
|---|---|
| `tasks/dogfight/noise_config.py` | `NoiseConfig` (tüm sabitler), kademe/ramp fonksiyonları, `sample_episode_plan` (episode planı: mod, ajan gürültüleri, rüzgâr, severity), havuz grubu sınıflandırması, eval preset'leri (`noise_presets`) |
| `tasks/dogfight/sensors.py` | `SENSOR_STD` tablosu (bölüm 3), `SensorModel` (bias/gürültü/gecikme), `ControlNoiseModel` |
| `tasks/dogfight/disturbances.py` | rüzgâr (IC property'leri), türbülans (MIL-spec, W20 tablosu, FDM başına tohum) |
| `lib/base_env.py` | 3 boş hook: `_pre_reset` (FDM'ler yaratılmadan önce), `_configure_fdm` (`run_ic()` öncesi), `_perturb_action` (filtre öncesi) |
| `tasks/dogfight/dogfight.py` | hook'lerin uygulaması: rakip + gürültü planı FDM'lerden önce seçilir, sensör modeli `_get_obs`'ta frame history'ye girmeden önce, kontrol gürültüsü filtre öncesi (lig rakibi için doğrudan komut yazılmadan önce); yeni kurucu argümanları `scripted_prob`, `noise_cfg`, `noise_override`, `noise_progress_path` |
| `tasks/callbacks.py` | `NoiseProgressCallback`: global adım sayısını bir dosyaya yazar, env worker'ları her reset'te okur (SuperSuit process'leri ve işletim sistemi fark etmez) |
| `tasks/dogfight/experiment_config.py` | yeni YAML alanları `noise` (NoiseConfig alanları, `{}` = tasarım varsayılanları) ve `league_extra_seeds` |
| `tasks/dogfight/ppo_training.py`, `cont_train.py` | config'ten noise'u bağlar; `cont_train` rampı kaldığı adımdan sürdürür |
| `tasks/dogfight/episode_metrics.py` | yeni tensorboard anahtarları (aşağıda) |
| `tasks/dogfight/eval_matchups.py` | `--noise` ekseni (preset'ler veya `sweep`), `--opp-noisy` |
| `tasks/dogfight/configs/exp14_stage5_noise.yaml` | Stage 5 koşusu |
| `tasks/dogfight/test_noise.py` | 21 test (`python -m tasks.dogfight.test_noise`) |

**Reset sırası:** `BaseEnv.reset` artık önce `_pre_reset`'i çağırır. Gürültü açıkken rakip (dummy mi, hangi havuz üyesi) ve koşul planı burada seçilir; `_task_reset` aynı kararı kullanır, ikinci kez çekmez. Gürültü kapalıyken eski çekiliş sırası aynen korunur.

**Çalıştırma:**

```bash
python -m tasks.dogfight.ppo_training exp14_stage5_noise --num-cpus N
python -m tasks.dogfight.eval_matchups --config exp12.3.5_stage4_ent_coef --targets N100=... S5=... --bots --noise sweep --episodes 50 --out sweep.json
```

**Yeni tensorboard anahtarları:** `winrate/noise_{clean,learner_noisy,both_noisy,scripted_noisy,scripted_clean}`, `outcome/noise_<mod>_{crash,truncation,opponent_crash,defeated}`, `winrate/opp_{legacy,ramp,mature}_<mod>`, `noise/{progress,eps,beta,delay,ctrl_bias,ctrl_noise,wind_kts,severity}` (episode başına uygulanan seviyeler), `noise/ramp_fraction`.

**Doğrulama (yapıldı):**
- Gürültü kapalıyken eski koddan kaydedilen yörüngelerle **birebir aynı çıktı** (dummy, league, iki-ajan env'leri, sabit tohum; obs ve ödül dizileri bit bit eşit).
- 21 test: kademe tabloları, mod matrisleri, havuz grupları, sensör/kontrol istatistikleri (std'ler ε·std_i'ye eşit, bias episode boyunca sabit, gecikme doğru, komut kanalları temiz), rüzgâr vektörü, türbülans tohumları ve alçak irtifa sürekliliği, env entegrasyonu.
- Uçtan uca küçük eğitim (4 env, 2 worker process, 24k adım, ramp ölçeklenmiş): ramp worker'lara ulaştı, tüm modlar ve havuz grupları loglandı, `snap_legacy_*` havuza girdi. Artıkları silindi.

## 10. Açık ve varsayılan noktalar

- Sinüs/darbeli rüzgâr eklenmedi (istenirse sonra eklenir).
- Kontrol gürültüsü aktüatör filtresinin önünde (uygulandı). Lig rakibinin komutları filtreden geçmeden doğrudan yazıldığı için onun gürültüsü yazımdan hemen önce eklenir.
- `reset_log_std: 0.5`: 12.3.4@100M'in std'si ~0.08–0.19'a çökmüş durumda; tek seferlik keşif itişi 0.5 (12.3.5/12.3.4 hattının kullandığı değer), gürültüye daha kolay uyum için.
- `league_extra_seeds` boş: 4–5 eski checkpoint'i yaml'a siz ekleyeceksiniz (`init_from_checkpoint` zaten step-0 'legacy' üye olarak havuzda).
- Etkinlik çarpanı `g = 0.8` stres testi uygulanmadı (action'ı ölçekleyen ayrı bir hook gerekir); `--noise` preset'lerinde yok.
- Alt/enerji kanalları için çarpma oranı ramp sırasında izlenecek; belirgin yükselirse sınır gözden geçirilir.
- `std_i` değerleri 12.3.4@100M davranışına göre ölçüldü; Stage 5 modeli farklı bir irtifa/hız dağılımına kayarsa tablo yeniden ölçülebilir.
- Tüm sayılar (ε 0.1, kontrol 0.05, σ_w 10 kts, ağırlıklar) literatür kaynağı olmadan seçildi, ramp checkpoint eğrisi ve sweep ile gerekirse ayarlanır. Yapısal referanslar: Dulac-Arnold ve ark. (action gürültüsü/gecikmesi), Isaac Lab gürültü modeli (bias + gürültü), saha İHA çalışması (rüzgâr, gecikme, domain randomization), MIL-F-8785C (türbülans).


## 11. v2 hattı (E21 / E22, 308 girdi) için sensör gürültüsü

Yukarıdaki tasarım 28 kanallı eski gözlem içindi. `tasks/dogfight_sf_scratch` hattının v2/v3 gözlemi (308 girdi) türetilmiş özelliklerden oluşuyor (LOS, ATA, AA, `closure_rate`, `ata_rate`, lag geçmişi), bu yüzden gürültü gözlem vektörüne değil **uçak durumlarına** uygulanıyor (`sensors.StateSensorModel`).

**Yöntem**
- Kendi uçağımız: irtifa, tutum (roll/pitch/yaw), p/q/r, tırmanma hızı, alpha, beta, Nz, qbar, thrust için toplamsal gürültü; vc, vt, mach ve hız vektörü için ortak bir çarpımsal hız hatası. Komut yankıları (elev, ail, rud, thr) gürültüsüz ve güncel.
- Rakip: radar gibi, **kendi gövde eksenimizde** ölçülüyor: LOS yönüne açısal hata, menzile göreli hata, sonra kendi (gürültülü) tutumumuzla yere çevriliyor. ATA bu yüzden sadece LOS hatasından etkilenir; kendi tutum gürültümüz göreli irtifaya ve rakibin burnuna sızar. Ayrıca rakibin roll/pitch/yaw ve hız hatası.
- Gecikme: sensörler `d` adım önceki gerçek durumu raporlar (d, eski tasarımdaki gibi {0,1,2}, ağırlıklar %40/35/25).
- `σ_i = ε · STATE_STD[i]` (adım başına), bias `σ = β · STATE_STD[i]` (episode başına). ε = β = **0.1** (tavan), ramp 0 → tavan, her episode `U(0,1)` ölçek, eskisi gibi.
- Gürültü zamanda **ρ = 0.98** ile ilişkili (AR(1), durağan σ aynı). Beyaz gürültüde ardışık kare farklarından hesaplanan `closure_rate` / `ata_rate` sinyalden küçük kalıyordu (SNR0 0.5–0.7).

**Tablonun belirlenmesi:** 65k adımlık gerçek E22@100 dövüş verisinde (Han botlarına karşı), her gözlem kanalı için `SNR100 = std(x_t - x_{t-100}) / (√2 · σ_gürültü) >= 4` olacak şekilde. Önce otomatik kalibrasyon, sonra her durum tek tek gevşetildi. Sonuç: tüm kanallar **SNR100 ≥ 4.09** (ε=0.1), ATA hatası 0.49° rms.

| Durum | Eski tasarım (kanal σ, ε=0.1) | **Yeni (durum σ, ε=0.1)** | `STATE_STD` (ε=1) |
|---|---|---|---|
| İrtifa | 245 ft | **140 ft** | 1400 |
| Hava hızı | ~%1.7 (6.8 kts) | **%0.50** | 0.05 |
| Kendi roll | 6.1° | **1.47°** | 14.69 |
| Kendi pitch | 2.7° | **0.40°** | 3.974 |
| Kendi yaw | yoktu | **0.40°** | 3.974 |
| p | 4.1 °/s | 4.1 °/s | 41 |
| q | 0.53 °/s | 0.53 °/s | 5.3 |
| r | 0.20 °/s | 0.20 °/s | 2.0 |
| Tırmanma hızı | 26 fps | 26 fps | 260 |
| Alpha | 0.53° | **0.40°** | 4.033 |
| Beta | 0.24° | 0.24° | 2.4 |
| Nz | 0.19 g | 0.19 g | 1.9 |
| qbar | 13.5 psf | 13.5 psf | 135 |
| Thrust | 1.1k lbf | **1.0k lbf** | 10010 |
| Rakibe yön (LOS), eksen başına | ATA 4.3° / AA 4.5° | **0.49°** | 4.9 |
| Menzil | 237 ft | **%1.0** | 0.1015 |
| Rakip roll | 6.3° | **6.3°** | 63 |
| Rakip pitch | 2.8° | **0.56°** | 5.6 |
| Rakip yaw | yoktu | **0.56°** | 5.6 |
| Rakip hızı | 8.2 kts | **%0.50** | 0.05 |
| Korelasyon ρ | beyaz | **0.98** | `SENSOR_RHO` |

Eski tablo 15° konisi için kalibreliydi (ATA gürültüsü konisinin %29'u). Yeni görevde 3° koni var, ε=0.1'de ATA gürültüsü konisinin %16'sı. SNR kuralı bunu zorluyor; daha fazla ATA gürültüsü `closure_rate`, `ata_rate`, `fine_opp_ata` ve enerji kanallarını 4'ün altına çeker.

**Temiz E22@100'ün bu tabloyla davranışı** (Han botları, v2 + 50 ft, 280 bölüm): temiz kazanma %63.6; ε=0.1 %69.6; ε=0.1 + gecikme 2 %64.6; ε=0.1 + gecikme 2 + kontrol 0.05 + rüzgâr 10 kts + türbülans 4 %74.3 (botlar türbülansta daha çok çakılıyor, bizim kill oranımız değişmiyor). Yani bu seviye temiz modeli bozmuyor; eğitimin etkisini ölçmek için değerlendirmeye stres seviyeleri (ε 0.2/0.4, gecikme 3) konmalı.

**Kod:** `sensors.StateSensorModel` (durum seviyesinde, `NotImplementedError` kalktı), testler `test_state_sensors.py` (9 test). Rakibin sensör gürültüsü v2/v3 gözlemli rakiplerde açık; pre-v2 (legacy) gözlemli rakipler gürültüsüz uçar, bu yüzden bu hattın havuzuna yalnızca v2/v3 checkpoint'ler konmalı.

**Eğitim bağlantısı (Exp 23, `exp23_stage5_e22.yaml` ve `exp23_stage5_e21.yaml`):** Sample Factory eğitici bu özellikleri daha önce bağlamıyordu; eklendi: config'teki `noise` env'e iletiliyor, öğrenici ramp ilerlemesini `<run_dir>/noise_progress.txt`'e yazıyor (her env reset'te okunur, SB3'teki callback gibi), `league_extra_seeds` havuza `snap_legacy_<ad>.pt` olarak kopyalanıyor (`noise_wiring.py`, `league.NoiseProgressObserver`, testler `test_noise_wiring.py`). Reçete Exp 14.2'ninki: ramp 50M, aynı aşamalar, rüzgâr 10 kts, `ent_coef` 0.003, 100M adım, `reset_log_std` yok. Havuz iki kolda aynı 4 temiz rakip: `e22_100M`, `e21_s14`, `e22_150M`, `e19_s14` (başlangıç checkpoint'i + 3 ek).
