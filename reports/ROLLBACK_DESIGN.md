# Geri sarmalı eğitim (Exp 24.8 taslağı)

Durum: **tasarım onaylandı, kod yazıldı ve yerelde birim testlendi (kural motoru, depo, kontrolcü döngüsü, yapay eğitim/eval
ile). Sample Factory tarafı (`train.py --sliced / --resume`) henüz hiç çalıştırılmadı: cluster'da küçük bir duman testi şart
(bölüm 9).** Bu belge kuralların tek kaynağıdır; kodla çelişen bir şey çıkarsa önce belge güncellenir.

> **Güncel kurallar bölüm 13'tedir (nihai algoritma, 2026-11-30).** Bölüm 1–11 tasarımın geçmişidir; oradaki eşik 5 / 2
> ve "art arda 2 kötü eval" artık geçerli değildir. Denenen sürümler ve sonuçları bölüm 12'dedir.

## 1. Amaç

Lig eğitiminde ~40–70M adım arasında görülen **geç evre sürüklenmesini** (pasiflik, timeout artışı, bota ve E22'ye karşı
zayıflama) eğitim sırasında yakalayıp iyi bir noktaya geri dönerek aşmak.
Sürüklenme koşular arasında aynı adım aralığında çıktığı için (24.6, 24.6.3, 24.7) tek başına geri sarma aynı hatayı
tekrar yaşatabilir. Bu yüzden her geri sarmada seed değişir, 2. ve 3. geri sarmada keşif (std) artırılır.

Dağılım Exp 24.7 ile aynıdır (`scripted_prob` 0.25, `pfsp.anchor_min_share` 0.20, PFSP açık). Tek fark geri sarma mekaniğidir.

## 2. Eval ve skor

- Her **5M** snapshot sınırında hızlı eval (eşleştirilmiş seed, hücre başına **100 bölüm**).
- Hücreler (E22@100 **yok**): S1.2-start'a karşı eşit başlangıç, S1.2-start'a karşı savunma başlangıcı,
  pure pursuit bot, lead pursuit bot.
- **Skor = hücrelerin ortalama (galibiyet% − timeout%)**.
- E22@100 yalnız **son raporda** kullanılır; eğitimde, havuzda ve kararlarda yoktur (kirlenme olmaz).
- S1.2-start artık çapa olduğu için kısmen eğitimde görülür; tetikleyici "çapaya karşı pasifleşmeyi" ölçer.

## 3. Kötü eval ve tetik

- **Referans**: o ana kadar "iyi" sayılan tüm evallerin **en yüksek 3'ünün ortalaması**.
  1 iyi eval varsa o, 2 varsa ikisinin ortalaması, 3 veya daha fazlaysa en iyi 3'ün ortalaması.
  **Hiçbir olay referansı düşürmez** (zorunlu devam dahil, bölüm 5); yalnız yeni bir iyi eval onu yükseltebilir.
- Yeni eval **kötü** = `skor ≤ referans − 5`. Kötüler listeye girmez, iyiler girer.
  (Eşik 5: geriye dönük denemede 24.7'nin sürüklenmesini 40M'de yakalar; eşik 10'da 55M'de, 8'de 50M'de yakalıyordu.
  Bedeli: 24.6.3'te 40M ve 90M'de, 24.6'da 85M ve 95M'de de tetikler, bunların gerçek mi gürültü mü olduğu bilinmiyor.
  Tek eval gürültüsü ~3 puan ve en iyi 3 yanlılığı ~3 puan, yani 5 gürültü seviyesinde; bilinçli seçildi, geç yakalama
  yanlış alarmdan daha pahalı sayıldı.)
- Art arda **2 kötü eval** = tetik. Arada bir iyi eval gelirse kötü sayacı sıfırlanır.
- Tetik adımı = takılma noktası.

Bilinen sınır: referans yalnız yükselir ve "en iyi 3" seçimi gürültü yüzünden birkaç puan yukarı yanlıdır. Eşik 5 ile
efektif marj 2–3 puana inebilir, yani gürültü kaynaklı gereksiz tetik **bekleniyor**. Her tetiğe referans, skor ve fark
loglanır. Çok yanlış alarm çıkarsa (örn. ilk 40M'de veya sürüklenmesiz bölgelerde sık tetik) eşik 8'e çıkarılır ya da en iyi 3
yerine en iyi 5 alınır. Bütçe sınırı (takılma noktasına 3 hak, zorunlu devamda taban ilerler, 300M tavan) yanlış alarmın
zararını sınırlar.

## 4. Geri sarma

Hedef: **son "iyi" eval'in adımı** (tabandan aşağı inmez).

Geri yüklenen: o adımın Sample Factory checkpoint'i (ağırlık, optimizer, adım sayacı), `opponent_pool`, `pool_weights.json`,
`pfsp_state.json`, `pfsp_gate/`. Skor listesi de o adıma kırpılır.

Takılma noktasına özel **3 geri sarma hakkı**, basamaklı:

| geri sarma | seed | std |
|---|---|---|
| 1 | yeni | değişmez |
| 2 | yeni | checkpoint'in `log_std`'i Δ = +0.2 ile, boyut başına tavanlı |
| 3 | yeni | checkpoint'in `log_std`'i Δ = +0.4 ile, boyut başına tavanlı |

Std artırımı **boyut başına tavanlıdır**: `yeni = max(mevcut, min(mevcut + Δ, -0.6))`.
Sıkışmış boyutlar Δ kadar açılır ama -0.6'yı geçmez; zaten -0.6'nın üstündeki (geniş) boyutlara ve hiçbir boyutu
düşürmeye dokunulmaz. Gerekçe: 24.7 snapshot'larında `log_std` boyut 0 ve 1'de 10M'den 60M'ye -0.78 / -0.89'dan
-1.21 / -1.43'e daraldı (sürüklenme aralığıyla çakışıyor, korelasyon), boyut 2 ve 3 ise -0.64'ten -0.3 .. -0.5'e genişledi.
Tavan -0.6, 10M'deki seviyeye denk. Hangi boyutun hangi kumanda olduğu uygulamadan önce `policy_net.py`'de doğrulanır.
(Δ ve tavan tahmindir, ilk koşudan sonra ayarlanır.) Eğitim, takılma noktasını geçip orada **iyi eval** alırsa takılma
sayacı sıfırlanır; sonraki bir takılma yeni noktadır ve 3 hakkı yeniden başlar.

## 5. Zorunlu devam (3 hak da bitince)

Örnek: son iyi eval 65M, takılma noktası 75M. Üç geri sarma da 65M'den başladı ve 70M, 75M yine kötü çıktı.

1. 65M'ye bir daha **dönülmez**.
2. Bu takılma döngüsündeki **tüm denemelerin (ilk koşu + 3 geri sarma) 70M eval skorları** karşılaştırılır.
3. 70M skoru **en yüksek** olan denemenin 70M checkpoint'i, havuzu ve PFSP durumu yeni başlangıç olur.
   Std ayarı o checkpoint'in taşıdığı `log_std` ile gelir (std artırımı checkpoint'e bir kez yazıldığı için ayrıca taşımaya
   gerek yoktur; kalıcı bir hiperparametre kullanılırsa o denemenin değeriyle devam edilir).
4. O 70M eval'i **taban (floor)** olur, kötü bile olsa kabul edilir, ama **iyi eval değildir ve referansı hiç etkilemez**:
   referans hep o ana kadarki tüm iyi evallerin en iyi 3'ünün ortalamasıdır, yalnız iyi bir eval onu yükseltebilir, hiçbir
   şey düşüremez. (İlk uygulamada bu madde "yeni referans, liste bu tek değerle yeniden başlar" idi: Exp 24.8'de referans
   70.6'dan 64.4'e indi ve son 8 dilimde skorlar 58–65 "normal" sayılıp tetik gelmedi. Düzeltildi, 2026-11-24.)
   Sonraki tetiğin geri sarma hedefi, son iyi eval ile tabandan **daha geç olanıdır**.
5. Oradan **taze devam**: 75M ve 80M yeniden eğitilir ve yeniden eval edilir (eski 75M ölçümü kullanılmaz).
6. 75M ve 80M **sabit referansa göre art arda kötüyse** tetik, hedef o seçilen 70M (taban; arada iyi bir eval çıkarsa o). Bu yeni bir takılma noktasıdır (80M), sayaç 0, yine 3 hak.
7. O döngü de biterse zorunlu devam bir adım ilerler: döngünün denemeleri arasında **75M skoru en iyi** olan seçilir,
   taban 75M olur, vb.

Taban hep ileri gider, bu yüzden sistem aynı noktada sonsuza kadar dönmez.

Sonuç (kabul edilen bedel): sürüklenme her denemede sürerse referansın 5 puan altındaki her şey kötü sayılır ve her zorunlu
devam tabanı yalnız bir dilim ileri taşır (~8–9 dilim maliyet). Böyle bir koşu 100M'e ulaşmadan 300M tavanında durabilir;
final model döngü içi skora göre en iyi snapshot olur.

## 6. Üst sınırlar ve sonuç

- Toplam gerçek adım tavanı **300M**. Aşılırsa eğitim durur.
- Nihai model: döngü içi skora göre en iyi snapshot (E22 hiç kullanılmadan seçilir).
- Raporlama: seçilen model ve final, **E22@100** ve bot hücreleriyle X3'te değerlendirilir; bu, eğitimde ve kararlarda
  kullanılmamış tek referanstır.
- Her tetik ve geri sarma `rollback_log.jsonl`'e yazılır: adım, skorlar, referans, fark, seed, Δ std, hedef, sayaç.

## 7. Uygulama planı

| parça | içerik |
|---|---|
| `rollback_policy.py` | Saf durum makinesi (skorlar → devam / geri sar / zorunlu devam). Dosya ve cluster bilmez. |
| `test_rollback_policy.py` | Bölüm 3–5'teki senaryoları (takılıp geçen, 3 hak biten, zorunlu devam, taban ilerlemesi) birim testi |
| `rollback_store.py` | Adım deposu: dilim sonunda checkpoint, havuz ve PFSP durumunu `(deneme, adım)` altına kopyalar; geri yüklemede checkpoint'i yazar, havuzu kırpar, `log_std`'e tavanlı Δ uygular |
| `train.py` | `--resume`: havuzu yeniden tohumlamaz, `gate.check`'i atlar, `PfspGate` üyelerini `pfsp_state.json`'dan yükler; `--eval-every-steps 0` ile dilim sonu eval'i kapalı; dilim sonunda son snapshot'ı havuza ve kapıya verir |
| `rollback_runner.py` | **Dilimli kontrolcü.** Her 5M'lik dilim: `train.py`'yi başlat, dilim bitince depoya kopyala, tüm çekirdeklerle eval'i koştur (`eval_matchups`), skoru `rollback_policy`'ye ver, kararı uygula (devam / geri yükle + yeni seed + Δ std / zorunlu devam / dur). Durum dosyası tutar, sbatch süre sınırında ölürse yeniden gönderince kaldığı yerden sürer |
| `experiment_config.py` | `rollback:` bloğu (eşik 5, ardışık 2, hak 3, Δ listesi, tavan 300M, eval hücreleri) |
| `configs/exp24_8_stage1_4_rollback.yaml` | 24.7 + `rollback:` bloğu |
| `eval_matchups.py` | Yeni bayrak: S1.2'ye karşı "offensive" başlangıcı atlanır (skora girmiyor, eval ~%8 hafifler) |
| slurm betiği | Süre tahmini: 100M için ~3.5–4 saat (dilim başına eval ~5 dk + yeniden başlama ~2 dk), 300M'lik en kötü durum ~9–10 saat; durum dosyası sayesinde parçalı gönderilir |
| `EXPERIMENTS.md` | Exp 24.8 girişi (Hypothesis ile) |

### Neden dilimli (eğitim içi asenkron değil)

`eval_matchups` her rakip için 4 başlangıç tipini oynatır. Eval = 3 rakip (S1.2, pure, lead) × 4 başlangıç × 100 bölüm
= ~1200 bölüm. `slurm_eval_exp24_4.sh` yorumundan kaba tahmin: ~24.000 bölüm 120 çekirdekte ≤1.5 saat, yani 1200 bölüm
~4–5 dk (üst sınır). Eğitim içinde arka planda 16 işlemle ~30 dk sürer, oysa 5M adım eğitim ~5 dk. Eval yetişemez, kuyruk
birikir, karar gecikir. Bu yüzden dilimli kontrolcü: eğitim durur, eval tüm çekirdeklerle koşar, karar senkron verilir.
`train.py` ayrıca bugün resume edilemez (PFSP üyeleri bellekte, havuz her başlangıçta yeniden tohumlanır, kapı yeniden
koşulur), bu yüzden `--resume` modu gerekli.

Sınırlar: Sample Factory yerelde kurulu değil; kural motoru ve depo dosya işlemleri yerelde birim testlenir, `train.py`
resume ve dilim entegrasyonu ilk kez cluster'da çalışır. Önce küçük bir deneme koşusu (`--total-steps` küçük, 2–3 dilim)
şart. Adım anahtarı olarak kural motoru **dilim sıra numarasını** kullanır (gerçek env adımları kontrolcüde eşlenir).

## 8. Hypothesis

- **Desteklenir:** takılan her nokta 3 hak içinde (en geç zorunlu devamla) aşılır ve nihai modelin E22@100 eşit başlangıç
  galibiyeti ≥ %70, E22 timeout'u < %12, pursuit bot timeout'u < %8 olur (24.7: %61, %24, %19).
- **Çürür:** üç geri sarma da çoğu takılma noktasında başarısız olur ve zorunlu devam sık tetiklenirse. Bu, sürüklenmenin
  seed ve std ile aşılamayan yapısal bir neden taşıdığını gösterir; sonraki adım ödül şekli (timeout/pasiflik) veya havuz
  dinamiği olur.
- **Riskler:** yanlış alarm (bölüm 3), süre (en kötü 300M), skor hücrelerinin E22 tarafındaki bozulmayı görmemesi.

## 9. Uygulama durumu, çalıştırma ve doğrulanmamışlar

**Yazıldı ve yerelde testlendi** (`.venv/Scripts/python.exe -m tasks.dogfight_sf_scratch.<test>`): `rollback_policy.py`
(`test_rollback_policy.py`, 10 test), `rollback_store.py`, `rollback_eval.py`, `rollback_runner.py` (`test_rollback_runner.py`,
9 test: depo kaydet/geri yükle, tavanlı `log_std`, skor, tasarım senaryosunun uçtan uca döngüsü, üç farklı yerde öldürülen
kontrolcünün temiz koşuyla aynı sonuca varması, süre bütçesi, config farkı), `train.py --sliced / --resume`,
`PfspGate.load_state / submit_staged`, `eval_matchups.py --skip-cell`, `configs/exp24_8_stage1_4_rollback.yaml`,
`slurm_rollback.sh`. Mevcut `test_pfsp_gate` (22) ve `test_switching` (8) geçiyor.

**Ayrıntılar (koda göre, belgenin üstündekilere ek):**
- Kural motoru adım anahtarı olarak dilim sıra numarasını (1, 2, ...) kullanır. Takılma noktası = tetik adımı. Aynı tetik
  adımı aynı noktanın sayacını artırır; farklı bir tetik adımı veya takılma adımında ya da ötesinde gelen iyi bir eval sayacı
  sıfırlar. İlk eval her zaman iyidir. Tetik hep ikinci kötü evalde gelir, hedef hemen önceki iyi eval'dir.
- Her dilimin sonunda `train.py` son checkpoint'i `pool_staging/`'e `snap_<env>.pt` olarak bırakır (havuza girmez). Kontrolcü
  bu dosyayı oynatır. Bir sonraki dilim başlarken `PfspGate.submit_staged` onu kapıya verir, kapının değerlendirmesi o dilimin
  eğitimiyle üst üste biner (olağan koşudaki gibi) ve snapshot havuza girer. Depodaki her adım `pool_staging`'i de taşır,
  bu yüzden geri yüklemede snapshot yeniden kapıya girer.
- Dilimde `LeagueSnapshotObserver` 5M sınırı üretmez (sıklığı çok büyük); yalnız `gate.poll()` için kayıtlı kalır.
- Dilim sonu eval'i: S1.2-start (eşit, savunma başlangıçları; offensive atlanır) + pure + lead pursuit, hücre başına 100 bölüm,
  Eval X3 protokolü (paired, tohum 20261017, 50 ft). Hücre sayısı 11 × 100 = ~1100 bölüm.
- Aynı süre tahminine ek: PFSP kapısının değerlendirmesi dilim sonunda `gate.finish()` ile beklenir. Dilim başına tahmini
  yük: eval ~5 dk + kapının artığı + yeniden başlama ~2 dk; 100M için ~4–6 saat (ölçülecek).
- Her dilim yeni bir `train.py` süreci olduğu için ortamlar `np.random.seed(seed * 100003 + ortam no)` ile yeniden
  tohumlanır. Aynı `--seed` her dilimin başında aynı başlangıç ve rakip akışını tekrarlatırdı (ilk Exp 24.8 koşusunda
  böyleydi). Düzeltme (2026-11-24): `train.py --seed = deneme seed'i + 100 × dilim` (`rollback_runner.slice_seed`); deneme
  seed'i = `--seed` + deneme numarası.
- Std artırımı yalnız checkpoint'in `net.log_std`'ine yazılır (Adam durumu dokunulmaz). PPO onu birkaç M adımda tekrar
  daraltabilir. wandb'de adım ekseni geri sarmayla geri sıçrar; TensorBoard olayları da çakışır (yalnız görsel sorun).

**Çalıştırma:**
```
sbatch -J exp24_8 -t 08:00:00 --export=ALL,STAGE=exp24_8_stage1_4_rollback $REPO/tasks/dogfight_sf_scratch/slurm_rollback.sh
```
Süre dolarsa (çıkış kodu 3 veya sbatch süre sınırı) aynı komutla tekrar gönder: `rollback/state.json`'dan devam eder.
Çıktılar: `train_dir/<run>/rollback/log.jsonl` (her eval ve her geri yükleme), `rollback_summary.json`, `rollback_best.pt`
(döngü içi skora göre en iyi snapshot), `final_policy.pt` (son dilim).

**Doğrulanmamış (ilk cluster koşusunda bakılacak):**
1. Sample Factory resume: `--train_for_env_steps`, `--seed` açık komut satırı değerlerinin kayıtlı `config.json`'ı ezmesi,
   `checkpoint_p0`'daki tek checkpoint'ten devam, `env_steps`'in geri yüklenmesi.
2. Dilim sonunda checkpoint'in eğitim bitişinde yazıldığı (son `final_policy.pt` için zaten böyle).
3. `PfspGate.load_state` sonrası ağırlıkların ve çapa payının aynı çıkması (`pool_weights.json`).
4. Dilim başına yeniden başlama ve eval süresi.
Duman testi: üçüncü `[rollback]` satırından sonra işi durdur, aynı komutla yeniden gönder; ikinci başlangıç
`resume: N pool members, staged snapshots submitted ...` yazmalı ve dilim 4'ten sürmeli.

**Eşik geriye dönük denemesi (Eval X3 ızgaraları, tek eval gürültüsü ~3–4 puan):** 24.7'de ilk tetik eşik 10'da 55M, 8'de
50M, 5'te 40M; 24.6.2'de 10'da 65M, 5'te 60M; 24.6 ve 24.6.3 eşik 10'da hiç tetiklemez, 8'de de (24.6.3 7'de 90M'de),
5'te 85/95M ve 40/90M'de tetikler. 5 bilinçli seçildi (bölüm 3).

## 10. Exp 24.8.3: daha geniş eval skoru, eşik 2

Exp 24.8'in iki koşusunun Eval X3'ü (EXPERIMENTS.md) gösterdi ki skor E22@100 tarafını görmüyor: dilim skoru ile E22 win
korelasyonu 0.18 (ikinci koşu) ve 0.43 (ilk koşu). 80M ve 95M "kötü" sayıldı ama E22'ye karşı %76 ve %70 idi; 55M iyi sayıldı
ama koşunun en kötüsü (%42). Değişiklikler (kural kodu, `rollback_policy.py`, aynı; yalnız skor ve eşik):

- **Eşik 5 → 2** (kullanıcı kararı). Skor gürültüsü ~1 puana iner (aşağıda), plato yayılımı ~2. Geriye dönük deneme (24.8 ikinci
  koşu, rollback etkisi olmadan): eşik 5 hiç tetiklemez, 4: 80M ve 95M, 3 ve 2: 80M, 90M, 100M, 1.5: 40M de. Yanlış alarm
  riski artar (kabaca her ~11 dilimde bir); held-out RL gruplarının bunu azaltması beklenir, koşu gösterecek.
- **İki held-out dondurulmuş RL rakip** (lig havuzuna hiç girmez, yalnız eval; E22@100 gibi, ama kararlarda kullanılır):
  `S6@65M` (Exp 24.6'nın en iyi snapshot'ı) ve `E24.7@85M` (Exp 24.7'nin 85M snapshot'ı). Dosyalar
  `eval_pool/targets/holdout_s6_65M.pt` ve `holdout_e24_7_85M.pt`.
- **Bölüm sayısı 100 → 150** (rakip ve başlangıç kümesi başına).
- **Gruplar ve ağırlıklar** (skor = ağırlıklı ortalama, win % − timeout %):

  | grup | başlangıçlar | ağırlık |
  |---|---|---|
  | S1.2 eşit / S1.2 savunmacı | random+neutral / defensive | 1 / 1.5 |
  | pure eşit / pure savunmacı | random+neutral+offensive / defensive | 1 / 1.5 |
  | lead eşit / lead savunmacı | random+neutral+offensive / defensive | 1 / 1.5 |
  | S6@65M eşit / savunmacı | random+neutral / defensive | 1 / 1.5 |
  | E24.7@85M eşit / savunmacı | random+neutral / defensive | 1 / 1.5 |

  Toplam ağırlık 12.5 (savunmacı gruplar 7.5/12.5). Held-out RL'ye ve S1.2'ye karşı hücum (offensive) başlangıcı oynanmaz.
  Savunmacıya ağırlık 1.5 (kullanıcı kararı; 2 ve 3 de tartışıldı), çünkü sürüklenme savunma başlangıçlarında pasifleşme (win↓ timeout↑) olarak görünüyor; ama E22 win ile
  ilişkisi tek koşuda +0.68, ötekinde −0.12: bu bir bahis, ağırlık 1.5 bu yüzden (1 ile 2 arası).
- **Hesaplanan gürültü** (grup başına SE, 150 bölüm): S1.2 eşit ~2.4, S1.2 savunma ~3.7, botlar ~1.5, held-out eşit ~4.6, held-out
  savunma ~2.6; ağırlıklı skorun SE'si ≈ 1.0–1.05 (24.8'deki dört grup, ağırlık 1: ≈ 1.4).
- **Maliyet:** ~2550 bölüm/eval (24.8: ~1100), eval ~220 sn, dilim ~11–11.5 dk, 20 dilim ~3.9 saat; 60 dilimlik tavan ~11.5 saat
  (iki 8 saatlik iş, `state.json`'dan devam).
- **Kod:** `rollback_eval.build_groups / skipped_cells / rollback_score(cells, groups)`, `eval_command(..., holdouts)`, config
  anahtarları `rollback.holdouts` ({etiket: yol}) ve `rollback.defensive_weight`; config `exp24_8_3_stage1_4_rollback_holdout.yaml`.
  Testler: `test_rollback_runner.py` (13).
- **Hypothesis** ve ölçüt: EXPERIMENTS.md, Exp 24.8.3. Doğrulanacak: skorun E22 win ile korelasyonu (X3 sonrası, dilimler üzerinde)
  0.4'ün üstüne çıkıyor mu; tetikler kötü E22 snapshot'larına mı denk geliyor.

## 11. Exp 24.9f: eşik 0

`threshold: 0` artık geçerli: skor referansın altındaysa dilim "bad", eşitse "good" (eşik > 0 iken kural değişmedi: skor <= referans - eşik). Bütçe 500M (100 dilim); diğer kurallar, skor ve held-out rakipler Exp 24.9e ile aynı.

## 12. Denenenler ve sonuçları

Her satır bir koşudur. Ayrıntı ve ham tablolar: EXPERIMENTS.md (Exp 24.8 – 24.9f-c1s1). W = galibiyet %.

### 12.1 İlk sürümler (eski sabit başlangıçlar, E22@100'e karşı eşit başlangıç, 50 bölüm/snapshot)

| koşu | kurallar | dilim / rollback / zorla | 30M..95M W | son model W | ne öğrendik |
|---|---|---|---|---|---|
| 24.8, 1. koşu | eşik 5, ardışık 2, skor: S1.2 + iki bot; zorla devamda referans düşüyordu | 31 dilim | 55 | 64 | Sürüklenme geçilemedi; referansın düşmesi hataydı, düzeltildi |
| 24.8, 2. koşu | düzeltilmiş kural | 20 / 0 / 0 | 62 | 64 | Hiç tetiklemedi; skor E22 tarafını görmüyor (korelasyon 0.18) |
| 24.8.3 | eşik 2, iki held-out rakip, 150 bölüm, savunma ağırlığı 1.5 | 49 / 14 / 1 | 60 | 80 | Son model iyi, ama skor model seçici olarak zayıf; kazancın rollback'ten geldiği gösterilemedi |

### 12.2 Yeni (rastgele) başlangıçlar, PFSP + opponent switching ile

Hepsi 100M tutulan adım, aynı final eval (50 eşleştirilmiş bölüm). "3 final": 24.4b, 24.7 ve 24.8.3 finallerine karşı eşit
başlangıç W ortalaması (24.4b ve 24.7 skorun içinde, 24.8.3 dışında).

| koşu | kural farkı | dilim / rollback / zorla | E22 eşit, 30M..final / son | E22 savunma, 30M..final / son | 3 final, son |
|---|---|---|---|---|---|
| a (karşılaştırma) | rollback yok, PFSP ve switching de yok | – | 66 / 63 | 29 / 30 | 43 |
| e | eşik 2, ardışık 2 | 22 / 1 / 0 | 65 / 66 | 25 / 30 | 30 |
| f | eşik 0, ardışık 2 | 41 / 10 / 1 | 71 / 82 | 38 / 40 | 46 |
| f + gamma 0.996 | eşik 0, ardışık 2, uzun ufuk | 40 / 10 / 0 | 70 / 77 | 33 / 34 | 24 |
| f_c1, seed 0 | eşik 0, **ardışık 1** | 40 / 20 / 3 | 65 / 86 | 26 / 24 | 48 |
| f_c1, seed 1 | eşik 0, **ardışık 1** | 36 / 15 / 3 | 70 / 88 | 38 / 50 | 53 |

Okuma:
- **Eşik 2 → 0:** e'de rollback yalnız bir kez çalıştı. f, e'den E22'ye karşı 6 (30M..final) ve 16 (son model) puan önde; tek
  seed ve neredeyse iki kat hesap.
- **Gamma 0.996:** savunma kazancı lig eklemeleriyle büyük ölçüde kayboldu, lig finallerine karşı belirgin kötü. Alınmadı.
- **Ardışık 2 → 1:** iki seed'de de lig finallerine karşı f'nin önünde (E24.8.3'e karşı 30M..final: f 17, seed 0: 26, seed 1: 22),
  son modelde fark küçük (46'ya 48 ve 53). Savunma seed'e bağlı (26 / 38, f 38): seed 0'ın zayıf savunması tekrarlanmadı.
  Önceden yazılan üç ölçüt (24.8.3 finaline karşı >= 52, E22 eşit >= 66, E22 savunma >= 38) seed 0'da 0/3, seed 1'de 2/3
  tuttu. Bedeli: rollback sayısı 1.5–2 kat.
- **log_std artırımı:** 24.8'de görünür bir etkisi olmadı; f'de takılmayı geçen rollback'ler artırımlı ve artırımsız denemelere
  dağıldı. Zararı da görülmedi, kuralda kaldı.

## 13. Nihai algoritma

**Seçim: eşik 0 ve tek kötü dilimde rollback** (`configs/exp24_9f_c1_stage1_4_pfsp_switch_rollback_t0.yaml`; ikinci seed
`..._c1s1_...`, `SEED=1`).

1. Eğitim 5M'lik dilimlerle yapılır (PFSP + opponent switching ligi).
2. Her dilim sonunda snapshot değerlendirilir: S1.2 başlangıç politikası, pure ve lead pursuit botları, E24.4b ve E24.7
   finalleri (held-out, havuza girmez); eşit ve savunma başlangıç grupları; rakip ve başlangıç kümesi başına 150 bölüm,
   eşleştirilmiş seed. Skor = ağırlıklı ortalama (W % − timeout %), savunma gruplarının ağırlığı 1.5.
3. Referans = o ana kadarki en iyi 3 **iyi** skorun ortalaması (3'ten azsa olanların ortalaması). İlk dilim her zaman iyidir.
4. Skor < referans ise dilim kötüdür ve **hemen** rollback yapılır (eşit skor iyidir).
5. Rollback: son iyi dilimin checkpoint'i (ağırlık, optimizer, adım), rakip havuzu ve PFSP durumu geri yüklenir; yeni seed.
   Aynı takılma noktasında 2. ve 3. denemede `log_std` +0.2 / +0.4 (boyut başına tavan −0.6).
6. 3 hak bitince zorla devam: o noktadaki denemelerin en iyisinden sürülür; referans düşmez.
7. 100M tutulan adımda ya da toplam 500M eğitilen adımda durur. Çıktılar: `final_policy.pt` ve `rollback_best.pt`.

Önerilen model: seed 1 koşusunun `final_policy.pt`'si.

**Kanıtın sınırı:** ardışık 1'in ardışık 2'den iyi olduğu kesin değildir. f tek seed'dir, son model hücreleri ±15 puan oynar ve
skordaki rakiplerin ikisi (E24.4b, E24.7) lig kıyasında da kullanılır. Tek tutarlı bulgu, iki seed'de de lig finallerine karşı
küçük kazançtır.

**Bilinen kenar durumlar:**
- Son adımda zorla devam olursa koşu bir dilim fazla eğitir (tetik kontrolü, "son adım" kontrolünden önce gelir). Seed 1'de
  oldu: final model 105M'dedir. Kod düzeltilmedi.
- 3 iyi dilim birikene kadar referans tek ya da iki ölçüme dayanır; ilk skor şanslı yüksekse eğitim başta sık geri sarar
  (seed 1'de 10M–15M'de görüldü, sonra aşıldı).
