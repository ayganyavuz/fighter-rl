# trajs — trajectory generator denemeleri

Meta policy'nin üreteceği trajectory'lerin temsilini seçmek için çalışma alanı. Henüz eğitim yok: temsiller
kural bazlı/rastgele örneklenir, Rerun'da yan yana çizilir, kural bazlı bir takipçi uçak JSBSim'de bunları uçar.

Çerçeve: her şey kendi uçağımıza göre NED, ft (orijin = uçağımız). Parametreler her temsilde `[-1, 1]^dim`
(meta policy'nin çıkışı gibi), temsil bunu kendi fiziksel aralığına çevirir.

Uçulabilirlik (`reps.load_ratio`): eğri boyunca gereken yük faktörü `n_req = |a_dik - g_dik| / g` (geometrik
yollarda sabit hızda `a_dik = κ V² N`) ÷ F-16'nın o irtifa/Mach'taki maksimumu (`aml_f16_tables.json`, LODMX).
Zamanlı yollarda ayrıca hız 300-1300 ft/s ve teğetsel ivme -1.5..+1 g sınırları (yoksa quintic hızı sıfırdan
geçirip "geri vites" yapabiliyor). Renk: yeşil oran ≤ 0.7, sarı ≤ 1, kırmızı > 1 (uçulamaz).

## Temsil listesi

| # | Ad | Çıktı (dim) | Zaman? | Durum | Notlar |
|---|---|---|---|---|---|
| 1 | `hermite_own` | kendi çerçevemizde hedef konum (r, az, el) + hedef yön (az, el) + teğet ölçeği (6) | yok | galeri + uçuş | Başlangıç teğeti = hız vektörü. Kübik Bézier ile aynı şey |
| 2 | `hermite_opp` | rakibin çerçevesinde hedef konum + yön ofseti + öngörü süresi T (6) | T | galeri + uçuş | Rakibe göre tanımlı, "6 o'clock'a gir" gibi hedefler doğrudan |
| 3 | `bspline` | K=4 serbest kontrol noktası, her biri (dönüş az, dönüş el, uzunluk) (12) | yok | galeri + uçuş | Fazla ifade gücü, ama rastgele örnekler uçulamaz olabilir |
| 4 | `primitives` | 3 sabit-g segment, her biri (ρ, n ÷ n_max, süre 0.5-10 s) (9) | var | galeri + uçuş | AMLB'nin dili (manevra düzlemi + g). Merkezcil ivme ≤ (n_max-1) g, her düzlemde uçulabilir |
| 5 | `dubins` | hedef konum (r, az, el) + hedef baş açısı (4) | yok | galeri + uçuş | Yatayda 2D Dubins (min yarıçap n_max'tan), irtifa kübik (başta uçuş yolu açısı, hedefte yatay). Dikey hedef yönünü ifade edemez |
| 6 | `quintic` | hedef konum + hedef hız (hız, az, el) + süre T (7) | var | galeri + uçuş | Min-jerk polinom; hız/enerji profilini de taşır |

Sonra eklenebilecek adaylar (henüz kod yok):
- **clothoid / Euler spirali**: eğriliği doğrusal değişen parçalar, yol planlamada klasik
- **öğrenilmiş primitif kütüphanesi**: eğitilmiş RL politikamızın rollout'larından kesitler, kümelenmiş (k-means / VAE latent). Meta policy bir indeks veya latent seçer
- **hedef durum + düşük seviye RL**: spline'ı hiç çizmeyip yalnızca hedef durumu düşük seviye politikaya gözlem olarak vermek

## Kural bazlı hedefler (şimdilik)

Kurallar bir **hedef durum** üretir (konum + yön, rakibe göre). Her temsil, hedefe en yakın uçulabilir
parametreyi arar (`rules.fit`): hedef durum alanlar (1, 2, 5, 6) `encode` ile hedefin kendisinden başlar;
galeride adil karşılaştırma için önce differential evolution, sonra Powell. Uçuşta her yeniden planlama önceki
planın parametrelerinden başlayan kısa bir Powell.
Bu da bir ifade gücü testi: hangi temsil hangi hedefe ne kadar yaklaşabiliyor?

| Kural | Hedef |
|---|---|
| `pure` | rakibin şimdiki konumu, yön = görüş hattı |
| `lead` | rakibin T s sonraki konumu |
| `lag` | rakibin 3 s önceki konumu (hızıyla geriye), yön = rakip hızı |
| `rear_quarter` | rakibin T s sonraki konumunun 3000 ft arkası, yön = rakip hızı |
| `high_yoyo` | rear_quarter noktasının 4000 ft üstü, yön rakip hızından 25° aşağı (tek segment yaklaşımı) |
| `extend` | rakipten uzağa 15000 ft, 10° dalış (savunma) |

## Çalıştırma

```bash
# temsiller yan yana, her senaryo bir zaman adımı (Rerun'da "senaryo" zaman çizgisini kaydır)
PATH=$PWD/.venv/bin:$PATH .venv/bin/python -m trajs.gallery [--samples 40]

# takipçi uçak JSBSim'de: mavi bir temsil + kuralla spline uçar, kırmızı bir bot
PATH=$PWD/.venv/bin:$PATH .venv/bin/python -m trajs.fly --rep hermite_opp --rule rear_quarter --red straight
```

`fly.py`'nin takipçisi (`SplineFollower`, AMLB'nin uçuş katmanı): plan üzerinde en yakın noktadan `--lookahead-s`
ilerideki havuç noktasına manevra düzlemi + intercept circle yükü. AMLB'nin dalış kurtarması ve gaz kuralı aynen.
`--no-shoot` olmadan rakip burnun 30° içinde ve 6000 ft'ten yakınsa burnu ona çevirir (atış).

## İlk gözlemler (2026-10-25, 5 senaryo, `gallery.py --no-viewer`)

- **dubins**: kural hedeflerinin hepsine yatayda ~0 ft; rastgele örneklerin %98'i uçulabilir (yapı gereği 0.8 n_max).
  Dikeyi ifade edemiyor (high_yoyo'da hep 25° yön hatası), hız/enerji yok, CCC döngüleri (360° tur) çıkarabiliyor.
- **quintic**: hız sınırları eklenince bile çoğu hedefe ulaşıyor, enerji profilini taşıyor; rastgele örneklerin
  ancak %20'si uçulabilir (rastgele süre/hız seçimi çoğunlukla imkansız ivme istiyor).
- **primitives**: rastgele örneklerin %100'ü uçulabilir, kapsama yüksek; ama hedefe ulaşma optimizasyonla bile
  zor (konum hataları binlerce ft): hedef durum doğrudan parametre değil.
- **hermite_own / hermite_opp**: öndeki hedeflerde kusursuz, arkadaki/dönüş gerektiren hedeflerde (lag,
  rear_quarter, defensive) uçulabilir çözüm bulamıyor. hermite_opp savunma manevralarını hiç ifade edemiyor
  (aralıkları rakibin etrafında).
- **bspline**: rastgele örneklerin %2'si uçulabilir; 12 boyut, optimizasyonla orta düzey.
- Takipçi (`fly.py --no-shoot --replan-s 5`): 5 s'lik planları ortalama 90-190 ft, p90 200-500 ft hatayla
  uçuyor (quintic en iyi). Kural hedefleri süre bilgisi taşımıyor: bu bir sonraki tartışma konusu.

## Waypoint takip PPO'su (Traj 1, EXPERIMENTS.md)

Düşük seviye politika verilen spline'ı alpha ile takip edecek. İlk adım: yalnızca takip.

- `spline_gen.py`: uçağın o anki durumundan rastgele uçulabilir plan (Dubins / primitives, %50-%50; irtifa
  6.000-35.000 ft, bitiş rakipten ≤ 60.000 ft) ve önümüzdeki 3 waypoint (1 s aralıklı) gövde çerçevesinde.
- `follow_env.py`: Exp 24.3'ün v3 gözlemi (308) + alpha (şimdilik 1) + 3 × (göreli konum, yol yönü) = 327.
  Her 5 s yeni plan. Ödül yalnızca `exp(-(d/500 ft)^2) * max(0, cos θ)`. Rakip düz uçan, etkisiz bir dummy.
- `train_follow.py` + `configs/follow_v1.yaml`: Exp 24.3'ün modeli ve PPO tarifi, sıfırdan, 10M adım.
- `watch_follow.py`: eğitilen politikayı Rerun'da izleme.

```bash
.venv-sf/bin/python -m trajs.train_follow trajs/configs/follow_v1.yaml --num-workers 8 --run-name follow_v1
PATH=$PWD/.venv/bin:$PATH .venv/bin/python -m trajs.watch_follow trajs/train_dir/follow_v1/final_policy.pt
```
