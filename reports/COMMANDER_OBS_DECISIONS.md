# Commander gözlem uzayı kararları

Exp 27’deki uçak token’ını temel alıyoruz. Her satır tek bir girdiyi gösteriyor.

## Uçak token’ı (17.12.2026)

Her iki takımın konumları için canlı mavi uçakların merkezi ve dairesel ortalama yönü korunacak. Böylece kırmızı uçak kayıpları referans çerçevesini değiştirmeyecek.

| Girdi | Gösterim | Karar | Açıklama |
| --- | --- | --- | --- |
| Takım | `is_blue` | Korunacak | Mavi için 1, kırmızı için 0. Ortak encoder takım bilgisini doğrudan alıyor. |
| Hayatta | `alive` | Kaldırılabilir | Geçerli uçaklarda hep 1. `blue_present` ve `red_alive` maskeleri ölü ve boş slotları zaten ayırıyor. |
| İleri konum (doğrusal) | `fwd / 100000` | Korunacak | Takım merkezinden ortalama uçuş yönündeki mesafe (ft). İleri pozitif, geri negatif. |
| Sağ konum (doğrusal) | `right / 100000` | Korunacak | Takım merkezinden ortalama uçuş yönüne dik yatay mesafe (ft). Sağ pozitif, sol negatif. |
| Mutlak irtifa (doğrusal) | `(alt - 15000) / 15000` | `alt / 40000` yerine kullanılacak | Alt modeldeki gibi 15.000 ft’te 0, 30.000 ft’te 1 değerini alır. |
| Takım ortalamasına göre irtifa (doğrusal) | `(alt - alt_b) / 15000` | Ölçek 20.000 ft’ten 15.000 ft’e değiştirilecek. | `alt_b` canlı mavilerin ortalama irtifasıdır. Ölçek, alt modeldeki doğrusal irtifa farkıyla aynıdır. |
| Göreli yön (sinüs) | `sin(psi - hdg)` | Korunacak | Uçağın yatay burun yönünün sağ eksenindeki bileşeni. `hdg` canlı mavilerin dairesel ortalama yönüdür. |
| Göreli yön (kosinüs) | `cos(psi - hdg)` | Korunacak | Uçağın yatay burun yönünün ileri eksenindeki bileşeni. İki bileşen birlikte ±180° geçişinde sürekliliği korur. |
| Pitch | `theta / (π / 2)` | Korunacak | −90° ile +90° arasındaki pitch açılarını doğrusal olarak `[-1, 1]` aralığına taşır. |
| Roll (sinüs) | `sin(phi)` | Eklenecek | Kosinüsle birlikte `phi / π` gösteriminin yerini alacak. İki bileşen ±180° geçişinde sürekliliği korur. |
| Roll (kosinüs) | `cos(phi)` | Eklenecek | Sinüs değeri aynı olan açıları ayırt eder. Örneğin 0° için 1, 180° için −1 değerini alır. |
| Hız | `(vc_kts - 400) / 400` | `vc_kts / 1000` yerine kullanılacak | Alt modelle aynı kalibre edilmiş hava hızı kullanılır. 400 knot 0’a, 800 knot 1’e karşılık gelir. |
| Mutlak enerji | `(E - 22000) / 21000` | Eklenecek | Alt modeldeki gibi `E = alt + vt_fps² / (2g)` kullanılır. |
| Takıma göre enerji | `(E - E_blue_mean) / 20000` | Ölçek 30.000’den 20.000’e indirilecek. | Referans canlı mavilerin ortalama enerjisidir. Ölçek alt modeldeki enerji farkıyla aynıdır. |
| Rotada mı (NAV) | `is_navigating` | Korunacak | Mavi uçak NAV modundaysa 1, diğer durumlarda 0. Kırmızı uçaklarda her zaman 0. |
| Görev süresi | `min(task_age_s, 90) / 90` | Üst sınır ve normalizasyon ölçeği 60 saniyeden 90 saniyeye çıkarılacak. | Mavi uçağın aynı hedefe atandığı veya kesintisiz NAV modunda kaldığı süreyi saniye cinsinden ölçer. NAV içinde rota değişse de sayaç devam eder. Kırmızı uçaklarda her zaman 0. |

Kırpma (clipping) kararı henüz açık.

### Uçak token’ında geçmiş kareler (17.12.2026)

Her uçağın güncel durumu ile 3 ve 6 saniye önceki durumları aynı token içinde birleştirilecek. Takım bilgisi yalnızca bir kez verilecek. Geçmiş kareleri güncel eksenlerde ifade edebilmek için ham fiziksel durumlar saklanacak.

Güncel karar anı `t`, gözlemin ait olduğu an `s` olsun. `s` değerleri `t−6`, `t−3` ve `t` olacak.

- **İleri ve sağ konum** için uçağın `s` anındaki konumu, canlı mavilerin `t` anındaki merkezine ve dairesel ortalama yönüne göre ifade edilecek.
- **Göreli irtifa** her karede `(alt(s) - alt_b(t)) / 15000` olacak. Böylece takım birlikte tırmandığında da dikey hareket görülecek.
- **Göreli yön** için her karede `sin(psi(s) - hdg(t))` ve `cos(psi(s) - hdg(t))` kullanılacak. Konum ve yönelim aynı eksenlerde kalacak.
- **Göreli enerji** her karede `(E(s) - E_blue_mean(s)) / 20000` olacak. Ortalama, o karede canlı olan mavilerden hesaplanacak. Mutlak enerji uçağın kendi enerji değişimini, göreli enerji ise o sırada takım ortalamasından ne kadar ayrıldığını gösterecek.

## Uçak çiftlerine ait özellikler (Pair features)

Bu öneriler henüz karara bağlanmadı.

| Girdi | Önerilen gösterim | Açıklama |
| --- | --- | --- |
| Mavi-kırmızı irtifa farkı (doğrusal) | `delta_alt / 15000` | Fark, kırmızının irtifasından mavinin irtifası çıkarılarak ft cinsinden hesaplanır. |
| Mavi-kırmızı irtifa farkı (logaritmik) | `_slog(delta_alt, 500, 10000)` | Aynı farkın işaretini korur. Kırmızı daha yüksekteyse değer pozitiftir. |
| Mavi-mavi irtifa farkı (logaritmik) | `_slog(delta_alt, 500, 10000)` | İkinci mavinin irtifasından birinci mavinin irtifası çıkarılır. Alt modeldeki gibi yalnızca işaretli logaritma kullanılır. |
