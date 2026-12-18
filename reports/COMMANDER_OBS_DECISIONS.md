# Commander gözlem uzayı kararları

Exp 27’deki uçak token’ını temel alıyoruz. Her satır tek bir girdiyi gösteriyor.

## Uçak token’ı (17.12.2026)

**Sabit NED eksenleri ve güncel takım merkezi.** Her Commander, her karar anında kendi canlı uçaklarının merkezini orijin alacak. İki takımın yatay konumları da bu ortak merkeze göre kuzey ve doğu eksenlerinde ifade edilecek. Eksenler takımın ortalama yönüyle dönmeyecek. Böylece zıt yönlerde uçuş sırasında ortalama heading kaynaklı ani eksen değişimleri önlenecek. Göreli irtifada yukarı yön pozitif kalacak.

| Girdi | Gösterim | Karar | Açıklama |
| --- | --- | --- | --- |
| Takım | `is_own` (Exp 27’de `is_blue`) | Yalnızca güncel karede verilecek. | Gözlemi alan Commander’ın kendi takımı için 1, rakip takım için 0. |
| Hayatta | `alive` | Token’dan kaldırılacak. | Geçerli uçaklarda hep 1. Ölü ve boş slotları ayıran `blue_present` ve `red_alive` maskeleri korunacak. |
| Kuzey konumu (doğrusal) | `(north - north_center) / 100000` | İleri konumun yerini alacak. | Güncel takım merkezine göre kuzey pozitif, güney negatif (ft). |
| Doğu konumu (doğrusal) | `(east - east_center) / 100000` | Sağ konumun yerini alacak. | Güncel takım merkezine göre doğu pozitif, batı negatif (ft). |
| Mutlak irtifa (doğrusal) | `(alt - 15000) / 15000` | `alt / 40000` yerine kullanılacak | **Alt modelle aynı formül.** 15.000 ft’te 0, 30.000 ft’te 1 değerini alır. |
| Takım ortalamasına göre irtifa (doğrusal) | `(alt - alt_b) / 15000` | Ölçek 20.000 ft’ten 15.000 ft’e değiştirilecek. | **Alt modelden yalnızca ölçek alındı.** Alt model hedefle irtifa farkını, Commander ise canlı mavilerin ortalamasından (`alt_b`) farkı kullanır. |
| Heading (sinüs) | `sin(psi)` | Kuzey referanslı heading kullanılacak. | Yatay yönün doğu bileşeni. |
| Heading (kosinüs) | `cos(psi)` | Kuzey referanslı heading kullanılacak. | Yatay yönün kuzey bileşeni. |
| Pitch | `theta / (π / 2)` | Korunacak | −90° ile +90° arasındaki pitch açılarını doğrusal olarak `[-1, 1]` aralığına taşır. |
| Roll (sinüs) | `sin(phi)` | Eklenecek | **Alt modelle aynı formül.** Kosinüsle birlikte `phi / π` gösteriminin yerini alacak. İki bileşen ±180° geçişinde sürekliliği korur. |
| Roll (kosinüs) | `cos(phi)` | Eklenecek | **Alt modelle aynı formül.** Sinüs değeri aynı olan açıları ayırt eder. Örneğin 0° için 1, 180° için −1 değerini alır. |
| Hız | `(vc_kts - 400) / 400` | `vc_kts / 1000` yerine kullanılacak | **Alt modelle aynı formül.** Kalibre edilmiş hava hızında 400 knot 0’a, 800 knot 1’e karşılık gelir. |
| Tırmanma hızı | `hdot / 1000` | Eklenecek | **Alt modelle aynı formül.** İrtifanın anlık değişim hızı (ft/s). Tırmanışta pozitif, alçalışta negatiftir. |
| G kuvveti (normal yük faktörü) | `nz / 12` | Eklenecek | **Alt modelle aynı formül.** Uçağın gövde eksenlerindeki anlık normal yük faktörünü gösterir. |
| Mutlak enerji | `(E - 22000) / 21000` | Eklenecek | **Alt modelle aynı formül.** `E = alt + vt_fps² / (2g)` kullanılır. |
| Takıma göre enerji | `(E - E_blue_mean) / 20000` | Ölçek 30.000’den 20.000’e indirilecek. | **Alt modelden yalnızca ölçek alındı.** Alt model hedefin enerjisini, Commander ise canlı mavilerin ortalama enerjisini referans alır. |
| Rotada mı (NAV) | `is_navigating` | Korunacak | Kendi takımındaki uçak NAV modundaysa 1, diğer durumlarda 0. Rakiplerde geçmiş kareler dahil her zaman 0. |
| Önceki NAV mesafesi | `prev_nav[0]` | Bir kez eklenecek | Mesafe komutu (`range`). |
| Önceki NAV azimutu | `prev_nav[1]` | Bir kez eklenecek | Yatay açı komutu (`az`). |
| Önceki NAV yükseliş açısı | `prev_nav[2]` | Bir kez eklenecek | Dikey açı komutu (`el`). |
| Önceki NAV yön değişimi | `prev_nav[3]` | Bir kez eklenecek | Yön değişimi komutu (`dpsi`). |
| Önceki NAV plan hızı | `prev_nav[4]` | Bir kez eklenecek | Planlanan hız komutu (`V_plan`). |
| Görev süresi | `min(task_age_s, 90) / 90` | Yalnızca güncel karede, 90 saniye üst sınırıyla verilecek. | Kendi takımındaki uçağın aynı hedefe atandığı veya kesintisiz NAV modunda kaldığı süreyi saniye cinsinden ölçer. NAV içinde rota değişse de sayaç devam eder. Rakiplerde her zaman 0. |
| Toplam hasar sayacı | `clip(accumulated_damage / tracking_steps_to_win, 0, 1)` | Her iki takımın uçak token’larına birer özellik olarak eklenecek. | Karşı takımdan o uçağa gelen güncel sayaç katkıları toplanır. Toplam sıfırken değer 0, hasar eşiğinde 1 olur. |

**Rakip görev bilgileri gizli kalacak.** Her iki Commander da rakip uçaklar için NAV durumunu, görev süresini ve önceki NAV komutunun beş parametresini 0 olarak alacak. Bu kural geçmişte yer alan alanlara da uygulanacak. Rakipteki 0 değeri görev bilgisinin gizlendiğini belirtir. Kendi takımını rakipten ayırmak için `is_own` yeterlidir.

### Tüm gözlem girdilerinde sayısal kontrol ve kırpma

Token, BB ve BR girdilerinin tüm zaman dilimlerinde manuel normalizasyondan sonra alt modeldeki `_clean` sırası uygulanacak. Ham simülasyon durumları değişmeyecek.

| Sıra | Kontrol | Uygulama |
| --- | --- | --- |
| 1 | NaN | `NaN` yerine `0` yazılacak. |
| 2 | Inf | `+Inf` yerine `1`, `-Inf` yerine `-1` yazılacak. |
| 3 | Clipping | Tüm değerler `[-1, 1]` aralığına kırpılacak. |

Kırpma uç değerlerin etkisini sınırlar. Aynı sınırı aşan değerler arasındaki fark kaybolur. Commander’da kırpmanın sıklığı ve öğrenmeye etkisi henüz ölçülmedi.

### Uçak token’ında geçmiş kareler (17.12.2026)

Her uçağın güncel durumu ile 3 ve 6 saniye önceki durumları aynı token içinde birleştirilecek. Takım bilgisi ve görev süresi yalnızca güncel karede verilecek. Geçmiş kareleri güncel eksenlerde ifade edebilmek için ham fiziksel durumlar saklanacak.

**Önceki NAV komutu** yalnızca bir önceki karar adımından alınacak. Takipçiye verilen beş parametre `[-1, 1]` ölçeğinde bir kez eklenecek, 3 ve 6 saniyelik geçmişte tekrarlanmayacak. Bölüm başında ve güncel `is_navigating = 0` olduğunda beş değer de sıfır olacak. Daha eski bir NAV komutu taşınmayacak. Geçerlilik için mevcut `is_navigating` kullanılacak.

Güncel karar anı `t`, gözlemin ait olduğu an `s` olsun. `s` değerleri `t−6`, `t−3` ve `t` olacak.

- **Kuzey ve doğu konumları** için üç karede de aynı güncel merkez kullanılacak. Her karede `(north(s) - north_center(t)) / 100000` ve `(east(s) - east_center(t)) / 100000` hesaplanacak.
- **Göreli irtifa** her karede `(alt(s) - alt_b(t)) / 15000` olacak. Böylece takım birlikte tırmandığında da dikey hareket görülecek.
- **Heading** için her karede uçağın o andaki yönü `sin(psi(s))` ve `cos(psi(s))` ile gösterilecek. Takımın ortalama yönü çıkarılmayacak.
- **Göreli enerji** her karede `(E(s) - E_blue_mean(s)) / 20000` olacak. Ortalama, o karede canlı olan mavilerden hesaplanacak. Mutlak enerji uçağın kendi enerji değişimini, göreli enerji ise o sırada takım ortalamasından ne kadar ayrıldığını gösterecek.

## Uçak çiftlerine ait özellikler (Pair features)

Her iki çift türünde de anlık yaklaşma hızı (`closure`, ft/s), birinci uçağın ikinciye göre hızının birinciden ikinciye uzanan doğrultudaki izdüşümüdür. Pozitif değer yaklaşmayı, negatif değer uzaklaşmayı gösterir.

**BB ve BR’de doğrusal irtifa farkı neden ayrı bir girdi değil?** Aynı karedeki iki uçak için normalize edilmiş mutlak irtifaları veya ortak referansa göre hesaplanan göreli irtifaları birbirinden çıkarmak aynı sonucu verir:

- Mutlak irtifadan `(h_j - 15000) / 15000 - (h_i - 15000) / 15000 = (h_j - h_i) / 15000`
- Göreli irtifadan `(h_j - alt_b) / 15000 - (h_i - alt_b) / 15000 = (h_j - h_i) / 15000`

Bu eşitlikler token değerleri kırpılmadığında geçerlidir. Doğrusal fark tokenlardan tek bir çıkarma işlemiyle elde edilebildiği için her iki çift bloğunda irtifa farkı yalnızca `_slog(delta_alt, 500, 10000)` ile gösterilecek.

### Mavi-mavi çiftleri (BB)

| Girdi | Gösterim | Karar | Açıklama |
| --- | --- | --- | --- |
| Mesafe (doğrusal) | `(d - 75000) / 75000` | Logaritmik mesafeyle birlikte kullanılacak. | **Alt modelin düşman bloğundan alındı.** Dost bloğunda doğrusal mesafe yok. `d` iki uçak arasındaki 3B mesafedir (ft). 75.000 ft’te çıktı 0, 150.000 ft’te 1 olur. |
| Mesafe (logaritmik) | `_log_distance(d)` | Genel kırpma uygulanacak. | **Alt modelin `_log_distance` dönüşümü.** Kırpma sonrası 200 ft ve altında çıktı −1, 100.000 ft ve üzerinde 1 olur. |
| Yaklaşma hızı | `closure / 2200` | Anlık hesap korunacak, genel kırpma uygulanacak. | **Alt modelden yalnızca ölçek alındı.** Alt model ardışık mesafeleri, Commander anlık hız vektörlerini kullanır. |
| İrtifa farkı (logaritmik) | `_slog(delta_alt, 500, 10000)` | Yalnızca işaretli logaritma kullanılacak. | **Alt modelin dost bloğuyla aynı formül.** İkinci mavinin irtifasından birinci mavinin irtifası çıkarılır (ft). |
| 3B hız yönü benzerliği | `clip(dot(u_i, u_j), -1, 1)` | Beşinci BB girdisi olarak eklenecek. | Her NED hız vektörü kendi uzunluğuna bölünür (`u = v / norm(v)`). Aynı yönde +1, dik yönlerde 0, zıt yönlerde −1 elde edilir. |

Hız yönü benzerliğinde yalnızca yuvarlama hatalarını sınırlamak için `clip` uygulanır. Ek ölçekleme yapılmaz. Hızlardan birinin büyüklüğü 1e−6 ft/s veya altındaysa bölme yapılmadan 0 yazılır. Köşegen ve maskeli çiftler de 0 kalır.

### Mavi-kırmızı çiftleri (BR)

Her iki ATA da uçağın burun yönü ile o uçaktan karşı uçağa uzanan doğrultu arasındaki açıdır. Açılar radyan cinsindedir. Hassas gösterimlerde alt modeldeki 8° ölçeği kullanılır.

| Girdi | Gösterim | Karar | Açıklama |
| --- | --- | --- | --- |
| Mesafe (doğrusal) | `(d - 75000) / 75000` | Logaritmik mesafeyle birlikte kullanılacak. | **Alt modelin düşman bloğundan alındı.** `d` iki uçak arasındaki 3B mesafedir (ft). 75.000 ft’te çıktı 0, 150.000 ft’te 1 olur. |
| Mesafe (logaritmik) | `_log_distance(d)` | Genel kırpma uygulanacak. | **Alt modelin `_log_distance` dönüşümü.** Kırpma sonrası 200 ft ve altında çıktı −1, 100.000 ft ve üzerinde 1 olur. |
| Mavi ATA (doğrusal) | `ata_b / π` | Korunacak | **Alt modelle aynı formül.** Mavinin kırmızıya göre burun açısı. |
| Mavi ATA (hassas) | `tanh(ata_b / radians(8))` | Eklenecek | **Alt modelle aynı formül.** Mavi ATA’nın küçük açılardaki farklarını belirginleştirir. |
| Kırmızı ATA (doğrusal) | `ata_r / π` | Korunacak | **Commander’a özgü seçim.** Alt model bu kanalda `1 - ata_r / π` kullanır. Commander iki taraf için de ATA’yı korur. |
| Kırmızı ATA (hassas) | `tanh(ata_r / radians(8))` | Eklenecek | **Alt modelle aynı formül.** Kırmızı ATA’nın küçük açılardaki farklarını belirginleştirir. |
| Yaklaşma hızı | `closure / 2200` | Anlık hesap korunacak, genel kırpma uygulanacak. | **Alt modelden yalnızca ölçek alındı.** Alt model ardışık mesafeleri, Commander anlık hız vektörlerini kullanır. |
| İrtifa farkı (logaritmik) | `_slog(delta_alt, 500, 10000)` | Yalnızca işaretli logaritma kullanılacak. | **Alt modelin düşman bloğundaki logaritmik dönüşüm.** Kırmızının irtifasından mavinin irtifası çıkarılır (ft). Kırmızı daha yüksekteyse değer pozitiftir. |
| Mevcut hedefim mi? | `is_current_target` | Korunacak. | Mavi uçak NAV modunda değilse ve gözlem anında bu kırmızıya atanmışsa 1, aksi halde 0. |
| Hedefteki mavi sayısı | `count / 10` | Ölçek 5’ten 10’a çıkarılacak. | Bu kırmızıya atanmış canlı mavilerin sayısı, `is_current_target` sütununun toplamıdır. NAV modundakiler hariçtir. Eğitimde takım başına en fazla 10 uçak olduğu için gösterim `[0, 1]` aralığındadır. |
| Mavinin kırmızıya katkısı | `_kill_ctr[(b, r)] / 5` | BR’de korunacak. | Bu katkı kırmızı uçağın toplam sayacına dahildir. |
| Kırmızının maviye katkısı | `_kill_ctr[(r, b)] / 5` | BR’de korunacak. | Bu katkı mavi uçağın toplam sayacına dahildir. |
| 3B hız yönü benzerliği | `clip(dot(u_b, u_r), -1, 1)` | BR’ye eklenecek. | BB ile aynı normalizasyon ve sıfır hız kuralı uygulanır. Mavi ve kırmızının birim hız vektörleri arasındaki açının kosinüsüdür. Göreli konumun yönünü göstermez. |
| LOS (ileri–geri) | `los_x` | BR’ye eklenecek. | **Alt modelle aynı gösterim.** Mavi uçağın gövde eksenlerinde ileri pozitif, geri negatif. |
| LOS (sağ–sol) | `los_y` | BR’ye eklenecek. | **Alt modelle aynı gösterim.** Mavi uçağın gövde eksenlerinde sağ pozitif, sol negatif. |
| LOS (aşağı–yukarı) | `los_z` | BR’ye eklenecek. | **Alt modelle aynı gösterim.** Mavi uçağın gövde eksenlerinde aşağı pozitif, yukarı negatif. |

LOS, maviden kırmızıya uzanan birim yön vektörüdür. Her bileşen `[-1, 1]` aralığındadır. `log_off_x` ve `log_off_y` eklenmeyecek.

Exp 31’de `shared_damage=True` olduğu için uçak token’ı toplam sayacı, BR girdileri ise her çiftin iki yöndeki bireysel katkılarını gösterecek. Token’daki toplam, ortamın hasar eşiğine bölünecek (Exp 31’de `tracking_steps_to_win = 5`). Görünen alan adım başına katkıyı değiştirir, eşik sabit kalır. Exp 27’de sayaçlar çift bazında bağımsızdır.

### BB ve BR için tam geçmiş (temporal stacking)

**Karar.** Her uçak çifti için tüm özellikler, tokenlarla aynı `[6, 3, 0]` saniye sırasıyla birleştirilecek. Her satır ve sütun üç karede de aynı uçağı temsil edecek. Bir çiftin 6 saniye önceki, 3 saniye önceki ve güncel vektörleri özellik ekseninde art arda yer alacak.

| Blok | Tek karede özellik | Üç karede özellik | Tensör boyutu | Float sayısı |
| --- | ---: | ---: | --- | ---: |
| Uçak tokenları | 23 | 55 | `20 × 55` | 1.100 |
| Mavi-mavi (BB) | 5 | 15 | `10 × 10 × 15` | 1.500 |
| Mavi-kırmızı (BR), NAV sütunu dahil | 16 | 48 | `10 × 11 × 48` | 5.280 |
| Güncel takım maskeleri | — | — | `2 × 10` | 20 |
| **Toplam** | | | | **7.900** |

Her token `16 + 16 + 23 = 55` özellik içeriyor. Takım bilgisi, görev süresi ve önceki NAV komutunun beş parametresi yalnızca güncel karede bulunuyor.

**Geçmiş maskesi.** Token, BB ve BR için geçmiş karelere ayrı bir geçerlilik maskesi eklenmeyecek. Güncel uçak maskeleri (`blue_present` ve `red_alive`) korunacak.

**Eksik geçmiş kareler.** Token, BB ve BR için istenen geçmiş kare henüz yoksa aynı bölümdeki en eski mevcut kare kullanılacak. Örneğin 4. saniyede `[6, 3, 0]` saniyelik gecikmeler için `[t0, t1, t4]` alınacak. 6. saniyeden itibaren üç kare de kendi zamanından gelecek.

## DETR critic girdileri

**Canlı uçak sayıları yalnızca critic’in Value MLP girişine eklenecek.** Mevcut iki maskeli ortalama korunacak. Ortalama tek başına kaç uçağın hesaba katıldığını açıkça göstermediği için iki sayı güncel maskelerden hesaplanıp ortalamaların sonuna eklenecek.

| Girdi | Hesaplama | Boyut |
| --- | --- | ---: |
| Mavi takımın ortalama temsili | `_masked_mean(z_out, blue_present)` | 80 |
| Kırmızı takımın ortalama temsili | `_masked_mean(m_red, red_alive)` | 80 |
| Canlı mavi sayısı | `blue_present.sum(dim=-1, keepdim=True) / 10` | 1 |
| Canlı kırmızı sayısı | `red_alive.sum(dim=-1, keepdim=True) / 10` | 1 |

Value MLP boyutları `162 → 80 → 80 → 1` olacak. Gizli katmanlarda ReLU korunacak. Sayılar tokenlara, çiftlere veya actor girişlerine eklenmeyecek. İlk katmana `2 × 80 = 160` ağırlık eklenecek.

## Exp 31 DETR için boyut ve maliyet karşılaştırması

**Güncel tasarımda** 7.900 float ve `d_model = 80` ile 417.531 parametre öngörülüyor. Aşağıdaki ölçümlerde görev süresi üç karede de yer alıyordu. Önceki NAV komutu ve critic’e eklenen canlı sayıları ölçümlere dahil değildi. Güncel tasarımın süreleri henüz ölçülmedi.

Üç yapılandırmada da embedding boyutu 64, attention başı sayısı 4, encoder katmanı sayısı 2 ve decoder katmanı sayısı 3. Yeni tasarımda pair geçmişinin tek başına etkisini görmek için son iki sütunu karşılaştırıyoruz.

### Gözlem ve parametre sayıları

| Ölçüt | Exp 31 DETR | Yeni tasarım, yalnız token geçmişi | Yeni tasarım, tam geçmiş |
| --- | ---: | ---: | ---: |
| Token boyutu | 14 | 52 | 52 |
| BB boyutu | 4 | 5 | 15 |
| BR boyutu | 10 | 16 | 48 |
| Gözlem başına float | 1.800 | 3.320 | 7.840 |
| Model parametresi | 250.635 | 256.139 | 274.315 |
| Exp 31’e göre parametre artışı | — | %2,20 | %9,45 |

BB ve BR geçmişi, yalnız token geçmişine göre 4.520 float ve 18.176 parametre ekliyor. Gözlem boyutu %136,1, parametre sayısı %7,1 artıyor. Token sayısı ve attention matrislerinin boyutları aynı kalıyor.

### Ham bellek ve depolama gereksinimi

| Veri | Exp 31 DETR | Yalnız token geçmişi | Tam geçmiş |
| --- | ---: | ---: | ---: |
| Tek gözlem | 7,03 KiB | 12,97 KiB | 30,63 KiB |
| Minibatch (4.096 gözlem) | 28,13 MiB | 51,88 MiB | 122,50 MiB |
| Rollout (256 ortam × 64 adım) | 112,50 MiB | 207,50 MiB | 490,00 MiB |
| Model ağırlıkları | 0,96 MiB | 0,98 MiB | 1,05 MiB |

Hesaplar float32 başına 4 bayt üzerinden yapıldı. Sample Factory tamponları, geçmiş durum kayıtları, ara tensörler, gradyanlar, optimizer durumu ve checkpoint dosyasının ek verileri hariçtir.

### Yerel CPU süreleri

| İşlem | Exp 31 DETR | Yalnız token geçmişi | Tam geçmiş |
| --- | ---: | ---: | ---: |
| Tek örnek çıkarım | 5,61 ms | 5,83 ms | 6,75 ms |
| 128 örnek ileri ve geri geçiş | 122,74 ms | 146,50 ms | 148,49 ms |

Yerel PyTorch ölçümünde tek CPU iş parçacığı, sentetik girdiler ve rastgele başlatılmış DETR ağırlıkları kullanıldı. İlk 3 ısınma turundan sonraki 12 turun medyanı raporlandı. Tek örnek çıkarımda her tur 8 çağrının ortalamasıdır.

**Ölçüm sınırı.** Süreler yalnızca ağ işlemlerini kapsıyor. JSBSim, gözlem üretimi, geçmişin hazırlanması, worker iletişimi ve PPO güncellemesinin tamamı ölçülmedi. Son iki sütunda ileri ve geri geçiş medyanları yaklaşık %1,4 farklı olsa da ölçümlerdeki oynaklık bu farktan yüksek. Bu sonuçlardan UHEM’deki toplam eğitim süresi çıkarılamaz.

## Commander karar sıklığı

Commander **1 Hz** hızında karar vermeye devam edecek. Alt modelin her 15 adımında bir yeni komut üretilecek (`decision_steps = 15`).

## Hedef öldüğünde yeniden atama

İki Commander kararı arasında bir mavinin hedefi ölürse, o mavinin son Commander kararındaki logitleri kullanılacak. NAV, ölü kırmızılar ve boş slotlar maskelenecek. En yakın düşmana otomatik geçiş yerine **canlı kırmızılar arasından en yüksek logitli olan** seçilecek.

Yeni hedef de ölürse aynı kural kalan canlı kırmızılara uygulanacak. Canlı kırmızı kalmazsa hedef atanmayacak. Bir sonraki Commander kararında NAV tekrar seçilebilecek.

## NAV aksiyon normalizasyonu ve kırpma

Exp 31’deki yöntem korunacak. Eğitimde Gaussian dağılımdan örneklenen beş NAV parametresinin her biri `[-1, 1]` aralığına kırpılacak (hard clipping). Ardından her değer kendi fiziksel aralığına doğrusal olarak dönüştürülecek.

## NAV hedef mesafesi (`Range`)

Hedef noktasına olan doğrusal mesafe için mevcut 2.000–25.000 ft aralığı **1.000–15.000 ft** olarak değiştirilecek. Bu değer Dubins rotasının uzunluğunu belirtmez.

## NAV açıları

| Parametre | Mevcut aralık | Karar | Anlamı |
| --- | --- | --- | --- |
| Elevation | ±30° | ±30° korunacak. | Hedef noktasının dikey açısı. |
| Delta heading | ±120° | ±180° olacak. | Rota sonundaki hedef yönün başlangıç yönüne göre farkı. |

## NAV hedef irtifası

NAV hedef noktasının alt irtifa sınırı 6.000 ft’ten **2.000 ft**’e indirilecek. Üst sınır **35.000 ft** olarak korunacak. Bu sınırlar yalnızca hedef noktasına uygulanacak.

`goal_alt = clip(current_alt + range * sin(elevation), 2000, 35000)`

## NAV hedef hızı (`V_plan`)

Mutlak hedef hız için **500–1.200 ft/s** aralığı korunacak. **400–1.250 ft/s** aralığı ileride alternatif olarak değerlendirilecek.

## NAV dağılımı ve rota takibi

Aşağıdaki dört konuda Exp 31 DETR davranışı korunacak.

| Konu | Karar |
| --- | --- |
| NAV log std | Beş NAV parametresinin her biri için ayrı, tüm uçaklar arasında paylaşılan bir `log_std` öğrenilecek. Her biri `-0.5` ile başlayacak ve dağılım hesaplanırken `[-2.0, 0.5]` aralığına kırpılacak. |
| Rota yenileme | Art arda NAV seçilse bile her NAV kararında uçağın güncel durumundan yeni bir Dubins rotası oluşturulacak. |
| Lookahead | Kontrolcü rotada **1,5 saniye** ileriye bakacak. Takip mesafesi, uçağın anlık hızı ile 1,5 saniyenin çarpımı olacak. |
| KEEP | Ayrı bir komut sürdürme aksiyonu eklenmeyecek. Aynı hedef tekrar seçilebilecek. |

## Model mimarisi

İlk eğitimde **Exp 31 DETR** (`detr_nav`) korunacak. Model boyutu 80, FFN boyutu 160 olacak. Exp 31’deki 4 attention başlığı korunacak. Başlık başına boyut `80 / 4 = 20` olacak. İki encoder katmanını üç decoder katmanı izleyecek. Her decoder katmanında önce BB özellikleriyle self-attention, ardından BR özellikleriyle kırmızı uçaklara ve NAV seçeneğine cross-attention uygulanacak.
80 yerine 96 da önemli bir fikir olarak kenarıda dursun.

Actor’ın hedef/NAV seçimi ve beş sürekli NAV parametresi için kullandığı çıkışlar korunacak. Token ve çift girişleri yeni gözlem boyutlarına uyarlanacak. Canlı uçak sayıları yalnızca critic’e ekleneceği için Value MLP giriş boyutu 160’tan 162’ye çıkacak.

## İleride denenebilecek mimariler (18.12.2026)

Exp 27 karşılaştırma için referans olarak kalacak. Aşağıdaki seçenekler ileride ayrı deneylerde değerlendirilebilir.

- **Exp 27 — Encoder + decoder (Self → Cross).** İki encoder katmanı tüm tokenları işler, ardından üç decoder katmanının her birinde önce mavi-mavi self-attention, sonra mavi-kırmızı/NAV cross-attention uygulanır.
- **Yalnızca relative encoder.** Çift özellikleri doğrudan encoder’ın self-attention hesabına katılır ve encoder çıktıları decoder olmadan çıkış başlıklarına verilir.
- **Encoder’sız decoder.** Mavi tokenlar doğrudan doğrusal embedding katmanından decoder’a girer, kırmızı ve NAV embeddingleri decoder boyunca sabit kalır.
- **Encoder + decoder (Cross → Self).** Encoder korunur ve her decoder katmanında cross-attention, self-attention’dan önce uygulanır.
- **Encoder + yalnızca cross-attention kullanan decoder.** Encoder korunur, decoder’daki self-attention kaldırılır ve mavi-mavi çift özellikleri bu katmanda artık işlenmez.

## Commander ödülleri

**İlk eğitimde Exp 31 DETR ödül yapısı aynen korunacak.** Takım büyüklüğüne göre normalizasyon yapılmayacak ve ara ödül eklenmeyecek.

| Olay | Ödül |
| --- | ---: |
| Her kırmızı uçak kaybı | +1 |
| Her mavi uçak kaybı | −1 |
| Mavi-mavi çarpışması başına ek ceza | −0,5 |
| Galibiyet | +2 |
| Mağlubiyet | −2 |
| Süre dolduğunda iki takımda da canlı uçak kalması | −1 |
| İki takımın da tamamen yok olması | 0 ek ödül |

### Yavuz’la konuşulacak konu — Seyrek ödül ve geometrik PBRS

Commander saniyede bir karar veriyor. İki ödül arasında çok sayıda karar varsa model, sonuca hangi kararların katkı sağladığını öğrenmekte zorlanabilir. Bu risk henüz ölçülmedi. İlk eğitimde sıfırdan farklı ödüller arasındaki sürelerin dağılımına bakılabilir.

**Deney önerisi.** Mesafe ve iki uçağın burun açılarından geometrik avantaj puanı hesaplanabilir. Açılar radyan, mesafe ft cinsindeyken çift puanı `((ata_red - ata_blue) / π) / (1 + d_ft / 10000)` olur.

5v5’te 25 çiftin tamamı değerlendirilir. Her mavi için en negatif puanın, her kırmızı için en pozitif puanın büyüklüğü risk olarak alınır. Uçağın aleyhine puan yoksa riski sıfırdır. İki takımın canlı uçakları üzerinden ayrı ayrı ortalama alınır.

- `Φ(s) = 0.2 × (ortalama_kırmızı_riski − ortalama_mavi_riski)`
- `F(s, s') = 0.995 × Φ(s') − Φ(s)`

Maç bittiğinde terminal durumun potansiyeli sıfır alınır. Çiftleri birleştirme yöntemi, 10.000 ft mesafe ölçeği ve 0,2 katsayısı Yavuz’la değerlendirilecek. Bu öneri ilk eğitime dahil edilmeyecek.

## Başlangıç formasyonları

Bu dizilimler yalnızca maç başındaki uçak yerleşimini belirler. Mevcut sistemde Commander’a grup kimliği verilmez. Maç sırasında her uçağa bağımsız komut verilebilir. Formasyonu koruma zorunluluğu, ödülü veya bozma cezası yoktur.

Her takım en fazla **7 uçuş grubuna** ayrılabilecek. Tek uçaklı gruplara izin verilecek. Grup başına üst sınır 4’ten **6 uçağa** çıkarılacak.

### Takım büyüklüğüne göre grup sayısı

Standart formasyonlarda her takım için grup sayısı aşağıdaki ağırlıklarla bağımsız çekilecek. Pincer için özel yerleşim kuralları geçerli olacak.

| Uçak sayısı | 1 grup | 2 grup | 3 grup | 4 grup | 5 grup | 6 grup | 7 grup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | %100 | — | — | — | — | — | — |
| 2 | %78 | %22 | — | — | — | — | — |
| 3 | %58 | %33 | %9 | — | — | — | — |
| 4 | %43 | %40 | %13 | %4 | — | — | — |
| 5 | %32 | %41 | %18 | %6 | %3 | — | — |
| 6 | %27 | %36 | %23 | %7 | %5 | %2 | — |
| 7 | — | %43 | %29 | %14 | %7 | %5 | %2 |
| 8 | — | %38 | %29 | %19 | %7 | %5 | %2 |
| 9 | — | %27 | %36 | %19 | %9 | %6 | %3 |
| 10 | — | %22 | %36 | %19 | %11 | %7 | %5 |

Grup sayısı çekildikten sonra daha dengeli bölünmelere daha yüksek olasılık verilecek. Aynı büyüklüklerin farklı sıraları tek seçenek sayılacak. Örneğin `3+2` ile `2+3` aynı bölünmedir.

Her geçerli bölünme için grup büyüklüklerinin popülasyon standart sapması `σ = std(sizes, ddof=0)` hesaplanacak. Ağırlık `w = exp(-β × σ)`, koşullu seçim olasılığı `P = w / sum(w)` olacak. Toplam yalnızca aynı uçak ve grup sayısındaki geçerli bölünmeleri kapsar. Denge katsayısı `β = 0.4` olarak kullanılacak. Tek seçenek varsa olasılığı %100’dür. Seçimden sonra grup sırası ve uçakların gruplara dağılımı rastgele belirlenecek.

### Grup içi dizilimler

Her uçuş grubu için önce büyüklüğüne uygun dizilim türlerinden biri eşit olasılıkla seçilecek. Seçilen türün iki varyantı varsa ikinci çekilişte her birine %50 olasılık verilecek.

| Grup büyüklüğü | İlk çekilişteki dizilim türleri | Tür başına olasılık |
| --- | --- | ---: |
| 1 | Single | %100 |
| 2 | Combat Spread, Echelon | 1/2 |
| 3 | Line Abreast, V, Echelon | 1/3 |
| 4 | Wall, Box, Offset Box, Echelon | 1/4 |
| 5 | Wall, V, 3+2, Diamond + merkez, Echelon | 1/5 |
| 6 | Wall, V, Box, Offset Box, Triangle, Echelon | 1/6 |

| Tür | Birinci varyant (%50) | İkinci varyant (%50) |
| --- | --- | --- |
| V | V | Ters V |
| Echelon | Left | Right |
| 3+2 | 3+2 | 2+3 |
| Triangle | Triangle | Ters Triangle |
| Box (yalnızca 6 uçakta) | 3×2 | 2×3 |
| Offset Box (4 ve 6 uçakta) | Arka sıra yarım aralık sola kaydırılır | Arka sıra yarım aralık sağa kaydırılır |

- **Echelon** 2–6 uçaklı gruplarda kullanılacak. Uçuş yönüne göre sıra, en öndeki uçaktan başlayarak sola (Left) veya sağa (Right) doğru geriye uzanacak.
- **V ve ters V** dizilimlerinde merkezdeki uçak veya uçak çifti V’de geride, ters V’de önde olacak.
- **5 uçaklı grupta** 3+2 ve 2+3, önden arkaya sıra başına uçak sayısını gösterir. Arka sıradaki uçaklar ön sıraya göre yarım aralık yana kaydırılacak. Diamond + merkez diziliminde dört uçak eşkenar dörtgenin köşelerinde, beşinci uçak merkezde olacak.
- **6 uçaklı grupta** Box 3×2 üçer uçaklı iki sıra, Box 2×3 ikişer uçaklı üç sıra olacak. Offset Box, 3×2 diziliminin arka sırası yarım aralık yana kaydırılarak oluşturulacak. Triangle önden arkaya 1+2+3, ters Triangle 3+2+1 şeklinde olacak.

Tablodaki sıralar tek bir uçuş grubuna aittir. Örneğin altı uçaklı bir Box 3×2, üçer uçaklı iki ayrı grubun oluşturduğu `3+3` takım bölünmesinden farklıdır.

### Commander başlangıç türleri ve geometri seçimi

İlk çekiliş her maçın başlangıç türünü belirleyecek.

| Başlangıç türü | Exp 31 DETR | Yeni Commander |
| --- | ---: | ---: |
| Formation | %40 | %50 |
| Pairs | %30 | %10 |
| Energy | %20 | %25 |
| Pincer | %10 | %15 |

İkinci çekilişte Formation için takım düzeyinde, Pairs için her çiftte ayrı geometri seçilecek. **Energy içinde Pincer da seçilebilecek.** Bu durumda Commander’ın grup tabanlı Pincer yerleşimi oluşturulacak ve ardından Energy kuralıyla seçilen takıma irtifa, hız veya her iki avantaj birden verilecek. Bu maçlar ilk çekilişteki %25 Energy payına dahildir. Doğrudan seçilen %15 Pincer için ayrıca Energy çekilişi yapılmayacak.

İkinci çekilişte her sütun kendi içinde %100’e tamamlanır. Pairs sütunundaki oranlar çift başına geçerlidir.

| Geometri | Exp 31 referansı | Formation | Pairs | Energy |
| --- | ---: | ---: | ---: | ---: |
| Random | %35 | %15 | %25 | %10 |
| Offensive | %15 | %20 | %25 | %20 |
| Neutral | %25 | %40 | %25 | %30 |
| Defensive | %25 | %25 | %25 | %20 |
| Pincer | — | — | — | %20 |

Pincer uygulanabildiğinde toplam teorik payı **%20** olur. Doğrudan Pincer %15, Energy içinden Pincer ise %25 × %20 = %5 katkı sağlar. 1v1’de doğrudan Pincer çekilirse Pairs uygulanacak. Energy içinden 1v1’de Pincer çekilirse uygulanacak alternatif henüz belirlenmedi.

### Exp 28’den korunan başlangıç geometrisi

| Ayar | Korunacak değer |
| --- | --- |
| Offensive / Defensive | Çiftte iki uçak, formasyonda iki takım merkezi arasında 7.000–20.000 ft |
| Neutral | Çiftte 10.000–20.000 ft korunacak. Commander’da Formation ve Energy için aşağıdaki ön hat kuralı uygulanacak. |
| Random çift | 5.000–30.000 ft, rastgele yön |
| Pincer | Alt modeldeki açısal yerleşim kuralları korunacak. Commander için aşağıdaki grup yerleşimi ve daha uzun başlangıç mesafesi kullanılacak. |
| Offensive / Defensive konum açısı | Tam ön veya arka doğrultudan ±30° sapma |
| Düzenli formasyonda heading | Takım başına ±20°, ayrıca uçak başına ±3° |
| Düzenli formasyonda irtifa ve hız | Takım başına ±%25, ayrıca uçak başına ±%3. Energy başlangıcında takım başına sapma yerine seçilen tarafa enerji avantajı uygulanır. |
| Pairs, Pincer ve formasyonsuz Random | Uçak başına heading ±20°, irtifa ve hız ±%25 |

### Commander Pincer başlangıcı

Bir uçuş grubu ortada, karşı takımdan iki veya üç uçuş grubu kıskaçta olacak. Alt modeldeki açı kuralları, merkez grubun uçuş yönü ve grup merkezlerinin konumları üzerinden uygulanacak. Alt modelin tek uçaklar için kullandığı 7.000–20.000 ft aralığı değişmeyecek.

Commander’da ortadaki grubun merkezi ile her bir kıskaç grubunun merkezi arasındaki başlangıç mesafesi **10.000–25.000 ft** olacak.

Her iki takımda da Pincer grupları dışında kalan uçaklar, Pairs eşleştirmesi yapılmadan tek tek Random başlangıç düzeniyle yerleştirilecek. Her uçağın konumu ve yönü rastgele seçilecek. Pincer gruplarındaki uçaklar dahil tüm uçaklar arasında en az **1.500 ft** yatay ayrım korunacak.

### Gruplar arası dizilimler

Her takımda grup içi uçak dizilimleri ile grup merkezlerinin birbirine göre yerleşimi ayrı seçilecek. Tek grup varsa gruplar arası dizilim seçilmeyecek. Pincer başlangıcında özel kıskaç kuralları geçerli olacak.

| Dizilim | Grup sayısı | Grup merkezlerinin yerleşimi |
| --- | --- | --- |
| Abreast | 2–7 | Yan yana, aynı hizada. |
| Trail | 2–7 | Uçuş doğrultusunda arka arkaya. |
| Staggered | 2–7 | Yan yana, her grup farklı miktarda geriye kaydırılmış. |
| V | 3–7 | Ortadaki grup veya grup çifti geride, dış gruplar önde. |
| Ters V | 3–7 | Ortadaki grup veya grup çifti önde, dış gruplar geride. |
| Echelon Left | 2–7 | En öndeki gruptan sola ve geriye doğru çapraz sıra. |
| Echelon Right | 2–7 | En öndeki gruptan sağa ve geriye doğru çapraz sıra. |
| Box | 4 veya 6 | Dört grup için 2×2, altı grup için 3×2 veya 2×3 dikdörtgen düzen. |
| Random | 2–7 | Grup merkezleri rastgele yerleştirilirken her grubun kendi iç dizilimi korunacak. |

İlk üç dizilim korunacak, diğer altısı eklenecek. Her takım için grup sayısına uygun dizilimler arasından **eşit olasılıkla** seçim yapılacak. Mavi ve kırmızı takımın seçimleri birbirinden bağımsız olacak. Altı grup için Box tek seçenek sayılacak.

| Grup sayısı | Geçerli dizilim sayısı | Her bir dizilimin seçilme olasılığı |
| --- | ---: | ---: |
| 2 | 6 | 1/6 (≈ %16,67) |
| 3, 5 veya 7 | 8 | 1/8 (%12,5) |
| 4 veya 6 | 9 | 1/9 (≈ %11,11) |

Buradaki Random yalnızca grup merkezlerini etkiler. Başlangıç geometrisi olarak seçilen formasyonsuz Random’da ise uçaklar tek tek yerleştirilir.

### Commander başlangıç mesafeleri

**Neutral başlangıcında** Formation veya Energy seçildiyse iki takımın ön hatları arasında **10.000–40.000 ft** bırakılacak. Grup dizilimleri ve yön sapmaları uygulandıktan sonra tüm uçakların yatay konumları iki takım merkezini birleştiren eksene izdüşürülecek. Her takımın karşı tarafa en ileri uzanan uçağı o takımın ön hattını belirleyecek. Takımlar kendi iç düzenleri korunarak bu eksen boyunca yerleştirilecek. Pairs mesafeleri değişmeyecek.

| Ayar | Karar |
| --- | --- |
| Minimum yatay ayrım | Başlangıçta herhangi iki uçak arasında **1.500 ft** alt sınırı uygulanacak. Bu sınır takım büyüklüğüne göre artırılmayacak. |
| Grup içi yatay aralık | Aynı uçuş grubundaki yan yana komşu uçaklar için aralık **2.000–6.000 ft** arasından seçilecek. |
| Grup içi sıra derinliği | Tüm çok sıralı dizilimlerde ardışık iki sıra arasındaki ileri-geri mesafe, yatay aralıktan bağımsız olarak **3.000–9.000 ft** arasından seçilecek. |
| Gruplar arası temel mesafe | Komşu uçuş gruplarının merkezleri arasındaki temel aralık **8.000–30.000 ft** arasından seçilecek. |
| Staggered geri kayması | Her uçuş grubu için geri kayma mesafesi **0–20.000 ft** aralığından bağımsız ve eşit olasılıkla seçilecek. |
