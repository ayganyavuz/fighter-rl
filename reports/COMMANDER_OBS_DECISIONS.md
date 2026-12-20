eski tokenları da verme olayı.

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
| Takıma göre enerji | `(E - E_blue_mean) / 20000` | kaldırılacak. | **Alt modelden yalnızca ölçek alındı.** Alt model hedefin enerjisini, Commander ise canlı mavilerin ortalama enerjisini referans alır. |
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
| LOS (ileri–geri) | `los_x` | BB’ye eklenecek. | **Alt model ve BR ile aynı gösterim.** İlk mavinin gövde ekseninde ikinci mavi için ileri pozitif, geri negatif. |
| LOS (sağ–sol) | `los_y` | BB’ye eklenecek. | **Alt model ve BR ile aynı gösterim.** Sağ pozitif, sol negatif. |
| LOS (aşağı–yukarı) | `los_z` | BB’ye eklenecek. | **Alt model ve BR ile aynı gösterim.** Aşağı pozitif, yukarı negatif. |

Her karede `BB[i,j]` için i’den j’ye 3B birim görüş vektörü o karedeki i uçağının gövde eksenlerine dönüştürülür. Üç bileşen de [−1, 1] aralığındadır. Köşegende, maskeli çiftlerde ve mesafe 1e−6 ft veya altındaysa üçü de sıfırdır.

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
| Uçak tokenları | 22 | 52 | `20 × 52` | 1.040 |
| Mavi-mavi (BB) | 8 | 24 | `10 × 10 × 24` | 2.400 |
| Mavi-kırmızı (BR), NAV sütunu dahil | 16 | 48 | `10 × 11 × 48` | 5.280 |
| Güncel takım maskeleri | — | — | `2 × 10` | 20 |
| **Toplam** | | | | **8.740** |

Her token `15 + 15 + 22 = 52` özellik içeriyor. Takım bilgisi, görev süresi ve önceki NAV komutunun beş parametresi yalnızca güncel karede bulunuyor.

**Geçmiş maskesi.** Token, BB ve BR için geçmiş karelere ayrı bir geçerlilik maskesi eklenmeyecek. Güncel uçak maskeleri (`blue_present` ve `red_alive`) korunacak.

**Eksik geçmiş kareler.** Token, BB ve BR için istenen geçmiş kare henüz yoksa aynı bölümdeki en eski mevcut kare kullanılacak. Örneğin 4. saniyede `[6, 3, 0]` saniyelik gecikmeler için `[t0, t1, t4]` alınacak. 6. saniyeden itibaren üç kare de kendi zamanından gelecek.

## DETR critic girdileri

**Canlı uçak sayıları yalnızca critic’in Value MLP girişine eklenecek.** Mevcut iki maskeli ortalama korunacak. Ortalama tek başına kaç uçağın hesaba katıldığını açıkça göstermediği için iki sayı güncel maskelerden hesaplanıp ortalamaların sonuna eklenecek.

| Girdi | Hesaplama | Boyut |
| --- | --- | ---: |
| Mavi takımın ortalama temsili | `_masked_mean(z_out, blue_present)` | 128 |
| Kırmızı takımın ortalama temsili | `_masked_mean(m_red, red_alive)` | 128 |
| Canlı mavi sayısı | `blue_present.sum(dim=-1, keepdim=True) / 10` | 1 |
| Canlı kırmızı sayısı | `red_alive.sum(dim=-1, keepdim=True) / 10` | 1 |

Value MLP boyutları `258 → 128 → 128 → 1` olacak. Gizli katmanlarda ReLU korunacak. Sayılar tokenlara, çiftlere veya actor girişlerine eklenmeyecek. İlk katmana `2 × 128 = 256` ağırlık eklenecek.

## Exp 31 DETR için boyut ve maliyet karşılaştırması

**Güncel tasarımda** 8.740 float, `d_model = 128` ve `n_heads = 8` ile 1.030.923 parametre öngörülüyor. BB’ye LOS eklenmesi 900 float ve üç decoder katmanındaki K/V izdüşümlerine toplam `9 × 128 × 2 × 3 = 6.912` parametre ekliyor. Aşağıdaki eski ölçümlerde görev süresi üç karede de yer alıyordu. BB LOS, önceki NAV komutu ve critic’e eklenen canlı sayıları ölçümlere dahil değildi. Güncel tasarımın süreleri henüz ölçülmedi.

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

Angajmanda ana hedef ayrı aksiyon olarak gönderilir. NAV, ölü uçaklar ve boş slotlar hariç en yüksek logitli **ilk 5 rakip** sıralanır. Ana hedef ilk beşteyse listede kalır. Kullanılmayan beş NAV alanının her birinde bir rakibin sıfır tabanlı slotu `slot / 10` olarak taşınır. Eksik alanlar `−1` olur. NAV modunda beş alan da uçuş komutuna ayrılır.

Ana hedef ölürse listedeki ilk canlı rakibe geçilir. Listede canlı rakip kalmazsa en yakın canlı rakip seçilir. Hiç rakip kalmazsa hedef atanmaz. Bir sonraki Commander kararında liste yenilenir ve NAV tekrar seçilebilir.

## NAV aksiyon normalizasyonu ve kırpma

Exp 31’deki yöntem korunacak. Eğitimde Gaussian dağılımdan örneklenen beş NAV parametresinin her biri `[-1, 1]` aralığına kırpılacak (hard clipping). Ardından her değer kendi fiziksel aralığına doğrusal olarak dönüştürülecek.

Her açı için kendi kırpılmış girdisi `x` kullanılacak. Azimuth ve delta heading için `180° × x`, elevation için `30° × x` uygulanacak. Kübik dönüşüm kullanılmayacak.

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

Exp 31 DETR’ye göre NAV `log_std` alt sınırı −2’den −3’e indirilecek. Diğer NAV dağılımı ve rota takibi ayarları korunacak.

| Konu | Karar |
| --- | --- |
| NAV log std | Beş NAV parametresinin her biri için ayrı, tüm uçaklar arasında paylaşılan bir `log_std` öğrenilecek. Her biri `-0.5` ile başlayacak ve dağılım hesaplanırken `[-3.0, 0.5]` aralığına kırpılacak. |
| Rota yenileme | Art arda NAV seçilse bile her NAV kararında uçağın güncel durumundan yeni bir Dubins rotası oluşturulacak. |
| Lookahead | Kontrolcü rotada **1,5 saniye** ileriye bakacak. Takip mesafesi, uçağın anlık hızı ile 1,5 saniyenin çarpımı olacak. |
| KEEP | Ayrı bir komut sürdürme aksiyonu eklenmeyecek. Aynı hedef tekrar seçilebilecek. |

### Kumanda yumuşatması

Mavi ve kırmızı takımda aynı kural uygulanacak. NAV sırasında **α = 1.00** olacak. NAV kontrolcüsünün ürettiği kumanda komutları ek yumuşatma olmadan doğrudan simülatöre iletilecek. Alt model kontrolünde **α = 0.25** korunacak.

Exp 31 kodunda iki modda da α = 0.25 kullanılıyor. Yeni karar kodlama aşamasında uygulanacak.

## Model mimarisi

İlk eğitimde **Exp 31 DETR** (`detr_nav`) korunacak. Model boyutu `d_model = 128`, attention başlığı sayısı `n_heads = 8` ve FFN boyutu 256 olacak. Başlık başına boyut Exp 31’deki gibi `128 / 8 = 16` olacak. İki encoder katmanını üç decoder katmanı izleyecek. Her decoder katmanında önce BB özellikleriyle self-attention, ardından BR özellikleriyle kırmızı uçaklara ve NAV seçeneğine cross-attention uygulanacak.
`d_model = 96` ileride karşılaştırma için alternatif olarak değerlendirilebilir.

Actor’ın hedef/NAV seçimi ve beş sürekli NAV parametresi için kullandığı çıkışlar korunacak. Token ve çift girişleri yeni gözlem boyutlarına uyarlanacak. Canlı uçak sayıları yalnızca critic’e ekleneceği için Value MLP giriş boyutu 256’dan 258’e çıkacak.

## İleride denenebilecek mimariler (18.12.2026)

Exp 27 karşılaştırma için referans olarak kalacak. Aşağıdaki seçenekler ileride ayrı deneylerde değerlendirilebilir.

- **Exp 27 — Encoder + decoder (Self → Cross).** İki encoder katmanı tüm tokenları işler, ardından üç decoder katmanının her birinde önce mavi-mavi self-attention, sonra mavi-kırmızı/NAV cross-attention uygulanır.
- **Yalnızca relative encoder.** Çift özellikleri doğrudan encoder’ın self-attention hesabına katılır ve encoder çıktıları decoder olmadan çıkış başlıklarına verilir.
- **Encoder’sız decoder.** Mavi tokenlar doğrudan doğrusal embedding katmanından decoder’a girer, kırmızı ve NAV embeddingleri decoder boyunca sabit kalır.
- **Encoder + decoder (Cross → Self).** Encoder korunur ve her decoder katmanında cross-attention, self-attention’dan önce uygulanır.
- **Encoder + yalnızca cross-attention kullanan decoder.** Encoder korunur, decoder’daki self-attention kaldırılır ve mavi-mavi çift özellikleri bu katmanda artık işlenmez.

## Commander ödülleri

**İlk eğitimde formasyon ödülü açık olacak.** Exp 32’de mavi uçak başına kayıp cezası −1’den −1,1’e çıkarıldı. Diğer temel ödüller Exp 31 DETR ile aynı kaldı. Temel ödüller takım büyüklüğüne göre normalize edilmiyor.

| Olay | Ödül |
| --- | ---: |
| Her kırmızı uçak kaybı | +1 |
| Her mavi uçak kaybı | −1,1 |
| Mavi-mavi çarpışması başına ek ceza | −0,5 |
| Galibiyet | +2 |
| Mağlubiyet | −2 |
| Süre dolduğunda iki takımda da canlı uçak kalması | −1 |
| İki takımın da tamamen yok olması | 0 ek ödül |

### Exp 32 oran bazlı zaman ödülü

Her karar başında canlı uçak sayılarıyla `R = (mavi − kırmızı) / max(mavi, kırmızı)` hesaplanır. 1v2 ve 2v3 dahil tüm eşleşmeler aynı kurala tabidir. Karar başında bir takımda canlı uçak yoksa zaman ödülü sıfırdır. Saniyelik ödül, o kararda geçen simülasyon süresiyle çarpılır. Maç toplamı `cmd/time_penalty` olarak kaydedilir. Timeout cezası ayrıca uygulanır.

| Mavi takımın göreli üstünlüğü (R) | Saniyelik ödül |
| --- | ---: |
| R ≥ %60 | −0,004 |
| %40 ≤ R < %60 | −0,003 |
| %20 ≤ R < %40 | −0,002 |
| %10 ≤ R < %20 | −0,001 |
| 0 ≤ R < %10 | −0,0005 |
| −%20 < R < 0 | −0,00025 |
| −%40 < R ≤ −%20 | 0 |
| R ≤ −%40 | +0,0005 |

### Yavuz’la konuşulacak konu — Seyrek ödül ve geometrik PBRS

Commander saniyede bir karar veriyor. İki ödül arasında çok sayıda karar varsa model, sonuca hangi kararların katkı sağladığını öğrenmekte zorlanabilir. Bu risk henüz ölçülmedi. İlk eğitimde sıfırdan farklı ödüller arasındaki sürelerin dağılımına bakılabilir.

**Deney önerisi.** Mesafe ve iki uçağın burun açılarından geometrik avantaj puanı hesaplanabilir. Açılar radyan, mesafe ft cinsindeyken çift puanı `((ata_red - ata_blue) / π) / (1 + d_ft / 10000)` olur.

5v5’te 25 çiftin tamamı değerlendirilir. Her mavi için en negatif puanın, her kırmızı için en pozitif puanın büyüklüğü risk olarak alınır. Uçağın aleyhine puan yoksa riski sıfırdır. İki takımın canlı uçakları üzerinden ayrı ayrı ortalama alınır.

- `Φ(s) = 0.2 × (ortalama_kırmızı_riski − ortalama_mavi_riski)`
- `F(s, s') = 0.995 × Φ(s') − Φ(s)`

Maç bittiğinde terminal durumun potansiyeli sıfır alınır. Çiftleri birleştirme yöntemi, 10.000 ft mesafe ölçeği ve 0,2 katsayısı Yavuz’la değerlendirilecek. Bu öneri ilk eğitime dahil edilmeyecek.

### Oyun içi formasyon ödülü

**Skor farkı, mesafe ve süre ağırlıkları.** Her Commander kararında takımın formasyon skoru Q ∈ [0, 1] için aşağıdaki katkı bir kez uygulanacak. Grup dışındaki uçaklar sıfır katkıyla takım ortalamasına dahil edilecek. Her grubun puanı üye sayısıyla ağırlıklandırılacak.

**Takım puanı.** Payda maç başındaki dost uçak sayısı `N_initial` olacak ve uçak kayıplarında değişmeyecek. Geçerli grup yoksa takım puanı sıfırdır.

`Q_t = Σ_g (|g| × Q_grup(g)) / N_initial`

- `w_mesafe = clip((d_t - 20000) / 10000, 0, 1)`
- `w_süre = clip((40 - t) / 20, 0, 1)`
- `r_formation = 0.30 × min(w_mesafe, w_süre) × (Q_t - Q_prev)`

**Grup üyeliği değiştiğinde** yeni gruplarla hesaplanan ham takım skoru doğrudan önceki kararın takım skoruyla karşılaştırılacak. Katılma, ayrılma, birleşme veya bölünme sırasında oluşan puan farkı korunacak. Skor yumuşatılmayacak ve önceki skor sıfırlanmayacak.

Maç başından itibaren geçen süre t saniyedir. Süre ağırlığı ilk 20 saniye boyunca 1 olacak, 20–40 saniye arasında doğrusal azalacak ve 40. saniyeden itibaren sıfır kalacak. Mesafe ağırlığı 30.000 ft ve üzerinde 1, 25.000 ft’te 0,5, 20.000 ft ve altında sıfır olacak. İki ağırlığın küçüğü hem ödül hem ceza için uygulanacak. Skor değişmezse katkı sıfır. Bu doğrudan skor farkıdır, PBRS garantisi yoktur.

**Ödül mesafesi (B) — takım genelinde tarihsel minimum.** `d_t`, maç başından o ana kadar canlı mavi-kırmızı çiftler arasında görülen en küçük yatay mesafe (ft) olacak. Tüm gruplar aynı mesafe ağırlığını kullanacak. Uçaklar uzaklaşsa, grup değiştirse veya kaybedilse bile bu değer artmayacak. Herhangi bir çiftin mesafesi 20.000 ft veya altına indiğinde formasyon ödülü tüm takım için maç sonuna kadar kapanacak. Kapanışta ek ceza uygulanmayacak. 20.000–30.000 ft arasında başlayan maçlarda kısmi ağırlıkla başlanacak.

**İlk dost uçak kaybı.** Formasyon ödülü, ödülü hesaplanan takımın kendi ilk uçak kaybıyla maç sonuna kadar kapanacak. Kaybın gerçekleştiği karar adımında formasyon katkısı sıfır olacak. Rakip uçak kaybı tek başına pencereyi kapatmayacak. Süre ve mesafe kuralları ile temel kayıp, çarpışma ve maç sonucu ödülleri değişmeyecek.

İki ardışık karar şartı nedeniyle ilk gözlemde bağlantılar henüz doğrulanmamış olabilir. İlk iki gözlemden doğrulanan gruplarla başlangıç geometrisinin gerçek skoru hesaplanıp referans alınacak. Başlangıçta ödül verilmeyecek. Sonraki kararlarda skor artarsa ödül, düşerse ceza verilecek. Aynı ağırlıkta eski skora dönüş, iskontosuz olarak önceki cezayı karşılar. Ağırlık düşmüşse geri kazanım da azalır.

**Tasarım yönü.** Mevcut NAV ve angajman aksiyonları korunacak. Başlangıçta uzaktan düzenli yaklaşmayı teşvik etmek için küçük bir yardımcı ödül tasarlanacak. Oyun içi düzenin ölçümü için sabit formasyon şablonları kullanılmayacak. Başlangıç senaryolarının dizilimleri değişmeyecek.

Yalnızca **3–10 uçaklı** gruplar puan alabilecek. Tek uçaklar ve ikililer serbest olacak, formasyon puanına katkıları sıfır olacak. Oyun içi gruplar başlangıç gruplarından bağımsız belirlenecek. Başlangıçtaki 6 uçak sınırı oyun içi puanlamaya uygulanmayacak.

**Simetri toleransı** değerlendirilen grubun uçak sayısına göre seçilecek. Yalnızca grubun güncel ortalama yatay hareket yönü 0° kabul edilecek. Grubun kuruluş yönü saklanmayacak ve ek aday eksen olarak kullanılmayacak. Sınırlar dahil 5° adımlarla her aday eksende geometrik puan hesaplanacak ve en yüksek puan kullanılacak.

| Gruptaki uçak sayısı | Tolerans | Denenen açılar |
| --- | --- | --- |
| 3 | ±5° | −5°, 0°, +5° |
| 4 | ±10° | −10°, −5°, 0°, +5°, +10° |
| 5–10 | ±15° | −15°, −10°, −5°, 0°, +5°, +10°, +15° |

**Aynı sıra ve sütun eşiği.** Grubun ortalama yatay en yakın komşu mesafesi `m` (ft) için `eşik = min(0.20 × m, 1000 ft)` kullanılacak. Her aday eksende ileri ve yan izdüşümler ayrı ayrı küçükten büyüğe sıralanacak. Son seviyenin ilk noktasına uzaklık eşiği aşarsa yeni seviye açılacak. Eşitlikte aynı seviyede kalınacak. Her seviyenin konumu üyelerinin izdüşüm ortalaması olacak.

**Aralık tutarlılığı.** Her aday eksende yan ve ileri yöndeki ardışık seviye aralıklarının değişim katsayıları ayrı hesaplanacak. Her katsayı, aralıkların popülasyon standart sapmasının ortalamasına oranıdır. İki aralıktan az veri bulunan eksenin hatası sıfır alınacak. Hatalar karesel ortalamayla birleştirilecek.

`C = sqrt((C_yan² + C_ileri²) / 2)`

**Geometrik puan.** Simetri hatası E için tolerans 0,25, aralık hatası C için tolerans 0,30 olacak. E, üç simetri dönüşümündeki en düşük bire bir eşleme RMSE’sinin grubun ortalama en yakın komşu mesafesine oranıdır. Her aday eksende iki hata aynı eksen üzerinden hesaplanacak.

`Q_geometri = exp(-((E / 0.25)² + (C / 0.30)²))`

**Dinamik gruplamada bağlantı eşikleri.** Yeni bir dost uçak bağlantısı için aynı uçak çiftinin dört kurma koşulunu **iki ardışık Commander kararında** birlikte sağlaması gerekir. Bağlantı ikinci kararda kurulur. 1 Hz’de iki gözlem arasında bir saniye vardır. Beklerken tek bir kurma koşulu bile sağlanmazsa çiftin sayacı sıfırlanır.

Kurulmuş bağlantı, koparma sınırlarından herhangi biri aşıldığı ilk kararda kopar. Ara bölgede mevcut bağlantı korunur. Kopma sonrası yeniden bağlanmak için iki ardışık karar gerekir. Bölüm başında tüm bağlantılar ve sayaçlar, uçak kaybında ise o uçağa ait bağlantılar ve sayaçlar temizlenir.

| Koşul | Bağlantı kurma | Bağlantı koparma |
| --- | ---: | ---: |
| Yatay mesafe | ≤ 8.000 ft | > 10.000 ft |
| Mutlak irtifa farkı | ≤ 2.000 ft | > 3.000 ft |
| Heading farkı | ≤ 30° | > 40° |
| Mutlak gerçek hava hızı (TAS) farkı | ≤ 125 kt | > 160 kt |

**Kalıcı köprüler.** İlk sürümde her bağlı bileşen tek grup sayılacak. İki alt grubu birbirine bağlayan uçak için özel bir bağlantı kesme veya grubu bölme kuralı uygulanmayacak. Kalıcı köprülerin etkisi ileride değerlendirilecek.

Heading farkı iki yön arasındaki en küçük mutlak açı olarak hesaplanır. Örneğin 350° ile 10° arasındaki fark 20° olur.

Amaç daha kompakt grupları teşvik etmek. Geniş başlayan bir formasyon ilk anda ayrı gruplar olarak algılanabilir. Başlangıç yerleşimi için belirlenen aralıklar korunacak.

**Hareket uyumu.** Her geçerli grupta heading ve gerçek hava hızı (TAS) eşit ağırlıkla puanlanacak. Heading için grubun dairesel ortalamasından en kısa açısal sapmaların RMS değeri (derece), TAS için grup içi popülasyon standart sapması (kt) kullanılacak.

- `Q_heading = exp(-(σ_heading / 20°)²)`
- `Q_speed = exp(-(σ_TAS / 75 kt)²)`
- `Q_motion = 0.5 × Q_heading + 0.5 × Q_speed`

**Nihai grup puanı** %80 geometrik düzen ve %20 hareket uyumundan oluşacak. Ayrı bir zamansal kararlılık puanı eklenmeyecek. Bağlantıların iki ardışık kararda doğrulanması ve takım skorunun önceki karara göre farkıyla ödül hesaplanması korunacak.

`Q_grup = 0.80 × Q_geometri + 0.20 × Q_motion`

Geometrik ölçüm deneyleri [araştırma notunun 9. ve 10. bölümlerinde](COMMANDER_FORMATION_RESEARCH.md#9-şablonsuz-düzen-ölçümü) yer alıyor.

## Başlangıç formasyonları

Bu dizilimler yalnızca maç başındaki uçak yerleşimini belirler. Commander’a başlangıç grup kimliği verilmez. Maç sırasında her uçağa bağımsız komut verilebilir. Başlangıç dizilimini aynen koruma zorunluluğu veya bozma cezası yoktur. Formasyon ödülü oyun içinde oluşan düzen üzerinden hesaplanacak.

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

Pincer uygulanabildiğinde toplam teorik payı **%20** olur. Doğrudan Pincer %15, Energy içinden Pincer ise %25 × %20 = %5 katkı sağlar.

**1v1 istisnası.** Hem ilk çekilişte hem de Energy’nin geometri çekilişinde Pincer seçimden önce maskelenecek. Diğer seçeneklerin ağırlıkları kendi toplamlarına bölünecek. Formation ve Pairs içindeki geometri dağılımları değişmeyecek.

| 1v1 çekilişi | Maskeleme sonrası olasılıklar |
| --- | --- |
| Başlangıç türü | Formation 50/85 (≈ %58,82), Pairs 10/85 (≈ %11,76), Energy 25/85 (≈ %29,41) |
| Energy geometrisi | Random %12,5, Offensive %25, Neutral %37,5, Defensive %25 |

### Normal ve uzak başlangıç seçimi

Başlangıç türü ve geometri ağırlıkları korunacak. Mesafe seçimi maç başına bir kez yapılacak. Aşağıdaki olasılıklar ilgili satır seçildiğinde geçerlidir. Mesafeler ft cinsindendir.

| Geometri veya tür | Normal mesafe | Uzak mesafe | Normal | Uzak |
| --- | --- | --- | ---: | ---: |
| Neutral | 10.000–40.000 | 40.000–80.000 | %70 | %30 |
| Offensive | 7.000–20.000 | 20.000–40.000 | %90 | %10 |
| Defensive | 7.000–20.000 | 20.000–40.000 | %90 | %10 |
| Pincer | 10.000–25.000 | 25.000–45.000 | %90 | %10 |
| Random | Mevcut yerleşim | 25.000–45.000 | %90 | %10 |
| Pairs | Mevcut çift mesafeleri | 30.000–50.000 | %90 | %10 |

Neutral, Offensive, Defensive ve Random satırları Formation ve Energy içindir. Pincer satırı hem doğrudan hem Energy içinden seçilen Pincer için geçerlidir. Pairs ayrı bir başlangıç türüdür. Pairs için maç düzeyinde tek uzaklık çekilişi varsayılıyor. Her çiftin geometrisi yine ayrı seçilir, çift başına ikinci bir uzaklık çekilişi yapılmaz. Pincer’ın geçerli olduğu maçlarda toplam uzak başlangıç olasılığı %15,5’tir.

Aşağıdaki mesafe aralıkları normal başlangıçlara aittir. Uzak başlangıçta yukarıdaki aralıklardan eşit olasılık yoğunluğuyla yatay mesafe çekilecek. Formation ve Energy için mevcut ön ve arka hat kuralları korunacak. Diğer üç durumda ölçüm şöyle yapılacak.

- **Uzak Pincer.** Merkez grubun merkezi ile her kıskaç grubunun merkezi arasındaki mesafe ayrı çekilecek. Açılar ve kalan uçakların Random yerleşimi korunacak.
- **Uzak Random.** En yakın mavi-kırmızı çift esas alınacak. Her takımın kendi içindeki rastgele yerleşimi ve uçuş yönleri korunarak takımlar rastgele bir yatay eksen boyunca birbirinden uzaklaştırılacak. Başlangıçtaki en yakın mesafe çekilen değeri aşıyorsa yerleşim yeniden örneklenecek.
- **Uzak Pairs.** Maç düzeyindeki uzaklık seçimi tüm eşleşmelere uygulanacak. Her eşleşmenin mesafesi ayrı çekilecek, yön geometrisi korunacak. Başka eşleşmelerdeki uçaklar birbirine daha yakın olabilir. Pairs ve Pincer için en yakın karşı takım mesafesi ayrıca raporlanacak.

### Exp 28’den korunan başlangıç geometrisi

| Ayar | Korunacak değer |
| --- | --- |
| Offensive / Defensive | Pairs için iki uçak arasında, Formation ve Energy için arkadaki takımın ön hattı ile öndeki takımın arka hattı arasında 7.000–20.000 ft |
| Neutral | Çiftte 10.000–20.000 ft korunacak. Commander’da Formation ve Energy için aşağıdaki ön hat kuralı uygulanacak. |
| Random çift | 5.000–30.000 ft, rastgele yön |
| Pincer | Alt modeldeki açısal yerleşim kuralları korunacak. Commander için aşağıdaki grup yerleşimi ve daha uzun başlangıç mesafesi kullanılacak. |
| Offensive / Defensive konum açısı | Tam ön veya arka doğrultudan ±30° sapma |
| Düzenli formasyonda heading | Takım başına ±20°, ayrıca uçak başına ±3° |
| Düzenli formasyonda irtifa ve hız | Takım başına ±%25, ayrıca uçak başına ±%3. Energy başlangıcında takım başına sapma yerine seçilen tarafa enerji avantajı uygulanır. |
| Pairs ve formasyonsuz Random | Uçak başına heading ±20°, irtifa ve hız ±%25. Commander Pincer grupları için aşağıdaki özel kurallar uygulanacak. |

### Commander Pincer başlangıcı

**Grup seçimi (B yöntemi)** hem doğrudan Pincer hem de Energy içindeki Pincer için uygulanacak.

1. İki takımda da en az iki uçak varsa merkez tarafı %50 olasılıkla mavi, %50 olasılıkla kırmızı seçilecek. Yalnızca bir takım tek uçaklıysa o takım merkezde olacak. 1v1’de Pincer uygulanmayacak.
2. Kıskaç tarafında iki uçak varsa kıskaça iki grup katılacak. En az üç uçak varsa katılacak grup sayısı iki veya üç olacak ve eşit olasılıkla seçilecek.
3. Merkez tarafının toplam grup sayısı mevcut tablodan çekilecek. Kıskaç tarafında katılacak grup sayısından küçük seçenekler elenecek, kalan tablo ağırlıkları toplamları bire eşit olacak şekilde yeniden ölçeklenecek. İki takımın grup büyüklükleri mevcut denge katsayısıyla (`β = 0.4`) belirlenecek.
4. Merkez tarafındaki gruplardan biri eşit olasılıkla seçilecek. Karşı taraftan ikinci adımda belirlenen sayıda grup eşit olasılıkla ve tekrarsız seçilecek. Seçilmeyen grupların uçakları tek tek Random yerleştirilecek.

Bir uçuş grubu ortada, karşı takımdan iki veya üç uçuş grubu kıskaçta olacak. Alt modeldeki açı kuralları, merkez grubun uçuş yönü ve grup merkezlerinin konumları üzerinden uygulanacak. Alt modelin tek uçaklar için kullandığı 7.000–20.000 ft aralığı değişmeyecek.

Commander’da ortadaki grubun merkezi ile her bir kıskaç grubunun merkezi arasındaki başlangıç mesafesi **10.000–25.000 ft** olacak.

Her iki takımda da Pincer grupları dışında kalan uçaklar, Pairs eşleştirmesi yapılmadan tek tek Random başlangıç düzeniyle yerleştirilecek. Her uçağın konumu ve yönü rastgele seçilecek. Pincer gruplarındaki uçaklar dahil tüm uçaklar arasında en az **1.500 ft** yatay ayrım korunacak.

#### Pincer grup içi gürültüsü

Merkez grubu ve her kıskaç grubu için ortak sapmalar birbirinden bağımsız çekilecek. Ardından her uçağa kendi grubunun değerlerine göre küçük bir ek sapma uygulanacak.

| Başlangıç | Grup heading sapması | Uçak başına ek heading sapması | Grup irtifa ve hız sapması | Uçak başına ek irtifa ve hız sapması |
| --- | ---: | ---: | ---: | ---: |
| Doğrudan Pincer | ±20° | ±3° | ±%25 | ±%3 |
| Energy + Pincer | ±20° | ±3° | Yok | ±%3 |

Energy + Pincer’da seçilen takıma enerji avantajı ayrıca uygulanacak. Her iki senaryoda da grupların dışında kalan Random uçaklara yalnızca bireysel sapmalar uygulanacak (heading ±20°, irtifa ve hız ±%25).

### Gruplar arası dizilimler

Her takımda grup içi uçak dizilimleri ile grup merkezlerinin birbirine göre yerleşimi ayrı seçilecek. Tek grup varsa gruplar arası dizilim seçilmeyecek. Pincer başlangıcında özel kıskaç kuralları geçerli olacak.

Gruplar arası V, ters V ve Echelon için boyuna eksenle yapılan açı her dizilimde 30°–60° aralığından eşit olasılıkla seçilir. V'nin iki kolu aynı açıyı kullanır. Komşu grup merkezleri arasındaki mesafe korunur.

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

#### Random grup yerleşim alanı

Grup merkezleri, takımın başlangıç konumu etrafındaki dairenin alanına eşit olasılıkla dağıtılacak. Başlangıç yarıçapı `R = 15.000 ft × √(grup sayısı / 2)` olacak. Böylece geçerlilik kontrollerinden önce grup başına düşen alan sabit kalacak. Takımın başlangıç yönü ve her grubun iç dizilimi korunacak.

- Her grup merkezinin en yakın komşu merkeze uzaklığı **8.000–30.000 ft** olacak. Üst sınır tüm grup çiftlerine uygulanmayacak.
- Grupların dışbükey zarfları arasında en az **2.000 ft**, herhangi iki uçak arasında en az **1.500 ft** yatay ayrım korunacak.
- Geçersiz yerleşimler sınırlı sayıda yeniden örneklenecek. Gerekirse dairenin yarıçapı genişletilip aynı mesafe kontrolleriyle tekrar denenecek.

### Commander başlangıç mesafeleri

**Offensive ve Defensive başlangıçlarında** Formation ve Energy için dizilimler ve yön sapmaları uygulandıktan sonra uçakların yatay konumları takım merkezlerini birleştiren eksene izdüşürülecek. Arkadaki takımın en ileri uçağı ile öndeki takımın en gerideki uçağının bu eksendeki izdüşümleri arasında **7.000–20.000 ft** bırakılacak. Offensive’de mavi ön hat ile kırmızı arka hat, Defensive’de kırmızı ön hat ile mavi arka hat esas alınacak. Pairs yerleşimi değişmeyecek.

**Neutral başlangıcında** Formation veya Energy seçildiyse iki takımın ön hatları arasında **10.000–40.000 ft** bırakılacak. Grup dizilimleri ve yön sapmaları uygulandıktan sonra tüm uçakların yatay konumları iki takım merkezini birleştiren eksene izdüşürülecek. Her takımın karşı tarafa en ileri uzanan uçağı o takımın ön hattını belirleyecek. Takımlar kendi iç düzenleri korunarak bu eksen boyunca yerleştirilecek. Pairs mesafeleri değişmeyecek.

| Ayar | Karar |
| --- | --- |
| Minimum yatay ayrım | Başlangıçta herhangi iki uçak arasında **1.500 ft** alt sınırı uygulanacak. Bu sınır takım büyüklüğüne göre artırılmayacak. |
| Grup içi yatay aralık | Aynı uçuş grubundaki yan yana komşu uçaklar için aralık **2.000–6.000 ft** arasından seçilecek. |
| Grup içi sıra derinliği | Tüm çok sıralı dizilimlerde ardışık iki sıra arasındaki ileri-geri mesafe, yatay aralıktan bağımsız olarak **3.000–9.000 ft** arasından seçilecek. |
| Gruplar arası temel mesafe | Komşu uçuş gruplarının merkezleri arasındaki temel aralık **8.000–30.000 ft** arasından seçilecek. |
| Staggered geri kayması | Her uçuş grubu için geri kayma mesafesi **0–20.000 ft** aralığından bağımsız ve eşit olasılıkla seçilecek. |

### Başlangıçta grupların iç içe geçmesini önleme

Aynı takımın her uçuş grubu için uçakların yatay konumlarından dışbükey zarf (convex hull) oluşturulacak. Tek uçaklı grup nokta, doğrusal grup ise iki uç konumu birleştiren doğru parçası olarak ele alınacak.

Her grup çifti için zarfların kapsadığı bölgeler arasındaki en kısa mesafe en az **2.000 ft** olacak. Kesişme veya bir zarfın diğerini kapsaması durumunda mesafe sıfır kabul edilecek. Koşul sağlanmazsa başlangıç yerleşimi yeniden örneklenecek. Tüm uçaklar için **1.500 ft** minimum yatay ayrım kuralı da korunacak. Bu kontroller yalnızca maç başında uygulanacak.

## 6. Eğitim konfigürasyonu ve League

### 6.1. Alt model seçimi

İlk eğitimde hem mavi hem kırmızı takım **Exp 29 T3** alt modelini (`e29_t3_best.pt`) kullanacak. İki tarafta da alt model ağırlıkları sabit tutulacak. Rakip Commander değiştiğinde kırmızı takımın alt modeli aynı kalacak. Böylece alt model seçimi Exp 31 DETR ile tutarlı olacak.

### 6.2. Takım büyüklüğü dağılımları

Exp 31 DETR’nin takım büyüklüğü seçim yöntemi ve ağırlıkları korunacak.

| Seçim türü | Olasılık | Kural |
| --- | ---: | --- |
| Even | %50 | 2–10 arasından eşit olasılıkla tek bir sayı çekilecek ve iki takım da bu büyüklükte olacak. |
| Close | %35 | Mavi takım 2–10 arasından eşit olasılıkla seçilecek. Kırmızı takım için −2, −1, +1 ve +2 farklarından sonucu 1–10 aralığında tutanlar arasından eşit olasılıkla seçim yapılacak. |
| Wide | %15 | Her takım bağımsız olarak %80 olasılıkla 1–6, %20 olasılıkla 7–10 aralığını seçecek. Seçilen aralıktaki her sayı eşit olasılıklı olacak. |

Wide çekilişinde eşit veya yakın büyüklükte takımlar da çıkabilir. 1v1 için ayrı bir kota ayrılmayacak.

### 6.3–6.5. League rakipleri ve checkpoint seçimi

İlk eğitimde Exp 31 DETR’nin League yapısı korunacak. Böylece yeni Commander tasarımını karşılaştırırken rakip seçim yöntemi sabit kalacak.

| Rakip Commander | Seçim olasılığı |
| --- | ---: |
| Self-play | %60 |
| Hungarian | %20 |
| Nearest | %15 |
| Rule Mixed | %5 |

Henüz checkpoint yoksa self-play devre dışı kalacak ve diğer üç ağırlık toplamları bire eşit olacak şekilde yeniden ölçeklenecek. Self-play seçildiğinde en fazla üç checkpoint varsa hepsi eşit olasılıklı olacak. Üçten fazla checkpoint varsa %50 olasılıkla en yeni üçü, %50 olasılıkla tüm havuz kullanılacak. Seçilen havuzdan bir checkpoint eşit olasılıkla çekilecek. Tüm havuz en yeni üç checkpoint’i de içerir.

### 6.6. Gamma ve GAE Lambda

İlk eğitimde Exp 31 DETR değerleri korunacak. `gamma = 0.995`, `gae_lambda = 0.95` ve `rollout = 64` kullanılacak. Commander 1 Hz’de karar verdiği için 64 adım, kesintisiz bir bölümde 64 saniyeye karşılık gelir.

### 6.7. Öğrenme oranı ve scheduler

Exp 31 DETR’deki başlangıç öğrenme oranı (`lr = 0.0003`) korunacak. Eğitim komutunda `lr_schedule` ayrıca ayarlanmayacak. Exp 31’de olduğu gibi Sample Factory’nin varsayılan ayarı kullanılacak.

### 6.8. Rollout, batch size ve epoch

Exp 31 DETR ayarları korunacak. Her ortamdan 64 karar adımı toplanacak (`rollout = 64`). PPO minibatch boyutu `batch_size = 4096` olacak ve toplanan veri her güncellemede 4 kez işlenecek (`n_epochs = 4`).

### 6.9. PPO katsayıları

Exp 31 DETR’deki entropi katsayısı (`ent_coef = 0.003`), PPO kırpma oranı (`ppo_clip_ratio = 0.2`) ve değer kaybı katsayısı (`value_loss_coeff = 0.5`) korunacak.

### 6.10. Paralel ortam ve worker sayısı

UHEM eğitiminde Exp 31’deki **256 paralel ortam** (`num_vec_envs = 256`) ve **128 worker** (`--num-workers 128`) korunacak. Her worker iki ortam çalıştıracak.

### 6.11. Eğitim bütçesi ve ara değerlendirme

Toplam eğitim bütçesi **20 milyon Commander kararı** olacak (`total_decisions = 20000000`). Exp 31 ile aynı planlanan bütçede karşılaştırma yapmak için **10 milyon karar** eşiğine ulaşıldığında ara değerlendirme yapılacak. Eşiğe ulaşan veya eşiği geçen ilk kayıtlı model ağırlıkları değerlendirme için saklanacak. Sonuçlarla birlikte modelin gerçek karar sayısı da raporlanacak.

### 6.12. Snapshot ve checkpoint kayıtları

| Ayar | Karar |
| --- | --- |
| `snapshot_every` | Her 1.000.000 Commander kararında bir model snapshot’ı dışa aktarılacak ve League havuzuna eklenecek. |
| `save_every_sec` | Periyodik tam checkpoint aralığı 900 saniye (15 dakika) olacak. |
| `keep_checkpoints` | Son 5 periyodik tam checkpoint saklanacak. |
| Kalıcı kayıtlar | 10M ve 20M eşiklerine ulaşan veya bu eşikleri geçen ilk kayıtlar için hem model snapshot’ı hem de optimizer durumunu içeren tam checkpoint saklanacak. |

Kalıcı kayıtlar son 5 checkpoint’in dönüşümlü silinmesinden etkilenmeyecek. Her kayıtta gerçek karar sayısı belirtilecek. Eğitim kapanmadan önce 20M kayıtlarının tamamlandığı doğrulanacak.

### Eğitim sırasında en iyi checkpoint seçimi

En iyi model yalnızca eğitimde oynanan maçlardan seçilecek. Bu seçim için ek maç çalıştırılmayacak ve eğitim sonunda snapshot’lar arasında ikinci bir seçim yapılmayacak. 10M ara değerlendirmesi ve 10M/20M kalıcı kayıtları korunacak.

İlk skor 1 milyon karar eşiğinde, sonraki skorlar her 250.000 kararda hesaplanacak. Son 5.000 tamamlanmış eğitim maçında her sabit rakip için galibiyet oranı ayrı hesaplanacak. Self-play maçları skora katılmayacak. Üç sabit rakipten herhangi biri için sonuç yoksa o kontrol atlanacak.

`best_score = 0.50 × Hungarian_win_rate + 0.30 × Nearest_win_rate + 0.20 × Rule_Mixed_win_rate`

İlk geçerli skorda ve skor önceki en iyi değeri aştığında model ağırlıkları `best_training.pt`, tam eğitim durumu `best_training.pth` olarak saklanacak. Bu kayıtlar son 5 checkpoint’in dönüşümlü silinmesinden etkilenmeyecek. Skor ve gerçek karar sayısı da kaydedilecek.

### 6.13. Eğitimde formasyon takibi

TensorBoard’a yalnızca eğitim sırasında aşağıdaki ölçümler yazılacak. Bölüm 7.4’teki değerlendirme metrikleri değişmeyecek.

| Metrik | Hesaplama |
| --- | --- |
| `formation/reward` | Maçta kazanılan toplam formasyon bonusunun tüm maçlar üzerinden ortalaması. |
| `formation/q_mean` | Açık penceredeki geçerli grupların uçak sayısıyla ağırlıklandırılmış ortalama geometrik puanı. |
| `formation/team_q` | İkinci açık gözlemden (referans dahil) pencere kapanana kadar takım puanının karar başına ortalaması. Her kararda Σ(grup büyüklüğü × (0,8 × geometri + 0,2 × hareket uyumu)) başlangıçtaki uçak sayısına bölünür. Geçerli grup yoksa o karar 0 sayılır. Referans oluşmayan maçlarda metrik yazılmaz. |
| `formation/window_s` | Pencerenin açıldığı maçlarda ortalama açık kalma süresi (s). |
| `formation/active_rate` | Pencerenin açıldığı maç sayısının tamamlanan maç sayısına oranı. |
| `formation/group_size` | Açık pencerede her karar anında gözlenen geçerli grupların ortalama uçak sayısı. |

Geçerli örneği bulunmayan koşullu ortalamalar sıfır olarak kaydedilmeyecek, ilgili ölçüm atlanacak.

## 7. Değerlendirme ve ablation planı

Yavuz’un Exp 31 ile gelen `eval_commander.py` ve `slurm_eval_commander.sh` düzeni temel alınacak. Commander saniyede bir deterministik karar verecek. Takım büyüklükleri aşağıdaki listelerden alınacak. Eğitimdeki takım büyüklüğü çekilişi ve 10 uçağın üzerindeki ek testler kullanılmayacak.

### 7.1. Maç düzeni

| Test | Takım büyüklükleri | Tekrar |
| --- | --- | --- |
| Sabit rakip (vs-fixed) | 2v2, 4v4, 6v6, 8v8, 10v10, 2v3, 3v4, 4v6, 6v8, 3v2, 4v3, 6v4 | Her Commander, takım büyüklüğü ve rakip için 10 maç |
| Karşılıklı turnuva (H2H) | 2v2, 4v4, 6v6, 8v8, 10v10, 3v4, 4v3 | Her Commander çifti ve takım büyüklüğü için 6 başlangıç, taraflar değiştirilerek 12 maç |

- Sabit rakipte kırmızı kendi hedef seçimini kullanacak. Tüm mavi Commander’lar aynı rakibe karşı aynı başlangıçlarla oynayacak. Kural tabanlı referanslar Mixed, Nearest, Threat ve Hungarian olacak.
- H2H’de her Commander diğerleriyle karşılaşacak. Her başlangıçta uçakların durumları sabit tutulup iki Commander yer değiştirecek. Kural tabanlı referanslar Mixed, Nearest ve Hungarian olacak.
- Her iki testte de başlangıçlar aynı seed listesiyle önceden üretilecek ve checkpoint’ler arasında tekrar kullanılacak. Başlangıç formasyonları bölümündeki yeni grup, mesafe ve geometri kuralları uygulanacak. İlk çekiliş ağırlıkları Formation %50, Pairs %10, Energy %25 ve Pincer %15 olacak.
- Mavide ve H2H’nin iki tarafında dondurulmuş Exp 29 T3 kullanılacak. İki tarafta da alt model için `α = 0.25`, NAV için `α = 1.00` uygulanacak. Bu kural sabit kırmızı pilotları da kapsayacak.

### 7.2. Değerlendirmede kullanılacak checkpoint’ler

| Amaç | Checkpoint’ler |
| --- | --- |
| 10M ara değerlendirme | Yeni DETR 10M ve aynı eğitim bütçesindeki Exp 31 DETR 10M |
| 20M nihai değerlendirme | Yeni DETR 10M, 20M ve farklı bir adıma aitse `best_training.pt`. Referans olarak Exp 31 DETR, Transformer ve GNN’in 10M kayıtları ile Exp 27 DETR 10M |
| Sabit kırmızı pilotlar | Ana rakip Exp 29 T3. Yavuz’un Exp 25 T4, Exp 25 T3 ve Exp 22 100M rakipleri de ayrı raporlanacak. |

Her Commander kendi gözlem biçimi ve NAV aksiyon aralıklarıyla çalışacak. Yeni DETR’de hedef ölürse NAV hariç en yüksek logitli canlı rakibe geçilecek. Kullanılan dosya ve gerçek eğitim adımı kaydedilecek, bulunamayan kayıtlar açıkça belirtilecek. Tüm league snapshot’ları taranmayacak. 10M–10M karşılaştırması eşit bütçeyi, yeni DETR 10M–20M karşılaştırması ek eğitimin etkisini gösterecek.

### 7.3. Ablation

| Varyant | Uygulama |
| --- | --- |
| Yeni DETR Full | Referans. Hedef seçimi ve NAV açık. |
| Yeni DETR NoNAV | Aynı ağırlıklarla karar anında NAV logiti argmax öncesinde maskelenecek. |

Yalnızca bu iki varyant karşılaştırılacak. Yeni DETR 20M kaydıyla sabit rakip testindeki Full maçları kullanılacak. NoNAV maçları aynı başlangıç ve rakiplerle tekrarlanacak. Böylece eğitilmiş modelin karar sırasında NAV’a erişiminin etkisi ölçülecek. Ayrı eğitim yapılmayacak.

### 7.4. Raporlama

Değerlendirmede ayrı formasyon metrikleri raporlanmayacak.

Takım büyüklüğü ve rakip bazında galibiyet, kırmızının dost çarpışması yaşamadığı galibiyet, mağlubiyet, zaman aşımı, iki tarafın kayıp oranları, takas oranı, dost çarpışmaları, NAV kullanım oranı, hedef değiştirme sıklığı, maç süresi ve karar gecikmesi raporlanacak. H2H için Bradley–Terry yöntemiyle Elo hesaplanacak, beraberlik 0,5 puan sayılacak. Full ve NoNAV için aynı başlangıçlardaki skor farkı ayrıca gösterilecek.

## Future Work — Zamansal hafıza ve Gated Fusion

**İlk eğitimde mevcut tasarım korunacak.** Referans model, token ve çift özelliklerini `[6, 3, 0]` saniye sırasıyla birleştiren DETR olacak (`d_model = 128`, 8 head, 2 encoder ve 3 decoder katmanı). Aşağıdaki deneyler henüz uygulanmadı. Amaç, geçmişi ayrı işlemenin ve güncel bilgiyle nasıl birleştirileceğini öğrenmenin katkısını ölçmek.

### Deney 1 — Mevcut üç kareyle Gated Fusion

Her uçak için güncel tokenı bir doğrusal katmanla 128 boyutlu `S` vektörüne, üç karelik tokenı ayrı bir MLP ile 128 boyutlu `T` vektörüne dönüştür. İki temsili aşağıdaki kapıyla birleştirip spatial encoder’a ver. BB ve BR girdilerini, decoder’ı ve PPO eğitim düzenini sabit tut. Bu deneyde geçmiş zaten gözlemde bulunduğu için modelin adımlar arasında hafıza taşıması gerekmez.

### Kapı nasıl öğrenilir?

Önerilen Vector Gate, her uçak ve karar anı için 128 katsayı üretir. Aynı katmanın ağırlıkları bütün uçaklar arasında paylaşılır.

```text
G = sigmoid(Linear(256, 128)(concat(S, T)))
F = G * S + (1 - G) * T
```

Çarpımlar eleman bazındadır. Bir boyutta `G = 0.8` ise çıktı `0.8 × S + 0.2 × T` olur. PPO’nun actor ve critic kayıplarından gelen gradyanlar kapının ağırlıklarını da günceller. Ek ödül gerekmez. `T` güncel bilgiyi de içerebildiği için kapı ortalaması geçmişin katkısını tek başına ölçmez.

| Birleştirme yöntemi | Uçak başına katsayı | Ek parametre |
| --- | ---: | ---: |
| Scalar Gate | 1 | 257 |
| Vector Gate | 128 | 32.896 |
| MLP Gate (256 → 128 → 128) | 128 | 49.408 |

Sayılar yalnızca kapıya aittir. Karşılaştırma için aynı iki temsil doğrudan toplanabilir veya yan yana eklenip `Linear(256, 128)` ile birleştirilebilir. İkinci seçenek Vector Gate ile aynı parametre sayısına sahiptir.

### Deney 2 — Spatial encoder sonrası zamansal hafıza

Önce spatial encoder ile her uçak için güncel sahne temsilini üret. Ardından aynı uçağın zaman sıralı temsillerini bir temporal attention katmanıyla işle. Güncel spatial çıkışı ve temporal çıkışı Vector Gate ile birleştirip DETR decoder’a ver. İlk karşılaştırmada aynı üç kareyi kullanmak, mimari değişikliğinin etkisini daha uzun geçmişin etkisinden ayırmaya yardımcı olur.

Sonraki deneyde 1 Hz’de 16 ardışık karar adımı, zaman bilgisi ve önceki aksiyonlar denenebilir. Otoregresif sürümde karar anında yalnızca o ana kadarki gözlemler ve önceki aksiyonlar erişilebilir olmalı. Aynı karedeki uçaklar birbirini görebilmeli. PPO eğitiminde zaman sırası, rollout başındaki geçmiş, paralel ortamların ayrı hafızaları ve bölüm sonu sıfırlamaları korunmalı. Geçmiş temsillerin farklı takım merkezlerine göre üretilmesi ve uçak kimliklerinin kareler arasında eşleşmesi ayrıca kontrol edilmeli.

### Değerlendirme

Aynı senaryolar ve eğitim bütçesiyle galibiyet oranını, hedef değiştirme sıklığını, saniyedeki ortam adımını ve tepe bellek kullanımını karşılaştır. Kapı katsayılarının 0 veya 1 yakınında yığılıp yığılmadığını izle. Geçmişin katkısını sınamak için değerlendirmeyi geçmiş kareleri güncel kareyle değiştirerek tekrarla. İki temsilin ölçekleri belirgin biçimde ayrışırsa birleştirmeden önce ayrı LayerNorm katmanlarını dene.
