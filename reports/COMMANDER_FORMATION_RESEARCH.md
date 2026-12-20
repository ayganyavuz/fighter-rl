# Commander’da formasyon uçuşu için küçük ödül mü, ayrı mod mu?

**Araştırma ve deney önerisi · Exp 27 / Exp 31 DETR ve yeni Commander tasarımı**

**Önerim küçük ödül.** Aradığımız davranış, takımın uygun gördüğünde uzaktan düzenli biçimde yaklaşması. Belirli bir anda komutla belirli bir dizilime girmesi gerekmiyor. Bu nedenle ilk deneyde aksiyon uzayını korur, yalnızca başlangıçtaki ilerlemenin küçük bir kısmını formasyon kalitesine göre ödüllendirirdim. Komutla dizilime geçmek, onu korumak ve istenince bozmak raporun kabul koşuluysa **ayrı mod** seçerdim.

Bu önerinin bir önkoşulu var. Önce formasyon ölçütünün rastgele uçuşları ne sıklıkla düzenli saydığını ve eğitim maçlarının ne kadarında ödül fırsatı doğduğunu ölçmeliyiz. Aşağıdaki sentetik kontrolde sadece üçlü yan yana diziliş ararken bile toleransı ikiye katlamak, 10 uçaklı rastgele karelerde eşleşmeyi %2’den %24,3’e çıkardı.

Bu belge araştırma notudur. [Karar dosyasındaki](COMMANDER_OBS_DECISIONS.md) ilk eğitim, Full/NoNAV değerlendirmesi ve seyrek ödül kararı yürürlükte. Buradaki sayısal ayarlar deney önerisidir. Yerel kaynak kod referansı `c9a141f` ve çalışma kopyasındaki karar belgesidir.

**Güncelleme.** Küçük ödül ve şablonsuz ölçüm yönü seçildi. [Bölüm 9](#9-şablonsuz-düzen-ölçümü) yeni öneriyi ve ilk kontrolü içeriyor. Bölüm 4’teki şablon araması ile Bölüm 5’teki mod karşılaştırma için saklandı.

## 1. İki yaklaşım neyi değiştiriyor?

| Soru | Küçük yardımcı ödül | Ayrı FORM modu |
| --- | --- | --- |
| Ne öğretiliyor? | Düzenli yaklaşmanın tercih edilmesi | Hazır bir becerinin ne zaman çağrılacağı ve bırakılacağı |
| Şekli kim belirliyor? | Uçakların hareketleri sonucunda oluşuyor. Ölçüt kabul edilen şekilleri tanımlıyor. | Üst politika veya planlayıcı şablon seçiyor. Takipçi o şablonu gerçekleştirmeye çalışıyor. |
| Her uçak aynı kararı vermek zorunda mı? | Hayır. Birkaç bağımsız grup puan alabilir. | Grup komutu ve üyelik tasarımına bağlı. |
| Öğrenme riski | Sinyal kaybolabilir veya ölçütün açığı öğrenilebilir. | Mod hiç seçilmeyebilir, çok sık değişebilir ya da diğer seçenekleri bastırabilir. |
| Asıl mühendislik işi | Şekli tanıma, süreklilik, ödül bütçesi | Grup seçimi, slot ataması, takip, geçişler, PPO ve eski model uyumu |
| Çalışma maliyeti | Eğitimde uygun karelerde ölçüm. Dağıtımda istenirse kapatılır. | Seçildiğinde değerlendirmede de planlayıcı ve takipçi çalışır. |
| Neyi garanti eder? | Şekle girme garantisi yok. | Açık bir komut ve izlenebilir bir hedef verir. Dinamik kısıtlar nedeniyle başarı garantisi yok. |

**Önemli ayrım.** Bir uçuş kaydında üç uçağın yan yana görünmesi koordinasyon kanıtı sayılmaz. Paralel başlangıç, aynı rotaya gitme ya da aynı anda benzer komutlar alma bu görüntüyü üretebilir. Düzenli başlayıp şekli **korumayı**, düzensiz başlayıp şekli **kurmayı** ve bozulduktan sonra **toparlanmayı** ayrı ölçelim.

## 2. Literatür ne gösteriyor?

Uçuş simülasyonu, sabit kanatlı formasyon kontrolü, çok robotlu öğrenme ve ödül biçimlendirme çalışmalarını hedefli olarak taradım. Bu taramada bizim gibi değişken 1–10 uçaklı, seyrek ödüllü bir Commander’da aynı eğitim bütçesiyle küçük ödülü ve ayrı modu doğrudan karşılaştıran bir deneye rastlamadım. Aşağıdaki çalışmalar tasarımın farklı parçalarına kanıt sunuyor.

### 2.1. Ödül kullanan çalışmalar

| Çalışma | Nasıl yapmışlar? | Bizim için anlamı ve sınırı |
| --- | --- | --- |
| [Källström ve Heintz, 2020 · Agent Coordination in Air Combat Simulation](https://www.ida.liu.se/divisions/aiics/publications/SMC-2020-Agent-Coordination-Air.pdf) | İkinci senaryoda eşlik eden uçağın hareketli referans noktasına uzaklığını, göreve ilerlemeyi ve süreyi ayrı bileşenlerde ele alıyorlar. Ağırlıklarla davranış tercihini değiştiriyorlar. Bkz. denklemler 9–15 ve Şekil 5. | Bizim sorumuza yakın bir uçuş simülasyonu örneği. İki uçağın rolleri önceden belli. Dinamik 3–10 kişilik şablon seçimini doğrulamıyor. |
| [Yan ve ark., IROS 2021 · Flocking and Collision Avoidance](https://arxiv.org/pdf/2101.08074) | Değişken sayıda sabit kanatlı takipçiyi, lidere uygun uzaklık ve çarpışmadan kaçınma bileşenleriyle eğitiyorlar. Sayısal ve yarı fiziksel simülasyon kullanıyorlar. | Bir arada uçmayı öğrenmek için yararlı. Aynı uzaklığı sağlayan birçok düzensiz şekil var. Sadece yakınlık bizim beklentimizi karşılamaz. |
| [PPO-Exp · Keeping Fixed-Wing UAV Formation](https://www.mdpi.com/2504-446X/7/1/28) | Bir lider ve beş takipçi için merkezi formasyon koruma problemini kuruyorlar. Dizilim değişimi ve engel içeren durumları da test ediyorlar. | Referansa göre hatayı ölçmek anlamlı. Burada formasyon ana görev. Küçük bir ikincil ödülün aynı sonucu vereceğini göstermez. |
| [OmniDrones · Formation görevi](https://omnidrones.readthedocs.io/en/latest/tasks/multi/Formation.html) | Düzenli çokgen geometrisinin maliyetini, hedef konumu ve yön hatasını ayrı ele alıyor. Çok yakınlaşma için ayrıca bölüm sonlandırma koşulu var. | Uygulama örneği. Şekil, nereye gidildiği ve ayrım ayrı incelenebilir. Çok rotorlu araç dinamikleri ve sonlandırma kuralı bize doğrudan taşınmamalı. |
| [Deng ve ark. · AFOR, denklem 2 ve Tablo I](https://arxiv.org/pdf/2404.01618) | Hedef çift mesafelerinden sapmayı ve göreli hızları birlikte kullanıyorlar. Üstte grup bilgisi, altta bireysel hareket üreten hiyerarşik bir politika var. | Düzenli geometriyi tek karede yakalamakla korumak farklı. AFOR'da belirli bir şekil için istenen çift mesafeleri mevcut. Bizde üyelik ve şekil baştan bilinmiyor. |

**Somut bulgu.** AFOR’un Gazebo deneyinde kama diziliminde karşılaştırma modeli ve AFOR’un navigasyon başarısı %100. Buna karşın `δ = 0.1` değerinde formasyon bütünlüğü (CFI) %68,219 ve %90,354. [Tablo I](https://arxiv.org/pdf/2404.01618#page=5) görev başarısı aynı kalırken düzen kalitesinin değişebildiğini gösteriyor. Bu sayıların bizim uçaklarımız için beklenen kazanç olarak kullanılması uygun olmaz.

### 2.2. Ayrı kontrol katmanı ve formasyon seçimi

| Çalışma | Ne yapılıyor? | Bizdeki karşılığı |
| --- | --- | --- |
| [Flight Test of Autonomous Formation Management, 2022](https://www.mdpi.com/2504-446X/6/5/99) | Sabit kanatlı sistemde formasyona giriş, geçiş ve çıkış yönetiliyor. Saha deneyinde yer istasyonu komutuyla düz hattan kademeli dizilime geçiliyor. Bkz. Şekil 31. | Açık modun güçlü olduğu durum. Formasyonun nasıl komutlanacağı ve uygulanacağı ayrılmış. Komutu ne zaman vereceğini RL’in öğrendiğini göstermiyor. |
| [Bai ve ark., IEEE T-ITS 2022](https://pure.tudelft.nl/ws/portalfiles/portal/146262776/Learning_Based_Multi_Robot_Formation_Control_With_Obstacle_Avoidance.pdf) | Karar katmanı lider ve takipçilere hedef konumlar sağlıyor. Öğrenilmiş yürütme katmanı hedeflere gidiyor ve çarpışmadan kaçınıyor. Geçiş mantığı ayrıca tanımlanmış. | Mevcut NAV takipçisini yeniden kullanmanın mimari karşılığı. Çalışma kara robotları üzerinde, uçuş performansına kanıt sunmuyor. |
| [Quan ve ark. · Formation Flight in Dense Environments](https://arxiv.org/abs/2210.04048) | Çeviri, dönme ve ölçekten bağımsız bir çizge benzerliği ölçütünü yörünge planlaması ve yeniden atama ile birleştiriyorlar. | Geometriyi mutlak konumdan ayırabiliriz. Bizde tam dönme ve ölçek serbestliği yan yana ile arka arkayı veya aşırı sıkışık dizilişleri aynı sayabilir. |
| [Wang ve ark., 2026 · Task-Oriented Formation Decision, ön baskı](https://arxiv.org/abs/2608.09258) | Çok robotlu bir görevde biçimi düşük boyutlu parametrelerle ifade edip bu parametreleri RL ile güncelliyorlar. | Her şablon, uçak ve slot birleşimini ayrı aksiyon yapmak zorunda değiliz. Bu daha karmaşık seçenek ilk sürüm için gereksiz. |
| [JCDE 2023 · Dual-aircraft formation air combat](https://academic.oup.com/jcde/article/10/2/830/7069331) | Üst strateji, başlangıç ve sonlanma koşulları bulunan alt stratejileri seçiyor. | Hiyerarşik karar için ilgili bir örnek. Başlıktaki “formation” ifadesi, ayrı bir geometrik dizilim komutunun daha iyi olduğuna kanıt oluşturmuyor. |

**Çıkarımım.** Mod ve ödül farklı katmanlarda birlikte de kullanılabilir. Örneğin alt kontrolcü slotu korumayı öğrenirken üst model yalnızca zamanlamayı öğrenebilir. Bizim ilk karşılaştırmamızda iki değişikliği aynı anda yapmak, farkın kaynağını belirsizleştirir.

## 3. Commander kodunda maliyet nerede doğuyor?

| Mevcut bileşen | Etki |
| --- | --- |
| [Aksiyon arayüzü](../tasks/dogfight_sf_scratch/commander/env.py#L374) | 10 uçak slotunun her birinde 10 kırmızı aday ve NAV var. Her slot için 5 sürekli NAV değeri de üretiliyor. |
| [DETR adayları](../tasks/dogfight_sf_scratch/commander/model.py#L333) | Decoder kırmızı tokenları ve NAV tokenını kullanıyor. Uçak başına FORM adayı eklemek aday maskesini ve BR sütunlarını etkiler. Grup başlığı ayrı kurulursa BR değişmeyebilir. |
| [PPO dağılımı](../tasks/dogfight_sf_scratch/commander/train.py#L75) | Sürekli bölümün log olasılığı yalnızca NAV aktifken ekleniyor. Entropi ayrık seçimlerden geliyor. Yeni mod kullanılmayan çıktıları kayıp fonksiyonuna sokmamalı. |
| [NAV takipçisi](../tasks/dogfight_sf_scratch/commander/nav_follower.py#L36) | Bir uçağın hedef noktasını ve rota sonu yönünü işliyor. Hareketli ortak referans, kalıcı üyelik veya slot takibi hazır gelmiyor. |
| [Ortam ödülü](../tasks/dogfight_sf_scratch/commander/env.py#L659) ve [Exp 31 ayarları](../tasks/dogfight_sf_scratch/commander/configs/exp31_league_detr.yaml) | Commander 15 alt adımda bir karar veriyor. Kayıplar ±1, dost çarpışması ek −0,5, sonuç ±2, süre aşımı −1. Formasyon ödülünü 15 kez eklemek bütçeyi yanlışlıkla büyütür. |

Dolayısıyla “bir mod daha” ile “bir sınıf daha” aynı iş yükünü ifade etmiyor. On uçağın ayrı ayrı FORM seçmesi kime katılacaklarını, hangi konumu takip edeceklerini veya aynı konumu iki kişinin seçip seçmediğini çözmüyor. Buna karşılık, her aşamada tam şablon araması yapmak da küçük ödülü hesaplama açısından pahalı hale getirebilir.

## 4. Küçük ödül seçersek nasıl tasarlayalım?

### 4.1. Önce ne kadar fırsat olduğunu ölçelim

**30.000 ft eşiği düşündüğümüzden daha seçici olabilir.** [Başlangıç planında](COMMANDER_OBS_DECISIONS.md) Neutral için ön hat aralığı 10.000–40.000 ft, Offensive/Defensive için 7.000–20.000 ft. Pincer ve Pairs de kendi yerleşim kurallarına sahip. Ön hat izdüşümü, en yakın mavi-kırmızı çiftin gerçek mesafesiyle aynı olmayabilir.

Örneğin ön hat aralığı eşit dağılımdan çekiliyorsa Neutral durumlarının yalnızca üçte biri 30.000 ft üstünde başlar. Pincer’ın geçerli olduğu maçlarda Formation–Neutral ve Energy–Neutral toplamı `0,50 × 0,40 + 0,25 × 0,30 = 0,275`. Bu iki dalın 30.000 ft üstündeki ön hat payı tüm çekilişlerin yaklaşık %9,17’si eder. Bu, ödül alacak maç oranı değildir. Diğer dallar, gerçek mesafe, takım büyüklüğü ve pencerenin süresi sonucu değiştirir.

İlk adımda değişikliği kapalı tutup kayıtlar üzerinden 20/25/30 bin ft için şu değerleri çıkaralım.

- En az 3 canlı dostu olan maçlar içinde pencerenin açılma oranı ve açık kaldığı saniyelerin medyanı.
- Formasyon kurmak için en az üç ardışık değerlendirme anı bulunan maçların payı.
- Başlangıç türü ve takım boyutu başına pozitif ödül görebilecek karar oranı. 3v3, 5v5 ve 10v10’u ayrı inceleyelim.

### 4.2. Bir şekli nasıl tanıyalım?

1. **Üyelik serbest.** Canlı uçaklardan 3–10 kişilik adaylar üret. Başlangıç grupları yalnızca yerleşim içindir. Tekli ve ikililer sıfır katkı verir, ceza almaz.
2. **Geometri.** Her adayın merkezini çıkar. Yatay ekseni grubun ortalama yatay hız yönüne göre kur. Ortak yön belirsizse adayı geçersiz say. Bu dönüşüm yalnızca puanlayıcıda kullanılır. Modelin sabit NED gözlemini değiştirme.
3. **Şablonlar.** Uygun büyüklüklerde Wall, V/ters V, iki sıralı düzenler, kademeli sıra ve Diamond gibi geometrileri tanımla. 10 uçakta yan yana 10, iki sıra 5×2 ve üç sıra 4+4+2 açıkça desteklensin. Sıra aralıkları için ilk referans yatay 2–6 bin, derinlik 3–9 bin ft. Sınırsız esnetme veya her uçağa ayrı ölçek verme.
4. **Eşleme.** Sabit yön ve ölçek için uçakları ideal noktalara bire bir, toplam karesel konum hatasını en aza indirecek biçimde ata. Basit bir Wall için yana göre sıralama yeterli. Genel şekillerde Hungarian benzeri bir atama çözücüsü kullanılabilir. Konum ve yön uyumunu tek bir iyi ortalamanın gizlememesi için en kötü slot hatasını ve irtifa dağılımını da kontrol et.
5. **Süreklilik.** Aynı üyeler aynı şekli en az üç ardışık Commander gözleminde taşısın. 1 Hz’de ilk ve üçüncü örnek arasında iki saniye vardır. Uçak kimliklerinin slotlar arasında sürekli yer değiştirdiği eşleşmeleri geçersiz say. Eşdeğer simetrileri aynı kabul et. Her saniye anlık en iyi üçlüyü değiştirerek puan toplamak zorlaşır.
6. **Takım puanı.** Çakışmayan grupları seç. Grup puanını uçak sayısıyla çarp, toplamı başlangıçtaki dost sayısına böl. Bir uçak iki kez sayılamaz. 10 kişilik tek bir şablon üç sıralı 4+4+2 olabilir. Bağımsız 4, 4 ve 2 kişilik gruplarda ise son ikili katkı sağlamaz.

**Örnek hesap.** Grup için yatay slot hatalarının karelerinin ortalamasının karekökü `e`, kalibre edilmiş tolerans `τ` olsun. Yön, dikey ayrım ve süreklilik denetimlerini geçen bir grup için ilk deneme olarak `q = max(0, 1 − (e/τ)²)` seçilebilir. Bunun avantajı, yeterince kötü geometrinin tam sıfır alması. `τ` şablon ve grup büyüklüğüne göre ayrı doğrulanmalı. Çok sayıda şablon denenince en yüksek puanın rastlantıyla artmasını ölçmeden tek bir toleransı sabitlemem.

5v5’te beşli V puanı 0,74, en iyi üçlünün puanı 0,96 olsun. Üçlü + iki bağımsız uçak `3 × 0,96 / 5 = 0,576` getirir. Beşli V seçilir. 10 uçakta eş kalitedeki iki beşli ile bir onlu aynı toplamı alır. Sayıyla ağırlıklandırma kapsamı korur, küçük şablonları eşleştirmenin daha kolay olmasını tamamen çözmez.

### 4.3. Arama maliyetini nasıl kontrol edelim?

10 uçakta tüm bölünmelerin sayısı 115.975 olsa da 3–10 kişilik farklı alt kümelerin sayısı `2¹⁰ − 1 − 10 − 45 = 968`. Her alt kümeyi bir kere puanlayıp çakışmayanları seçebiliriz. 968 yalnızca alt küme sayısıdır. Birden fazla şablon ve aralık denemesiyle eşleme sayısı daha yüksek olabilir.

| Yöntem | Kullanacağım yer | Sınır |
| --- | --- | --- |
| Tüm alt kümeler ve bitmask DP | Çevrimdışı karşılaştırma için referans | En iyi puanı bulur, bu puanın doğru davranışa karşılık geldiğini garanti etmez. |
| Hiyerarşik gruplama | Hızlı alternatif, ölçüm için karşılaştırma | Ağaçta hiç oluşmayan bir grubu sonradan seçemez. |
| Şablondaki bir konumu bir uçağa sabitleyip diğer noktalara komşu arama | Eğitim için ilk aday | Ucuz aday üretir. Yanlış eşleşme ve eksik aday riski vardır. |

Üçlü yan yana örneğinde her uçağı sırayla orta konum kabul et, sağ ve sol ideal konumlara en yakın farklı uçakları bul. Genel durumda birden fazla referans konumu ve sınırlı sayıda ölçek dene. Tüm takımı da her zaman adaylara ekle. Aynı üyelerden oluşan tekrarları kaldır. Ucuz ön elemeden sonra ayrıntılı eşleme yap. Kalan adaylardan DP ile çakışmayan en iyi kümeyi seç.

DP’de kalan uçak kümesi `S` ve onun bir üyesi `i` için iki olasılık var. Uçağı puansız bırakıp `F(S − {i})` alabiliriz. Veya `i` içeren uygun her `G ⊆ S` için `|G| q(G) + F(S − G)` hesaplayabiliriz. En büyüğünü saklarız. `F(∅) = 0`. Böylece grupları farklı sırada seçmek için yeniden hesap yapmayız. Aday elemesi kullanıldığında optimum yalnızca kalan adaylar içindir.

### 4.4. Ödülün kendisi

**İlk pilot için toplam maç bütçesi +0,02.** Bu bir uçak kaybının mutlak değerinin %2’si, galibiyet ödülünün %1’i. Küçük tutmak etkiyi sınırlar. Öğrenmeye yetip yetmediği ölçülmeli. Ödül bir saniye boyunca beklemeye veya FORM/NAV seçmeye verilmez.

| Koşul | Deneme ayarı |
| --- | --- |
| Başlangıç | En az üç dost ve bir rakip, başlangıçta en yakın karşı takım uçağı yatayda 30.000 ft’den uzak |
| Pencere | İlk 30 saniye içinde. Herhangi bir çift eşikten içeri girer, ilk kayıp/çarpışma olur veya bölüm biterse kalıcı kapanış |
| Tekrar açılma | Yok. Bir alt adımda eşik geçilip geri dönülse bile kapanış saklanır. |
| İlerleme | Her uçağın kendi yatay hareketinin başlangıçta karşı takım merkezine bakan sabit eksendeki yeni ilerleme miktarı |
| Ölçek | İlk 15.000 ft yeni ilerleme, uçak başına en fazla `0,02 / N₀`. Her Commander geçişinde bir kez. |

İlerleme ekseni, maç başındaki dost merkezinden karşı takım merkezine yönelen yatay birim vektör `u₀` olsun. Merkezler çakışıyorsa bonusu kapat. `N₀` başlangıç dost sayısıdır. Her uçağın ilerleme kaydını sıfırdan başlat.

```text
xᵢ(t) = clip(dot(posᵢ(t) − posᵢ(0), u₀) / 15000, 0, 1)
mᵢ(t) = max(mᵢ(t−1), xᵢ(t))
Δᵢ(t) = mᵢ(t) − mᵢ(t−1)
bonus(t) = açık(t) × (0,02 / N₀) × Σᵢ [qᵢ(t) × Δᵢ(t)]
```

Burada `qᵢ` seçilen grubun puanı, grup dışındaysa sıfırdır. Puan sıfırken de ilerleme kaydı güncellenir. Grup değişince geçmiş silinmez. Geçiş sırasında pencere kapanırsa o geçişe bonus yazılmaz. Grup puanını ve bireysel ilerlemeyi birlikte hesaba katacaksak DP’de o adımın grup ağırlığını `q(G) × Σᵢ∈G Δᵢ` yaparız. Raporlanacak geometri puanını ise ilerlemeden bağımsız hesaplarız.

**5v5 örneği.** Beş uçak 0,8 puanlı V içindeyken her biri ilk kez 750 ft daha ileri giderse `0,02 × 0,8 × 750/15000 = 0,0008` kazanılır. Sadece üçü aynı şekilde ilerleyip puanlanırsa `0,00048` olur. Beklemek, geri dönüp aynı yeri tekrar geçmek veya yalnızca karşı tarafın yaklaşması ek puan üretmez. Her uçağın artışları toplamı en fazla 1 olduğundan bölüm bonusu en fazla 0,02 olur.

**Kalan riskler.** Sabit eksen dolaylı rotaları daha az ödüllendirir. Başlangıçtan zaten düzgün çıkanlar avantajlı olabilir. Başka bir yönde ayrılması gereken gruplar gereksiz yere birlikte kalabilir. Bu yüzden gelişigüzel başlangıç, Pincer ve farklı takım büyüklükleri ayrı izlenmeli. Eşik geçmişi ve ilerleme kayıtları ek ortam durumudur. Politika bunları doğrudan görmüyorsa ödül kısmen gözlemlenebilir. İlk deneyde gözlem boyutunu değiştirmeden bunun etkisini izlerdim.

**Bu formül PBRS değildir.** Formasyonu küçük de olsa ayrı bir amaç olarak tercih ediyoruz. [Ng, Harada ve Russell](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf) tarafından incelenen potansiyel farkı `γΦ(s′) − Φ(s)`, uygun koşullarda optimal politika sıralamasını korur. [Grześ, 2017](https://kar.kent.ac.uk/60614/) bölüm sonlarını ayrıca ele alır. PBRS istenirse zaman ve kapanış durumu potansiyele dahil edilmeli, kapanış geçişi atlanmamalı ve gerçek terminal potansiyeli sıfırlanmalı. Bu, eşit görev başarısında kalıcı biçimde formasyonu tercih ettirmeyi garanti etmez. Önerdiğim bütçe de [ödül sömürüsünü](https://proceedings.neurips.cc/paper_files/paper/2022/hash/3d719fee332caa23d5038b8a90e81796-Abstract-Conference.html) imkânsız kılmaz.

## 5. Ayrı mod seçersek nasıl tasarlayalım?

**İlk sürümde grup komutu kullanırdım.** Her maviye bağımsız bir on ikinci seçenek vermek yerine mevcut uçak kararlarının üstüne ortak bir seçim eklerdim. [Sutton, Precup ve Singh’in seçenekler çerçevesi](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf) giriş koşulu, içeride çalışan kontrol ve çıkış koşulunu ayrı tanımlamak için yararlı.

### 5.1. Karar ve yürütme

| Aşama | İlk prototip |
| --- | --- |
| Aday üretimi | Güncel durumdan, tüm takım dahil, az sayıda uygun üye kümesi üret. Başlangıç grubu kimliğini kullanma. En az üç uçak şartı uygula. Adayların şimdiden kusursuz şekil oluşturması gerekmesin. |
| Üst seçim | Mevcut DETR temsillerinden aday grubu ve şablonu birlikte puanla. `FREE` seçeneği her zaman geçerli. İlk prototipte aynı anda en fazla bir aktif grup. |
| Ortak rota | Seçilen grubun temsili tek bir NAV referansı üretsin. Referansın ön ve yan eksenlerine göre her slot için hareketli hedef oluştur. Kalan uçaklar normal NAV veya angajmana devam etsin. |
| Atama | Girişte uçakları slotlara bire bir eşle. Yeniden atamada önceki slotu değiştirme maliyeti kullan. Sırf iki maliyet çok yakın diye her saniye yer değiştirmesinler. |
| Takip | Her slotu NAV takipçisinin erişebileceği ara hedeflere dönüştür. Rotanın her saniye yeniden üretildiğini hesaba kat. Çakışan yolları, erişilemeyen hedefi ve aşırı takip hatasını ayrıca kontrol et. |
| Devam ve çıkış | 1 Hz’de `DEVAM` veya `ÇIK` kararı. Grubun üç kişinin altına düşmesi, geçersiz referans, aşırı yakınlaşma veya başlangıç penceresinin kapanması halinde çık. Çıkış anında bireysel kararlar yeniden geçerli olsun. |

**5v5 örneği.** Commander beşli V ya da üçlü bir grup seçebilir. Beşli V’de bir ortak rota ve beş farklı takip noktası bulunur. Üçlü seçilirse diğer iki uçağın komutu bağımsız kalır. Bu prototip onlu Wall, 5×2 ve tek şablon halindeki 4+4+2’yi kapsayabilir. İki ayrı beşliyi eşzamanlı yönetmek için birden çok çakışmayan grup seçen ikinci sürüm gerekir.

### 5.2. Kodlama ve deney riskleri

- **Gözlem ve hafıza.** Aktif grup, kendi slotu, hedefe göre hata, önceki grup komutu ve devam durumu açıkça temsil edilmeli. Sabit uçak kimliğine göre anlam kazanan rastgele grup numaralarından kaçınalım.
- **PPO.** Ortak seçimin log olasılığı bir kez sayılmalı. Yalnızca uygulanmış uçak kararları ve aktif sürekli parametreler kayba girmeli. Bir grubun ortak rota olasılığını her üye için tekrar eklemek büyük grupların etkisini değiştirir. Eski checkpoint’ler kendi arayüzleriyle korunmalı.
- **Zaman.** İlk sürümde her saniye karar alınması mevcut PPO akışını korur. Bir komut birkaç saniye boyunca yeni karar olmadan yürütülürse ara ödüller ve gerçek süreye bağlı iskonto ayrıca ele alınmalı.
- **Öğrenme.** FORM seçtiği için doğrudan bonus verme. Önce zorunlu test komutuyla takipçinin şekli kurup koruyabildiğini doğrula. Sonra serbest seçimde ne sıklıkta çağrıldığını ölç. Kullanılmayan, fakat testte çalışan bir mod ile hiç çalışmayan bir kontrolcü farklı sorunlardır.
- **Karşılaştırma.** FORM içeride NAV takipçisini kullanırsa NoNAV testinin anlamı değişir. Mevcut Full/NoNAV deneyini olduğu gibi koru. Mod deneyinde sadece FORM seçimini kapatmak ayrı bir testtir.

Bu yolu seçmemin nedeni komut verilebilirlik olurdu. Başarılı bir dizilim görmek için daha az geliştirme gerektireceğini varsaymazdım.

## 6. Küçük deney · Rastgele geometriler ne sıklıkla formasyon sayılıyor?

**Bu bir geometrik kontrol.** Simülatör, eğitim veya uçuş kaydı kullanılmadı. Amacı, “ikiliye puan vermezsek rastlantı problemi çözülür mü?” sorusunu sınamak.

Her koşul için 2.000 kare üretildi. Yatay düzlem 36.000 × 12.000 ft. Yönler aynı, irtifa yok. Tek şablon 4.000 ft aralıklı üçlü Wall. Noktalar yan eksende sıralandı, merkez çıkarıldı ve ideal üç noktaya yatay RMSE hesaplandı. Rastgele yerleşimde konumlar bağımsız ve eşit dağılımlı. İkinci sette ilk üç uçak şablona yerleştirilip iki eksende bağımsız ±400 ft gürültü eklendi. Geri kalanlar rastgele. Bu dar deneyde birden fazla açı, ölçek veya süreklilik denenmedi.

- **Tam tarama** tüm üçlüleri kontrol etti.
- **Hiyerarşik** yöntem, iki küme arasındaki en büyük mesafeyi en küçük yapan çifti birleştirdi (*complete linkage*). Tek bir eşikte kesmek yerine ağaçta oluşan bütün üçlüler kontrol edildi.
- **Orta nokta** yöntemi her uçağı sırayla orta slot kabul edip iki yan slotun en yakın komşularını aradı.

| Yerleşim ve ölçüt | Tüm üçlüler | Hiyerarşik | Orta nokta |
| --- | ---: | ---: | ---: |
| 5 rastgele uçak, herhangi bir üçlü ≤500 ft | %0,05 | %0,05 | %0,05 |
| 5 rastgele uçak, herhangi bir üçlü ≤1.000 ft | %3,25 | %1,40 | %3,20 |
| 10 rastgele uçak, herhangi bir üçlü ≤500 ft | %2,00 | %0,30 | %2,00 |
| 10 rastgele uçak, herhangi bir üçlü ≤1.000 ft | %24,30 | %3,40 | %23,55 |
| 5 uçak, yerleştirilen belirli üçlüyü ≤500 ft ile bulma | %100 | %26,90 | %99,65 |
| 10 uçak, yerleştirilen belirli üçlüyü ≤500 ft ile bulma | %100 | %2,10 | %98,45 |

**Yorum.** İlk dört satır rastgele bir karede en az bir eşleşme bulunma oranı. Son iki satır doğru üyelerin adaylar arasında yakalanma oranı. Nihai grup seçiminin doğruluğu veya gerçek uçuşta hatalı ödül oranı değiller. Eşit alana daha çok uçak eklemek yoğunluğu da artırdı. Özellikle hiyerarşik yöntem, dışarıdan bir uçağı önce kümeye ekleyince aranan üçlüyü kaybedebiliyor. Başka bağlantı kuralları ve alanlar farklı sonuç verir.

Bu sonuçlar, tek başına minimum üç uçak koşuluna güvenmemek için yeterli. Orta nokta araması bu özel şablonda umut veriyor. V, kare ve çok sıralı biçimlerde doğrulanmış değil. Tüm 968 alt kümenin tam taramasını eğitimde açmadan önce bu yöntemi gerçek kayıtlar üzerinde bir referans olarak kullanırdım.

## 7. Hangi sonuçla hangi kararı alalım?

| Sıra | Ölçüm | Karar |
| --- | --- | --- |
| 1. Kayıt incelemesi | Aynı başlangıçtaki ilk kare ile takip eden kareleri karşılaştır. Düzenli ve düzensiz başlangıçları ayır. | Zaten istenen düzeyde oluşuyor ve korunuyorsa ilk eğitime değişiklik ekleme. |
| 2. Puanlayıcı doğrulaması | Rastgele, yan yana ama ters yönlü, sıkışık, sadece geçiş anında kesişen ve dağınık gruplar ile bilinen düzgün şekilleri test et. Etiketleri mümkünse iki kişi bağımsız versin. | İnsanların düzensiz dediği sahneler puan alıyorsa önce ölçütü düzelt. |
| 3. Gölge ölçümü | Aynı kaydı ödül vermeden puanla. Uygun saniye, biriken bonus, ortalama ve p95 hesap süresi ile eğitimde karar/saniye değişimini ölç. | Çoğu maçta pencere hiç açılmıyorsa katsayıyı büyütmeden önce başlangıç dağılımı ve eşiği incele. |
| 4. Küçük ödül pilotu | Referans ve yardımcı ödüllü modeli aynı bütçe, başlangıç listesi ve rakiplerle **ayrı eğit**. Mümkünse en az üç bağımsız eğitim seed’i kullan. | Şekil ölçütleri iyileşiyor, görev başarısı ve ayrım kabul edilebilir düzeyde kalıyorsa küçük ödülü tercih et. |
| 5. Mod pilotu | Komutla şekle girme süresi, süreklilik, slot değişimi, başarısız giriş, çıkış gecikmesi ve serbest seçim sıklığı. | Açık komut gereksinimi varsa veya doğrulanmış ödül yeterli olmuyorsa değerlendir. |

**Ana performans tablosu.** Galibiyet, beraberlik ve kayıp oranı, ilk yakınlaşmaya kadar süre, dost çarpışması ve bölüm süresini bonus eklenmemiş sonuçlardan hesaplayalım. Formasyon için düzenli geçirilen uygun sürenin oranı, bunu başaran uçakların oranı, kesintisiz koruma süresi ve farklı şekillerin dağılımını ayrıca tutalım. Uygun pencere bulunmayan maçları sıfır kalite saymayalım. Bunların oranını ayrı gösterelim.

**Karar eşiğini sonuçları görmeden belirleyelim.** Örneğin kabul edilebilir en büyük galibiyet kaybı ve en küçük anlamlı formasyon artışı ekipçe yazılmalı. Maçları aynı başlangıçlara göre eşleştirip farklar için belirsizlik aralığı verelim. Aynı eğitim seed’inin yüzlerce maçı bağımsız eğitim tekrarı sayılmaz. On maçlık bir hücrede tek maç 10 yüzde puan oynatır. Küçük etkiler için mevcut test yalnızca bir ilk kontrol olabilir.

**Mevcut plana etkisi.** 10M ve 20M kayıtlarına bu ölçümler sonradan uygulanabilir. Full/NoNAV aynı ağırlıkla NAV erişimini sınar. Ödülün etkisini öğrenmek için ayrıca eğitim gerekir. Değerlendirme sırasında bonusu kapatmak öğrenilmiş davranışı geri almaz. Ek eğitim veya ablation bu raporla onaylanmış sayılmıyor.

## 8. Hocaya iletilebilecek kısa özet

> Hocam merhaba, mevcut NAV ve angajman yapısında bazı uçakların yan yana uçtuğunu gözlemledik. Bunun başlangıç diziliminden mi yoksa öğrenilmiş koordinasyondan mı kaynaklandığını ayrıca ölçmeyi planlıyoruz. Amacımız uygun durumlarda düzenli yaklaşmayı teşvik etmekse mevcut aksiyon uzayını koruyarak yalnızca başlangıçta ve uzaktayken, toplam değeri sınırlı bir formasyon ödülünü karşılaştırmalı olarak denemeyi öneriyoruz. Raporda beklenen işlev belirli bir formasyona komutla geçiş ve onu koruma ise bunun için ayrı bir kontrol modu tasarlamamız gerekir. Bu ayrım doğrultusunda ilk yaklaşımı deneyip sonuçlarına göre raporu güncellememiz sizce uygun olur mu?

<details>
<summary>Ek · Bölüm 6’daki sentetik deneyi tekrarlamak için JavaScript</summary>

Her satırda uçak sayısı, gürültü ayarı (−1 rastgele) ve sayaçlar yazılır. İlk dokuz sayaç sırasıyla 0, 500 ve 1.000 ft eşiklerinde tam tarama, hiyerarşik ve orta nokta yöntemlerini gösterir. Son üç sayaç 500 ft içinde yerleştirilmiş üçlüyü bulma sayılarıdır. Her deneyde tohum 31’e döner.

```js
function trial(n, jitter, frames=2000) {
  let seed=31;
  const u=()=> (seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296;
  const hits=Array(12).fill(0);
  for(let t=0;t<frames;t++){
    const p=Array.from({length:n},()=>[36000*u(),12000*u()]);
    if(jitter>=0) for(let i=0;i<3;i++)
      p[i]=[14000+4000*i+jitter*(2*u()-1),6000+jitter*(2*u()-1)];
    let trueTree=false, trueAnchor=false;
    const planted=g=>g.length===3 && g.every(i=>i<3);
    const d=(i,j)=>(p[i][0]-p[j][0])**2+(p[i][1]-p[j][1])**2;
    function error(g){
      const q=g.map(i=>p[i]).sort((a,b)=>a[0]-b[0]);
      const x=q.reduce((s,v)=>s+v[0],0)/3, y=q.reduce((s,v)=>s+v[1],0)/3;
      return Math.sqrt(q.reduce((s,[a,b],i)=>s+(a-x-4000*(i-1))**2+(b-y)**2,0)/3);
    }
    let best=Infinity, tree=Infinity, anchor=Infinity;
    for(let i=0;i<n;i++){
      const near=dx=>p.reduce(([val,k],[x,y],j)=>{
        const cost=(x-p[i][0]-dx)**2+(y-p[i][1])**2;
        return (i!==j && cost<val)?[cost,j]:[val,k];
      },[Infinity,-1])[1];
      const a=near(-4000), b=near(4000);
      if(a!==b){
        anchor=Math.min(anchor,error([a,i,b]));
        if(planted([a,i,b])) trueAnchor=true;
      }
    }
    for(let i=0;i<n;i++) for(let j=0;j<i;j++) for(let k=0;k<j;k++)
      best=Math.min(best,error([i,j,k]));
    const groups=p.map((_,i)=>[i]);
    while(groups.length>1){
      let min=Infinity,a,b;
      for(let i=1;i<groups.length;i++) for(let j=0;j<i;j++){
        let max=0;
        for(const x of groups[i]) for(const y of groups[j]) max=Math.max(max,d(x,y));
        if(max<min){min=max;a=i;b=j;}
      }
      groups[b].push(...groups[a]); groups.splice(a,1);
      if(planted(groups[b])) trueTree=true;
      if(groups[b].length===3) tree=Math.min(tree,error(groups[b]));
    }
    if(jitter>=0 && error([0,1,2])<=500){
      hits[9]++;
      if(trueTree) hits[10]++;
      if(trueAnchor) hits[11]++;
    }
    [0,500,1000].flatMap(e=>[best,tree,anchor].map(v=>v<=e)).forEach((v,i)=>hits[i]+=Number(v));
  }
  return hits;
}
for(const n of [5,10]) for(const jitter of [-1,400]) console.log(n,jitter,trial(n,jitter));
```

</details>

## 9. Şablonsuz düzen ölçümü

**Öneri.** Grubu puanlamadan önce belirle. Uçakları düğüm, belli bir süre birbirine yakın ve benzer yönde giden çiftleri kenar kabul et. Bağlı bileşenleri ayrı puanla. Bu sayede zincirin iki ucu uzak olsa da onlu bir hat tek grup olabilir. Bir uçağın iki farklı grubu yanlışlıkla bağlaması hâlâ mümkün. Bağ kurma ve koparmada farklı mesafe eşikleri ve süreklilik denenmeli. Şekil puanını en yükseğe çıkarmak için her karede grupları yeniden bölme.

### Geometri önerisi

Grup merkezini çıkarıp yatay konumları grubun ortalama hareket yönü ve buna dik eksende ifade et. Bu işlem yalnızca ölçüme ait. Her uçağın gruptaki en yakın komşusuna yatay uzaklığı dᵢ, bu uzaklıkların ortalaması m olsun. Ortak yön belirsizse veya m sıfıra yakınsa puan verme.

- **Aralık hatası C** en yakın komşu mesafelerinin popülasyon standart sapmasının m’ye oranı. Büyük ve küçük grupları ortak ölçekte değerlendirir.
- **Simetri hatası E** ileri eksende yansıma, yan eksende yansıma ve merkez çevresinde 180° döndürme işlemleri arasındaki en düşük bire bir eşleme RMSE’sinin m’ye oranı. Her dönüşümde noktaları kendi grubunun orijinal noktalarıyla eşleştir. Bir nokta iki defa kullanılamaz. Simetri eksenindeki noktanın kendisiyle eşleşmesi geçerli.
- **Geometrik puan** için denenen fonksiyon `Q = exp(−(E/0.25)² − (C/0.30)²)`. Katsayılar ilk deneme değerleri. Gerçek uçuşta ayrım, irtifa uyumu ve aynı üyelerin bağıl geometrisini birkaç saniye koruması ayrıca kontrol edilmeli. Yalnızca ölçekten bağımsız Q yeterli değil.

### Sentetik kontrol

Her satırda 1.000 bağımsız kare. Önceden verilmiş tek grubun geometrisi değerlendirildi. Ayrı gruplara bölme, zamansal filtre, ödül ve simülasyon yok. Rastgele konumlar birim karede düzgün dağılımlı. Ortak hareket yönü sabit. Karşılaştırma için ilk yöntemde 0°–175° arasında 5° adımla 36 yansıma ekseni ve 180° dönüş denendi. İkincisinde iki eksen ve aynı dönüş denendi.

| Q ≥ 0,70 olan kareler | 37 dönüşüm | 3 dönüşüm |
| --- | ---: | ---: |
| Rastgele 3 uçak | 239 | 39 |
| Rastgele 4 uçak | 39 | 14 |
| Rastgele 5 uçak | 4 | 3 |
| Rastgele 10 uçak | 0 | 0 |
| Gürültülü 5’li yan yana | 954 | 954 |
| Gürültülü 5’li V | 996 | 996 |
| Gürültülü 5×2 | 974 | 974 |
| Gürültülü 4+4+2 | 833 | 832 |

Tekrar üretim için her yöntemde Bölüm 6’daki üreteci 31 ile başlat. Satırlar arasında tohumu sıfırlamadan sırayla her noktanın yatay ve ileri koordinatları için birer sayı çek. Düzenli şekillerde yatay sıra aralığı bir birim, her eksende ek gürültü ±0,1 birim. V’de ileri koordinat merkezden yatay uzaklığa eşit. 5×2’de sıra derinliği 1,5, 4+4+2’de 1 birim. Tüm sıralar ortalı. Noktalar sıra içinde soldan sağa, sıralar sıfırdan artan ileri koordinata göre üretildi.

**Sınır.** Düzenli zikzak da tam puan alıyor. Aynı aralıklı, birbirinden kopuk iki grup da birleştirilirse yüksek puan alabilir. Asimetrik ama bilinçli bir dizilim düşük puan alabilir. Dolayısıyla bu fonksiyon simetri ve yerel aralık tutarlılığını ölçüyor. Öğrenilmiş koordinasyonun kanıtı sayılmamalı. Uçuş kayıtlarında grup seçimi dahil denenmeden katsayıları ve eşikleri eğitim için sabitlemeyelim.

## 10. Aralık ve yön duyarlılığı

**İnceleme sonucu.** Bölüm 9’daki en yakın komşu değişim katsayısı, sıra derinliği ve yatay aralık bağımsızken simetrik bir V’yi düşük puanlayabiliyor. Örneğin altılı V’de yatay aralık 3.000 ft, sıra derinliği 6.000 ft olursa ortadaki iki uçağın en yakın mesafesi 3.000 ft, diğer dördünün yaklaşık 6.708 ft. Simetri hatası sıfır olsa da C ≈ 0,319 ve Q ≈ 0,322 çıkıyor.

Her şekil için yatay aralığı 2.000–6.000 ft, derinliği 3.000–9.000 ft aralığında 100 ft artışla taradım. Her satır 41 × 61 = 2.501 sentetik kare içeriyor. Aşağıdaki değerler Q < 0,70 olan **kare sayıları**. Eşik yalnızca karşılaştırma için kullanıldı.

| Düzen | İlk C | İlk C, payda 0,30 yerine 0,60 | İki eksende ayrı aralık ölçümü |
| --- | ---: | ---: | ---: |
| 6’lı Box (3×2) | 0 | 0 | 0 |
| 5’li V | 243 | 0 | 0 |
| 6’lı Triangle (1+2+3) | 1.351 | 595 | 0 |
| 6’lı V | 1.833 | 431 | 0 |

**Aday ölçüm.** Her eksende izdüşümleri küçükten büyüğe sırala. Her yeni nokta son kümenin ilk noktasından 0,2 m’den uzaktaysa yeni küme aç. Buradaki m, grubun ortalama en yakın komşu mesafesidir. Kümelerin ortalamaları arasındaki ardışık farkların popülasyon standart sapmasını ortalamalarına böl. Üçten az kümede karşılaştırılacak iki aralık bulunmadığından o ekseni cezalandırma. `C_yeni = max(C_yan, C_ileri)` kullan. E ve diğer katsayılar aynı. Bu yöntem şablon aramıyor, fakat düzenli satır ve sütunları tercih ediyor.

### Kusursuz şekiller dışındaki kontroller

| Q < 0,70 olan kare sayısı | İlk C, ±200 ft | Yeni C, ±200 ft | İlk C, ±400 ft | Yeni C, ±400 ft |
| --- | ---: | ---: | ---: | ---: |
| 6’lı Box | 6 | 1 | 482 | 686 |
| 5’li V | 262 | 0 | 323 | 217 |
| 6’lı Triangle | 1.396 | 140 | 1.641 | 1.263 |
| 6’lı V | 1.852 | 0 | 1.979 | 275 |

Gürültü her noktanın iki koordinatına bağımsız, eşit dağılımla eklendi. Her genlik için Bölüm 6’daki üreteç 31 ile başladı. Dış döngü yatay aralık, iç döngü derinlik. Şekiller tablo sırasıyla, noktalar Box ve Triangle’da ilk sıradan başlayarak sıra içinde soldan sağa, V’lerde soldan sağa üretildi. Triangle sıraları ortalı, V kollarında her adım bir yatay aralık ve bir sıra derinliği. Gürültü önce yan, sonra ileri eksene eklendi.

**Yön duyarlılığı.** Şekli sabit hareket eksenine göre 5° döndürüp gürültüyü kaldırınca her iki ölçümde de iki V ve Triangle satırlarının tümü eşik altında kaldı. Sadece C’yi değiştirmek bu sorunu çözmüyor. Yeni C ile −5°, 0°, +5° düzeltmelerinin en iyisini seçmek tam 5° sapmayı düzeltti, ancak Bölüm 9’daki 1.000 rastgele üçlüde eşik üstü eşleşme 36’dan 86’ya çıktı. Bu nedenle açı aralığını genişletme kararı alınmadı.

**Sonraki kontrol.** Aynı üyelerin hareketli kayıtlarında ölçümü tekrarla. Gruplama sırasında iki grubu geçici olarak birleştiren tek uçak ve uzun bir hattı ayrı test et. Sadece gürültüsüz örneklere bakarak ölçütü veya ödül katsayısını kesinleştirme. Bu bölümdeki deneyler geometri üzerindedir, eğitim ve uçuş simülasyonu sonucu içermez.
