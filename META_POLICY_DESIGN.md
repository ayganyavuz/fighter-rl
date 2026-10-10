# Meta Policy Design (Stage 2) — DRAFT

Status: taslak, onay bekliyor. Kod yazılmadı. İlgili: `TEAM_ENGAGEMENT.md` (aşamalar), `OBSERVATION_DESIGN.md` (düşük seviye gözlem).

## Rol

Tek bir merkezi meta policy, NvM durumunda bir takımın tüm uçaklarını yönetir. Her dost uçağa üç görevden birini atar:

1. Formation (kontrol algoritması)
2. Navigasyon (kontrol algoritması)
3. Engagement (düşük seviye RL politikası, atanmış hedefle)

Görev geçişinde uçağın kontrolü önceki kontrolcünün elinden alınıp yenisine verilir. N ve M bölümler arasında (ve gerekirse bölüm içinde) dinamiktir.

## Eylem uzayı

Her dost uçak için:

- `görev ∈ {formation, navigasyon, engagement}`
- `hedef ∈ düşman kimlikleri` — yalnızca engagement seçilince anlamlı, diğer görevlerde maskelenir.
- Formation / navigasyon parametreleri (lider, waypoint): **açık**, aşağıda.

Düşman kimliği bölüm boyunca sabittir (`enemy_0`, `enemy_1`, ...). Env, hedefi o uçağın düşük seviye gözleminde **slot 0**'a yazar; diğer iki düşman slotu hedef hariç en yakın 2 düşmandır. Düşük seviye politika hedef kimliğini görmez. Hedef en yakın üçte olmak zorunda değildir. Aynı hedefe birden fazla uçak atanabilir.

## Mimari (öneri)

Varlık token'ları + self-attention + pointer çıkışı.

1. **Girdi:** her uçak (dost ve düşman) bir token. Özellikler ortak referans çerçevesinde: konum (takım merkezine göre), yön (sin/cos), hız, irtifa, enerji, canlı mı, takım. Önceki atama bir bayrak olarak dost token'ına eklenir (hedef titremesini azaltmak için). Boş/ölü token'lar maskelenir. Token'lara kimlik gömmesi yok.
2. **Kodlayıcı:** küçük transformer, 2 katman, gömme 64, 4 kafa (~100k parametre), pre-LN.
3. **Görev kafası:** her dost token'ından 3 logit.
4. **Hedef kafası (pointer):** her dost için tüm düşman token'larına skor, ölü/olmayanlar maskeli, softmax. Çıktı boyutu M'den bağımsız. Skor = `MLP([dost_gömme, düşman_gömme, ikili_geometri])`; ikili geometri düşük seviye gözlemdeki D+E bloğu (ata, aa, log_distance, closure_rate, los, ...), aynı gözlem fonksiyonu yeniden kullanılır.
5. **Değer:** token çıktılarının birleştirilmiş (pool) hali -> tek takım değeri.

RNN yok: meta tam durumu görüyor (merkezi). Kısmi gözlem kararlaştırılırsa GRU eklenir.

Baseline: aynı eğitim DeepSets benzeri yapıyla (token'lar ayrı kodlanır, ortalama/maksimum ile birleşir; hedef kafasındaki ikili geometri aynı). Transformer'ın ek kazancı ölçülür.

## Eğitim

- Düşük seviye politikalar donmuş. Meta ortamı Sample Factory'ye tek ajanlı (komutan) görünür; düşük seviye ve rakip takım ortamın içindedir.
- Meta her K env adımında bir karar verir (K hiperparametre; minimum bekleme süresi opsiyonel).
- Her bölümde N ve M rastgele çekilir (dengesiz kombinasyonlar dahil).
- Ödül: takım düzeyi (kazanma/kaybetme + kayıplar); ayrıntı açık.

## Düşük seviye eğitimde hedef atayıcısı (Stage 1.6 / 1.7)

Meta henüz yokken 2v2 ve 3v3 IPPO sırasında hedefler rastgele ama süreklilikle atanır (belirli sıklıkla değişir; mesafe, tehdit, rastgele karışımı). Amaç: meta'nın ileride vereceği hedef dağılımını (uzak, arkadaki, mid-fight değişim) düşük seviye politikanın görmüş olması.

## Altyapı notu

`DogfightPolicyNet` (SB3 MlpPolicy kopyası) bu mimariyi taşımaz. Özel model ve özel eylem dağılımı (görev + pointer) gerekir. Sample Factory özel kodlayıcıları destekler ama değişken uzunluklu pointer çıktısı mevcut `model.py`'yi aşar. Ayrı tasarım onayı gerekir.

## Açık sorular

1. Meta kısmi gözlemle mi (sensör gürültüsü, algılama menzili) tam durumla mı çalışacak? (RNN kararı buna bağlı)
2. Rakip takımı kim yönetecek: başka bir meta policy (self-play) mi, kural tabanlı (en yakın düşmanı hedefle) mi?
3. Vurulan uçak sahneden mi çıkar, bölüm mü sürer? Hedef ölürse meta yeniden atama yapar; düşük seviye bu arada ne yapar?
4. Ofansif/WEZ ödülü yalnızca hedef üzerinde mi, her düşmanda mı? Tehdit (savunma) cezası hedef dışı düşmanlar için de geçerli olmalı gibi.
5. Meta karar sıklığı K ve minimum bekleme süresi.
6. Formation ve navigasyon parametreleri (lider, waypoint) kim veriyor?
7. Meta ödülünün tam tanımı (takım düzeyinde kazanma + kayıp cezası, ek şekillendirme).
8. Görev geçişlerinde kontrolcü devri sırasında durum süreksizliği (ör. engagement -> formation).
