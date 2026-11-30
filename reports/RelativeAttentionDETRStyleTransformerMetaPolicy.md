# Relative-Attention DETR-Tipi Transformer Meta Policy (Exp 27)

Durum: tasarım onaylandı (2026-11-30). İlgili dokümanlar: `EXPERIMENTS.md` (Exp 26 & Exp 27), `META_POLICY_DESIGN.md` (Stage 2 vizyonu), `TEAM_TRAINING_DESIGN.md` (düşük seviye takım eğitimi), `trajs/README.md` (yörünge temsilleri ve `SplineFollower`).

---

## 1. Amaç ve Motivasyon

Bu doküman, `1v1`'den `10v10`'a kadar (ve mimari olarak $N, M$ sınırsız) hava muharebesi senaryolarında mavi takımı 1 Hz frekansta yöneten merkezi komutanın (**Meta Policy / Commander**) tasarımını tanımlar.

Komutan, her canlı mavi uçağa iki ana görevden birini atar:
- **Engage (`0..9`):** Belirli bir canlı kırmızı uçağa saldırı — donmuş düşük seviye takım politikası (**Exp 25 T4**, deterministik) tarafından uçurulur.
- **Navigation (`10`):** Sürekli parametrelerle tanımlanan bir **Dubins + hedef hız (`V_plan`)** yörüngesi — kural tabanlı **`SplineFollower`** (AMLB uçuş katmanı, `shoot=False`) tarafından uçurulur.

### Neden Exp 26'dan bu mimariye geçiyoruz?
Exp 26'da (`exp26_transformer` ve `exp26_deepsets`, 10M karar, ~%82–83 stokastik eğitim kazanma oranı) dört yapısal darboğaz tespit edildi:
1. **`pairs` darboğazı:** `(mavi, kırmızı)` ikili özellikleri (`ata_b`, `ata_r`, kapanma hızı, `is_current_target`, `on_target`, `kill_ctr`) transformer'a **hiç girmiyordu**; yalnızca encoder sonrası Pointer MLP görüyordu. Bu yüzden transformer katmanları atamalar, kill sayaçları veya tehdit açıları üzerinde çok-adımlı muhakeme yapamıyor, DeepSets ile başa baş kalıyordu.
2. **Dost çarpışma körlüğü:** Gözlemde mavi–mavi ikili mesafe/kapanma bilgisi yoktu ve `cmd/blue_friendly_collisions` her iki kolda da **~0.10/bölüm** (yaklaşık her 10 bölümde 1 dost çarpışması) düzeyinde platoda kaldı.
3. **Kör kırmızı rakipler:** Exp 26'daki `E24.3@50M` ve `bots` takımları dostlarını görmediği için `cmd/red_friendly_collisions` ~0.36–0.40/bölüm seviyesindeydi (Exp 25'teki kör kırmızıları birbirine çarptırma exploit'i açıktı).
4. **Sadece hedef atama:** Uçaklara taktik konumlanma (flank, irtifa alma, uzaklaşma / disengage, enerji toplama) emri verilemiyordu.

---

## 2. Gözlem Uzayı

Her karar adımında (1 s) tüm kinematik büyüklükler **canlı mavilerin ağırlık merkezi (`centre`), dairesel ortalama heading'i (`hdg`), ortalama irtifası (`alt_b`) ve ortalama spesifik enerjisi (`e_b`)** çerçevesine dönüştürülür. Böylece gözlem savaşın mutlak konumundan ve pusula yönünden bağımsızdır.

Gözlem 4 bloktan oluşur (toplam `OBS_DIM = 20×14 + 10×11×10 + 10×10×4 + 20 = 1800` float32):

### 2.1. Uçak Token'ları — `tokens (20 × 14)`
İlk 10 slot mavi (`0..9`), sonraki 10 slot kırmızı (`10..19`). Ölü veya olmayan slotlar tamamen `0` olup attention maskesiyle kapatılır.

| İndeks | Özellik | Açıklama |
|---|---|---|
| 0 | `is_blue` | `1.0` mavi, `0.0` kırmızı |
| 1 | `alive` | `1.0` canlı |
| 2 | `fwd / 1e5` | Mavi ortalama heading ekseninde ileri konum (ft) |
| 3 | `right / 1e5` | Sağa konum (ft) |
| 4 | `(alt - alt_b) / 2e4` | Göreli irtifa (ft) |
| 5 | `alt / 4e4` | Mutlak irtifa (ft) |
| 6 | `sin(psi - hdg)` | Göreli heading sin |
| 7 | `cos(psi - hdg)` | Göreli heading cos |
| 8 | `theta / (π/2)` | Pitch açısı |
| 9 | `vc_kts / 1000` | Hava hızı (KCAS) |
| 10 | `(energy - e_b) / 3e4` | Göreli spesifik enerji |
| 11 | `phi / π` | Roll (yatış) açısı |
| 12 | `is_navigating` | Mavi bir önceki kararda Navigation (`10`) mı seçti (`0/1`; kırmızılarda `0`) |
| 13 | `task_age` | Mavinin mevcut hedef/görevde aralıksız geçirdiği süre (normalize, örn. `min(s, 60) / 60`; kırmızılarda `0`) |

### 2.2. Mavi–Kırmızı İkili Özellikleri — `E_br (10 × 11 × 10)`
İlk 10 sütun (`j = 0..9`) canlı `(mavi i, kırmızı j)` çiftleri için 10 özellik taşır; 11. sütun (`j = 10`, `[NAV]` adayı) sıfırdır:

1. `d / 1e5` (lineer mesafe, ft)
2. `log(d / 1000) / 5` (log mesafe)
3. `ata_b / π` (mavinin burnunun kırmızıya açısı)
4. `ata_r / π` (kırmızının burnunun maviye açısı)
5. `closure / 2000` (kapanma hızı, ft/s, pozitif = yaklaşıyor)
6. `(alt_r - alt_b) / 2e4` (irtifa farkı)
7. `is_current_target` (mavi `i`'nin mevcut hedefi kırmızı `j` mi: `0/1`; Navigation'daki mavi için tüm sütunlar `0`)
8. `on_target[r] / 5` (kırmızı `j`'yi şu an hedefleyen canlı mavi sayısı; Navigation'daki maviler sayılmaz)
9. `kill_ctr[b → r] / 5` (mavinin kırmızı üzerindeki kill sayacı)
10. `kill_ctr[r → b] / 5` (kırmızının mavi üzerindeki kill sayacı)

### 2.3. Mavi–Mavi İkili Özellikleri — `E_bb (10 × 10 × 4)`
Her canlı `(mavi i, mavi j)` çifti için (`i == j` köşegeni `0`):
1. `d / 1e5` (mesafe)
2. `log(d / 1000) / 5` (log mesafe)
3. `closure / 2000` (kapanma hızı, ft/s)
4. `(alt_j - alt_i) / 2e4` (irtifa farkı)

### 2.4. Maskeler — `(20)`
- `blue_present (10)`: canlı mavi maskesi (`0/1`)
- `red_alive (10)`: canlı kırmızı maskesi (`0/1`)

---

## 3. Aksiyon Uzayı ve Alt Seviye Arayüzü

Komutan her `decision_steps = 15` ortam adımında (**1 s**, 15 Hz simülasyonda) karar verir.

### 3.1. Hibrit Aksiyon
Her mavi slotu `i ∈ {0..9}` için:
- **Ayrık aksiyon (`a_disc[i] ∈ {0..10}`):**
  - `0..9`: Kırmızı `j`'ye **Engage**
  - `10`: **Navigation**
- **Sürekli aksiyon (`a_cont[i] ∈ [-1, 1]^5`, yalnızca `a_disc[i] == 10` olduğunda kullanılır):**

| İndeks | Parametre | Fiziksel Aralık | Not |
|---|---|---|---|
| 0 | `range` | Dubins `R_RANGE` (`trajs/reps.py`) | Hedef nokta mesafesi (egosantrik) |
| 1 | `az` | Dubins `AZ` | Uçağın anlık hız vektörüne göre yatay yön |
| 2 | `el` | Dubins `DUB_EL` | Hedef irtifa `[6000, 35000] ft` bandına kırpılır |
| 3 | `dpsi` | `[-120°, +120°]` | Hedef baş açısı ofseti (gereksiz 360° CCC döngülerini azaltır) |
| 4 | `V_plan` | `[500, 1200] ft/s` TAS | Hedef hava hızı (autothrottle komutu) |

### 3.2. Alt Seviye Yürütme Kuralları
- **`a_disc[i] ∈ {0..9}` (Engage):**
  - `env.commander_targets[b] = red[j]` (ölü kırmızı seçilirse en yakın canlı kırmızıya düşer).
  - Uçağı donmuş **Exp 25 T4** (deterministik) 15 adım boyunca uçurur.
  - Hedef değiştiyse (veya Navigation'dan Engage'e geçildiyse) o mavinin 5-karelik hedef geçmişi sıfırlanır.
- **`a_disc[i] == 10` (Navigation):**
  - O mavinin atanmış hedefi yoktur (`is_current_target = 0`, eski hedefindeki `on_target` sayısı 1 azalır).
  - Uçağın o anki konum ve hız vektöründen taze bir **Dubins** yörüngesi üretilir (dönüş yarıçapı `max(V_me, V_plan)` hızına göre hesaplanır; hedef irtifa `[6000, 35000] ft` bandına kırpılır).
  - Uçağı **`SplineFollower(rep="dubins", shoot=False)`** 15 adım boyunca uçurur; gaz kanalı `V_plan` P-kontrolcüsü ile sürülür, AMLB dalış kurtarması (dive recovery) aktif kalır.
  - `is_navigating = 1` olur; bir önceki saniye de `10` seçilmişse `task_age` artar, aksi halde sıfırlanır.

---

## 4. Mimari: Saf Relative-Attention DETR

Tüm ağ permütasyon-equivariant'tır, token'lara kimlik/sıra gömmesi verilmez ve $N, M$ takım boyutlarından bağımsızdır. Varsayılan boyutlar: **`d = 64`, `4 head` (`head_dim = 16`), `2` Encoder + `3` Decoder katmanı (~280k parametre)**.

### 4.1. Genel Veri Akışı

```text
  tokens_blue (B, 10, 14) ──┐
                            ├─ Linear(14→64) ─▶ (B, 20, 64) ──┐
  tokens_red  (B, 10, 14) ──┘                                 ├─ concat ─▶ X_0 (B, 21, 64)
  [NAV] token (1, 64) [nn.Parameter] ─────────▶ (B,  1, 64) ──┘
                                                                      │
                                                                      ▼
                                               ┌──────────────────────────────────┐
                                               │  ENCODER (2 katman, Pre-LN)      │
                                               │  Self-Attention (21×21, pad mask)│
                                               │  + FFN (64→128→64)               │
                                               └──────────────────┬───────────────┘
                                                                  │
                                  ┌───────────────────────────────┼───────────────────────┐
                                  ▼                               ▼                       ▼
                          M_blue (B,10,64)                M_red (B,10,64)          M_nav (B,1,64)
                            (= Z_0)                               └───────────┬───────────┘
                                  │                                           ▼
                                  │                                 M_cand (B,11,64)
                                  ▼                                           │
               ┌──────────────────────────────────────────────────────────────┤
               │  DECODER (3 katman, Pre-LN, d=64, 4 head)                    │
               │                                                              │
               │  1. Relative Self-Attention  (Mavi ↔ Mavi,  10×10, E_bb K+V) │
               │  2. Relative Cross-Attention (Mavi → Cand,  10×11, E_br K+V) │
               │  3. FFN (64→128→64)                                          │
               └──────────────────────────┬───────────────────────────────────┘
                                          ▼
                                  Z_out (B, 10, 64)
                   ┌──────────────────────┼──────────────────────┐
                   ▼                      ▼                      ▼
        Ayrık Logit Kafası     Sürekli Nav Kafası          Critic Kafası
     Q(Z_out)·(K(M_cand)       MLP(64→64→5) + log_std   mean(Z_out)+mean(M_red)
        + W_ke(E_br))/√64        → μ, σ (B, 10, 5)       → MLP(128→64→1)
        → logits (B, 10, 11)    (mask: a_disc == 10)          → V(s) (B,)
```

### 4.2. Encoder (`2` Katman, Standart Pre-LN Self-Attention)
- **Girdi:** `20` uçak token'ı (`Linear(14 → 64)`) + `1` öğrenilebilir `[NAV]` token'ı = `21` token.
- **Maske:** Ölü/boş uçak slotları `True` (maskeli). Canlı uçaklar ve `[NAV]` her zaman `False` (açık) — bu sayede tüm uçakların öldüğü terminal gözlemde bile `NaN attention` oluşmaz.
- **Görev:**
  - `M_red`: Kırmızılar Decoder'da bir daha güncellenmeyeceği için kendi taktik bağlamlarını (kol yapısı, izolasyon, enerji, karşısındaki maviler) bu 2 katmanda oluşturur.
  - `M_blue`: Mavilerin ilk saha farkındalığını oluşturur (`Z_0`).
  - `M_nav`: Tüm sahneye attend ederek *"şu anki savaş navigasyon/konumlanma aşamasında mı, yoksa yakın it dalaşında mı?"* bağlamını toplar.

### 4.3. Decoder (`3` Katman, Relative-Attention `K + V`)
Her decoder katmanı şu 3 alt bloktan oluşur (Pre-LN + residual):

1. **Relative Self-Attention (`Mavi ↔ Mavi`, `10 × 10`):**
   - `Q = W_q(LN(Z))`
   - `K_ij = W_k(LN(Z))[j] + W_{ke,bb}(E_bb[i, j])`
   - `V_ij = W_v(LN(Z))[j] + W_{ve,bb}(E_bb[i, j])`
   - Ölü/boş maviler `-∞` maskeli.
   - *İşlevi:* Maviler hem birbirlerinin güncel karar yönelimlerini görür (rol paylaşımı / çakışma çözümü), hem de `E_bb` üzerinden dost mesafe ve kapanma riskini doğrudan okur.

2. **Relative Cross-Attention (`Mavi → [M_red, M_nav]`, `10 × 11`):**
   - `Q = W_q(LN(Z))`
   - `K_ij = W_k(LN(M_cand))[j] + W_{ke,br}(E_br[i, j])`
   - `V_ij = W_v(LN(M_cand))[j] + W_{ve,br}(E_br[i, j])`
   - Ölü/boş kırmızılar `-∞` maskeli; `[NAV]` (`j = 10`) her zaman açık.
   - *İşlevi:* Her mavi, kendi query'sine göre koşullandırılmış şekilde (Shaw et al. Relative Attention) hem düşmanların durumunu hem de `(i, j)` ikili geometrisini / kill sayacını / mevcut hedef durumunu çeker.

   **Neden düz bias yerine `Key + Value`?**
   $$\text{score}(i, j) = \frac{q_i \cdot (k_j + W_{ke}\, e_{ij})}{\sqrt{d_h}} = \frac{q_i \cdot k_j}{\sqrt{d_h}} + \frac{q_i \cdot (W_{ke}\, e_{ij})}{\sqrt{d_h}}$$
   Düz bias $e_{ij}$'ye query'den bağımsız sabit bir sayı eklerken, `Key`'e eklenen $W_{ke} e_{ij}$ terimi $q_i$ ile çarpılır: ofansif durumdaki mavi `ata_b` ve `kill_ctr[b→r]` bileşenlerini, savunmadaki mavi `ata_r` ve `kill_ctr[r→b]` bileşenlerini öne çıkarabilir. `Value` tarafındaki $W_{ve} e_{ij}$ ise bu bilginin `Z_blue`'ya taşınıp bir sonraki katmanın Self-Attention'ında dostlarla paylaşılmasını sağlar.

3. **FFN:** `Linear(64 → 128) → ReLU → Linear(128 → 64)`.

**3 katmanın taktik akışı:**
- *Katman 1:* Her mavi `E_br` ve `E_bb` üzerinden hedefleri, tehditleri ve yakın dostları çeker.
- *Katman 2:* Maviler Self-Attention'da birbirlerinin 1. katmandaki yönelimlerini görüp çakışmaları ve görev paylaşımını (`Engage` vs `Nav`) çözer.
- *Katman 3:* Nihai hedef skorları ve 5'li Dubins parametreleri netleşir.

### 4.4. Çıkış Kafaları
1. **Ayrık Logit Kafası `(B, 10, 11)`:**
   Ayrı Pointer MLP olmadan doğrudan Relative Dot-Product:
   $$\text{logit}(i, j) = \frac{(W_{qa} Z_{\text{out}}[i]) \cdot \big(W_{ka} M_{\text{cand}}[j] + W_{kea} E_{br}[i, j]\big)}{\sqrt{64}}$$
   Ölü kırmızılar `-1e9` ile maskelenir; ölü/boş mavilerde yalnızca slot `10` açık bırakılır (sabit tek seçenek → 0 entropi, 0 gradyan).
2. **Sürekli Navigation Kafası `(B, 10, 5)`:**
   `MLP(64 → 64 → 5)` (son `Linear` katmanı küçük `gain = 0.01` ortogonal başlatma) → ortalama $\mu_i \in \mathbb{R}^5$, öğrenilebilir durumdan bağımsız `log_std` (`5` parametre, `[-2.0, 0.5]` aralığında kırpılı). Ortama gönderilirken `[-1, 1]` aralığına kırpılır.
3. **Critic / Value Kafası `(B,)`:**
   Canlı mavilerin `Z_out` ortalaması (`64`) + canlı kırmızıların `M_red` ortalaması (`64`) → `MLP(128 → 64 → 1)` → tek skaler `V(s)`.

---

## 5. Koşullu Hybrid PPO ve Sample Factory Entegrasyonu

Standart `Tuple([Discrete, Box])` dağılımı kullanılmayan sürekli aksiyonları maskelemediği için özel bir koşullu `ActionDistribution` kullanılır:

1. **Koşullu `log_prob`:**
   $$\log \pi(a \mid s) = \sum_{i \in \text{alive}} \Big( \log \pi_{\text{disc}}(a_{\text{disc},i} \mid s) + \mathbb{I}[a_{\text{disc},i} = 10] \cdot \log \pi_{\text{cont}}(a_{\text{cont},i} \mid s) \Big)$$
   Engage (`0..9`) seçen mavilerin sürekli kafası PPO ratio'suna ve gradyanına **hiç girmez**.
2. **Entropi Dengesi (Hybrid Entropi Tuzağına Karşı):**
   `11`'li ayrık dağılımın entropisi ~`1–2`, `5` boyutlu Gaussian'ın entropisi ~`5–7` civarındadır. Sürekli entropi `I[a == 10]` ile ödüllendirilirse ajan sırf bedava entropi bonusu için `10` (Navigation) seçmeye kayar. Bu yüzden **`ent_coef = 0.003` yalnızca ayrık entropi `H_disc`'e uygulanır**; sürekli kafada entropi bonusu yoktur (`log_std` alt sınırı `-2.0` ile çökme engellenir).
3. **PPO Hiperparametreleri (Sample Factory, senkron):**
   `256` env × `64` karar = `16,384` karar/güncelleme, `batch_size = 4096`, `4` epoch, `lr = 3e-4`, `gamma = 0.995` (1 s karar başına), `gae_lambda = 0.95`, `clip_ratio = 0.2`, `max_grad_norm = 0.5`, toplam `10M` karar.

---

## 6. Rakipler, Ödül Fonksiyonu ve Metrikler

### 6.1. Kırmızı Rakipler (Seçenek A — Yalnızca Takım-Farkında Rakipler)
Her bölümde eşit olasılıkla:
- **`T4`** (`e25_t4_final.pt`, `kind: league`)
- **`T3`** (`e25_t3_final.pt`, `kind: league`)
- **`E22@100M`** (`e22_100M.pt`, `kind: league`)

Tamamı takım girişleri açık (dostlarını görerek) ve ortamın kural tabanlı 10–20 s hedef atayıcısıyla uçar. Kör rakipler (`E24.3@50M`, `bots`) eğitimden çıkarılır, yalnızca değerlendirmede ayrı raporlanır.

Takım boyutları ve başlangıçlar Exp 26 ile aynıdır: her iki taraf bağımsız olarak `%80` olasılıkla `1–6`, `%20` olasılıkla `7–10`; Exp 25 başlangıç karışımı (`formation 40 / pairs 40 / energy 20`, taktik formasyonlar), presented-area kill kuralı, 200 ft eğitim / 50 ft değerlendirme swept çarpışma yarıçapı.

### 6.2. Ödül Fonksiyonu
- Kırmızı kayıp (vurulma, crash, çarpışma): **`+1.0`**
- Mavi kayıp: **`-1.0`**
- **Mavi dost çarpışması ek cezası:** **`-1.0`** (2 mavi kaybı `-2.0` + ek `-1.0` = toplam **`-3.0`**)
- Bölüm sonu: Win **`+2.0`**, Loss **`-2.0`**, Timeout **`-1.0`**

### 6.3. İzlenecek Metrikler
Exp 26'daki tüm `cmd/*` metriklerine ek olarak:
- `cmd/nav_share`: canlı mavi kararlarının yüzde kaçı `10` (Navigation)
- `cmd/nav_age_mean`: kesintisiz Navigation süresi (s)
- `cmd/target_switch_rate`: Engage'deki mavilerin saniyede hedef değiştirme oranı

---

## 7. Değerlendirme ve Ablasyon Planı

Deterministik `eval_team` (eşleştirilmiş başlangıçlar, `1v1`–`10v10`, 50 ft çarpışma yarıçapı) üzerinde şu 5 yapı yan yana kıyaslanır:
1. **Rule-based T4** (taban çizgisi)
2. **Exp 26 Transformer** (hedef atama, pointer MLP)
3. **Exp 26 DeepSets**
4. **Exp 27 DETR-Nav** (tam sistem)
5. **Exp 27 DETR-Nav (Navigation maskeli ablasyon)** — `10` seçeneği değerlendirmede kapatılarak Navigation'ın tek başına net katkısı ölçülür.

Sonuçlar takım-farkında rakipler (`T4`, `T3`, `E22@100M`) ve kör rakipler (`E24.3@50M`, `bots`) için **ayrı ayrı** raporlanır.

### Birim Test Kontrol Listesi (Uygulama Öncesi/Sırası)
- **Permütasyon equivariance:** Mavi ve kırmızı slot permütasyonlarında hem ayrık logit'lerin hem de `P=5` sürekli çıktıların birebir permüte olması, `V(s)`'nin değişmemesi.
- **Maske & terminal güvenliği:** Ölü/boş slotların ve tüm uçakların öldüğü terminal gözlemin `NaN` üretmemesi; ölü mavilerin entropi/gradyan eklememesi.
- **Koşullu PPO maskesi:** `a_disc[i] != 10` iken sürekli kafaya sıfır gradyan gitmesi ve entropi bonusunun `H_cont`'tan bağımsız olması.
- **Dubins + `V_plan` güvenliği:** Uç değerlerde (`[-1, 1]^5`) hedef irtifanın `[6000, 35000] ft` içinde kalması ve `SplineFollower`'ın `V_plan ∈ [500, 1200] ft/s` ile kararlı uçması.
