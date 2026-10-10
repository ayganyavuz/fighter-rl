# Observation Design (multi-agent, v2) — DRAFT

Status: taslak, onay bekliyor. Kod yazılmadı. Kaynaklar: `inputs.pdf` (1v1 için 45 girdilik yeni ölçek), `TEAM_ENGAGEMENT.md` (aşamalar).

## Kararlar (konuşuldu)

- 1v1 gözlem ölçeği `inputs.pdf` ile yeniden tanımlanıyor: 28 -> 45 girdi/kare.
- Eski checkpoint'ler eski gözlem uzayında kalır (Stage 1.5 rakipleri); env gözlem sürümünü (`obs_version`) ajan başına seçebilmeli.
- Hedef, meta policy'nin atadığı "designated target" olarak **sabit bir slotla** (slot 0) verilir, bayrakla değil. 1v1'de slot 0 tek düşmandır.
- Diğer düşmanlar ve dostlar ek slotlardır; tüm düşmanlar hedefle **aynı özellik kümesini** kullanır (hedef değişince süreksizlik olmasın).
- Boş slot: sıfır + geçerlilik bayrağı (sıfır tek başına "yok" ile "tam önümde" arasında belirsiz).
- Temporal stack: lag'ler `(100, 50, 2, 1, 0)`, yani `{t, t-1, t-2, t-50, t-100}` (t-3 çıkarıldı). Kendi durumu ve hedef bloğu lag alır; diğer düşman ve dostlar yalnızca `t`.

## Boyut

| Blok | Özellik | Kare | Girdi |
|---|---|---|---|
| Kendi durumu | 23 (A 12 + B 5 + C 4 + F 2) | 5 | 115 |
| Hedef (slot 0) | 22 (D 18 + E 4) | 5 | 110 |
| Diğer düşman 1, 2 | 22 | 1 | 44 |
| Dost 1, 2 | 10 | 1 | 20 |
| Geçerlilik bayrakları | hedef + 2 düşman + 2 dost | 1 | 5 |
| **Toplam** | | | **294** |

Karşılaştırma: Exp 12.3.4 = 168 girdi. Uygulama: `tasks/dogfight_sf_scratch/observation.py` (bayraklar: hedef, düşman 1-2, dost 1-2).

## Kendi durumu (23)

A: norm_alt, log_alt, norm_vc, norm_mach, roll_sin, roll_cos, norm_pitch, norm_p, norm_q, norm_r, norm_climb, norm_tti
B: norm_alpha, norm_beta, norm_g, norm_qbar, norm_thrust
C: elev, ail, rud, thr
F: norm_my_energy, norm_delta_energy (rakibe göre; hedefle hesaplanır)

Ölçek sabitleri `inputs.pdf`'te. `norm_opp_energy` kaldırıldı (my_energy - delta_energy'e eşit).

## Hedef bloğu ve diğer düşmanlar (22)

D: norm_distance, log_distance, norm_delta_alt, log_delta_alt, off_x, log_off_x, off_y, log_off_y, norm_ata, norm_aa, los_x, los_y, los_z, opp_dir_x, opp_dir_y, opp_dir_z, closure_rate, ata_rate
E: norm_opp_vc, opp_roll_sin, opp_roll_cos, norm_opp_pitch

Slot 1-2: hedef hariç en yakın 2 düşman, mesafeye göre sıralı. Hedef değiştiğinde slot 0 yeni hedefe geçer, eski hedef mesafesine göre slot 1-2'ye düşebilir.

## Dost slotları (10)

los_x, los_y, los_z, log_distance, closure_rate, opp_dir_x, opp_dir_y, opp_dir_z, norm_opp_vc, log_delta_alt. Amaç: çarpışma önleme ve konum farkındalığı. Silah geometrisi özellikleri (ata, aa, ata_rate, off_x/y, opp_roll/pitch) yok. Çarpışmaya kalan süre (ttc) eklenmedi; ağ log_distance + closure_rate'ten kendi çıkarır. Mesafeye göre sıralı, en yakın dost slot 1.

## Açık sorular

1. Hedef kopyası: hedef aynı zamanda mesafe sıralı ek slotlarda da görünsün mü, yoksa hariç mi? (şu an: hariç)
2. Sensör gürültüsü: ham ölçüme mi (türevler/oranlar ondan hesaplanır) türetilmiş girdiye mi uygulanacak? `ata_rate`, `closure_rate`, `norm_tti` gürültüyü büyütür; mevcut `sensors.py` 24 eski girdiye göre tanımlı.
3. Hedefin nasıl verileceği (meta policy çıktısı: indeks mi, hedef kimliği mi) — Stage 2 ile birlikte.
4. Lag kümesinin ablation'ı (t-3 çıkarılması, t-1/t-2 gereksizliği) ilk eğitimden sonra.
5. `norm_mach` (kaldırmaya en yakın aday) ve `off_x/log_off_x` tutulacak mı.
6. `widen_seed.py`: sütunlar kare kare serpiştirildiği için 1v1 -> 2v2 geçişinde yeni slotları sona eklemek için sütun eşlemesi genelleştirilmeli.
