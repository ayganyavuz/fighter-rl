"""
eval_matchups.py --report-dir'nin ürettiği tasks/dogfight_sf_scratch/eval_results/*.txt dosyalarını
senaryo bazlı (RANDOM/NEUTRAL/OFFENSIVE/DEFENSIVE) ve genel (TOPLAM) olarak
özetler, ekrana tablo halinde basar.

Onemli: Win/Defeat/Çarpışma/vb. sayilar matchup basina (10 episode) geldigi
icin, TOPLAM/senaryo satirlari bunlarin oranini (%) veriyor -- ham sayilarin
toplamini degil. "Ort." metrikleri (Adim, Enerji, Ustunluk, WEZ, Fine,
VeryFine) de matchup-basina zaten birer ortalama oldugu icin, buradaki
TOPLAM/senaryo degerleri o matchup'lar uzerinden alinan bir ortalamadir
(her matchup esit sayida -- episodes_per_test -- episode icerdigi icin bu
basit ortalama, episode-agirlikli ortalamayla ayni sonucu verir).

eval_matchups.py --report-dir --stochastic ile uretilen dosyalar *_eval_results_stochastic.txt
adini tasir. Bunlar etikette "-stoch" ile isaretlenir ve model karsilastirmasinda
deterministic sonuclarla karistirilmaz: iki mod ayri tablolarda kiyaslanir.
"""
import re
import sys
from pathlib import Path
from collections import defaultdict

# Windows konsolunda Türkçe karakterlerin bozuk (mojibake) basılmasını önle
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

IC_MODES = ["RANDOM", "NEUTRAL", "OFFENSIVE", "DEFENSIVE"]
OUTCOME_KEYS = ["win", "defeat", "collision", "crash", "mutual_crash", "mkill", "oob", "timeout"]
OUTCOME_LABELS = {
    "win": "Win%", "defeat": "Defeat%", "collision": "Çarp%", "crash": "Çak%",
    "mutual_crash": "KarşÇak%", "mkill": "RakipÇak%", "oob": "OOB%", "timeout": "TimeOut%",
}

OUTCOME_RE = re.compile(
    r"Başlangıç:\s*(\w+)\s*\|\s*Win:\s*(\d+)\s*\|\s*Defeat:\s*(\d+)\s*\|\s*Çarpışma:\s*(\d+)\s*\|\s*"
    r"Çakılma:\s*(\d+)\s*\|\s*(?:Karşılıklı Çak\.:\s*(\d+)\s*\|\s*)?M\.Kill[^|]*:\s*(\d+)\s*\|\s*"
    r"OOB:\s*(\d+)\s*\|\s*Timeout:\s*(\d+)"
)
STEP_LINE_RE = re.compile(
    r"Ort\.\s*Adım:\s*([\d.]+)\s*\|\s*Ort\.\s*Enerji:\s*([\d.]+)\s*vs\s*([\d.]+)\s*\|\s*"
    r"Ort\.\s*Üstünlük:\s*([\d.]+)\s*adım\s*vs\s*([\d.]+)\s*adım"
)
WEZ_LINE_RE = re.compile(
    r"Ort\.\s*WEZ:\s*([\d.]+)\s*adım\s*vs\s*([\d.]+)\s*adım\s*\|\s*"
    r"Ort\.\s*Fine\(<3°\):\s*([\d.]+)\s*adım\s*vs\s*([\d.]+)\s*adım\s*\|\s*"
    r"Ort\.\s*VeryFine\(<1°\):\s*([\d.]+)\s*adım\s*vs\s*([\d.]+)\s*adım"
)

AVG_FIELDS = ["adim", "enerji_a", "enerji_o", "ustunluk_a", "ustunluk_o",
              "wez_a", "wez_o", "fine_a", "fine_o", "vfine_a", "vfine_o"]


def _new_bucket():
    b = {k: 0 for k in OUTCOME_KEYS}
    b["episodes"] = 0
    for f in AVG_FIELDS:
        b[f] = []
    return b


def parse_section(text: str) -> dict:
    """Bölüm metnini satır satır tarar; her 'Başlangıç:' satırını bir
    sonraki 1-2 satırdaki 'Ort.' istatistikleriyle eşleştirir."""
    lines = text.split("\n")
    agg = {ic: _new_bucket() for ic in IC_MODES}
    agg["TOPLAM"] = _new_bucket()

    for i, line in enumerate(lines):
        m = OUTCOME_RE.search(line)
        if not m:
            continue
        ic = m.group(1).upper()
        if ic not in IC_MODES:
            continue
        win, defeat, coll, crash, mutual, mkill, oob, timeout = m.groups()[1:]
        mutual = mutual or 0
        vals = list(map(int, (win, defeat, coll, crash, mutual, mkill, oob, timeout)))
        n_eps = sum(vals)

        for bucket in (agg[ic], agg["TOPLAM"]):
            for k, v in zip(OUTCOME_KEYS, vals):
                bucket[k] += v
            bucket["episodes"] += n_eps

        # Sonraki 1-2 satırda "Ort." istatistiklerini ara (her eşleşme için
        # temiz sıfırlanır, bir öncekinden değer sızmaz)
        step_vals, wez_vals = None, None
        for j in (i + 1, i + 2):
            if j >= len(lines):
                continue
            if step_vals is None:
                sm = STEP_LINE_RE.search(lines[j])
                if sm:
                    step_vals = list(map(float, sm.groups()))
            if wez_vals is None:
                wm = WEZ_LINE_RE.search(lines[j])
                if wm:
                    wez_vals = list(map(float, wm.groups()))

        if step_vals is not None and wez_vals is not None:
            avg_vals = step_vals + wez_vals
            for bucket in (agg[ic], agg["TOPLAM"]):
                for f, v in zip(AVG_FIELDS, avg_vals):
                    bucket[f].append(v)

    return agg


def _fmt_outcome_table(agg: dict, title: str):
    print(f"\n  --- {title} ---")
    header = f"  {'Senaryo':<10} | " + " | ".join(f"{OUTCOME_LABELS[k]:>8}" for k in OUTCOME_KEYS) + f" | {'n':>5}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for ic in IC_MODES + ["TOPLAM"]:
        b = agg[ic]
        ep = b["episodes"] or 1
        row = f"  {ic:<10} | " + " | ".join(f"{100*b[k]/ep:>7.1f}" for k in OUTCOME_KEYS) + f" | {b['episodes']:>5}"
        print(row)


def _fmt_avg_table(agg: dict, title: str):
    print(f"\n  --- {title} (matchup-başına ortalama, biz vs rakip) ---")
    header = (f"  {'Senaryo':<10} | {'Adım':>7} | {'Enerji':>15} | {'Üstünlük':>15} | "
              f"{'WEZ':>11} | {'Fine(<3°)':>11} | {'VeryFine(<1°)':>13}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for ic in IC_MODES + ["TOPLAM"]:
        b = agg[ic]
        n = len(b["adim"])
        if n == 0:
            print(f"  {ic:<10} |   (veri yok)")
            continue
        avg = {f: sum(b[f]) / n for f in AVG_FIELDS}
        row = (f"  {ic:<10} | {avg['adim']:>7.0f} | "
               f"{avg['enerji_a']:>6.0f} vs {avg['enerji_o']:<6.0f} | "
               f"{avg['ustunluk_a']:>6.1f} vs {avg['ustunluk_o']:<6.1f} | "
               f"{avg['wez_a']:>4.1f} vs {avg['wez_o']:<4.1f} | "
               f"{avg['fine_a']:>4.1f} vs {avg['fine_o']:<4.1f} | "
               f"{avg['vfine_a']:>5.1f} vs {avg['vfine_o']:<5.1f}")
        print(row)


def summarize_file(file_path: Path):
    text = file_path.read_text(encoding="utf-8")
    sec1_start = text.find("BÖLÜM 1")
    sec2_start = text.find("BÖLÜM 2")
    if sec1_start == -1 or sec2_start == -1:
        print(f"  [Uyarı: BÖLÜM 1/2 işaretleri bulunamadı, dosya atlanıyor.]")
        return

    sec1 = text[sec1_start:sec2_start]
    sec2 = text[sec2_start:]

    agg1 = parse_section(sec1)
    agg2 = parse_section(sec2)

    print(f"\n{'='*100}")
    mode = "stochastic" if _is_stochastic(file_path.name) else "deterministic"
    print(f"  Model: {file_path.stem}  [{mode}]")
    print(f"{'='*100}")

    _fmt_outcome_table(agg1, "BÖLÜM 1: Kural Tabanlı Botlara (Dummy) Karşı")
    _fmt_outcome_table(agg2, "BÖLÜM 2: Geçmiş Modellere (RL) Karşı Çapraz Test")
    _fmt_avg_table(agg2, "BÖLÜM 2: Ort. Metrikler")


# Belirli bir alt kümeyi kıyaslamak istersen (etiket, dosya adı) çiftleriyle
# doldurup compare_models(MODEL_COMPARISON) çağır -- varsayılan davranış
# (compare_models(None)) results_dir'deki TÜM modelleri otomatik kıyaslar.
MODEL_COMPARISON = [
    ("11.8 final", "20260910_131654_ppo_dogfight_99998720_steps_eval_results.txt"),
    ("11.9 final", "20260911_124430_ppo_dogfight_99998720_steps_eval_results.txt"),
    ("11.10 (90M)", "20260912_151838_ppo_dogfight_89998848_steps_eval_results.txt"),
]

_FNAME_RE = re.compile(r"^(\d{8}_\d{6})_ppo_dogfight_(\d+)_steps_eval_results(_stochastic)?\.txt$")


def _is_stochastic(fname: str) -> bool:
    return fname.endswith("_stochastic.txt")


def _label_from_filename(fname: str) -> str:
    """'20260910_131654_ppo_dogfight_99998720_steps_eval_results.txt' ->
    '20260910_131654@100M' ('..._eval_results_stochastic.txt' ->
    '20260910_131654@100M-stoch'). Kalıba uymayan dosya adları aynen kullanılır."""
    m = _FNAME_RE.match(fname)
    if not m:
        return fname
    run_id, steps, stoch = m.groups()
    return f"{run_id}@{round(int(steps) / 1_000_000)}M" + ("-stoch" if stoch else "")


def compare_models(model_specs=None, results_dir="tasks/dogfight_sf_scratch/eval_results"):
    """model_specs: [(etiket, dosya_adi), ...] veya None. None verilirse
    results_dir'deki bütün *.txt dosyaları otomatik bulunur ve dosya adından
    türetilen etiketlerle kıyaslanır. Her model icin BOLUM 2 (RL capraz test)
    verisini parse edip, her senaryoda (+ TOPLAM) modelleri yan yana
    kiyaslayan bir tablo basar. Otomatik modda deterministic ve stochastic
    dosyalar ayri ayri kiyaslanir (karisik tablo yaniltici olur)."""
    path = Path(results_dir)
    if model_specs is None:
        files = sorted(path.glob("*.txt"))
        for mode, stoch in (("DETERMINISTIC", False), ("STOCHASTIC", True)):
            specs = [(_label_from_filename(fp.name), fp.name)
                     for fp in files if _is_stochastic(fp.name) == stoch]
            if specs:
                _compare(specs, path, mode)
        return
    _compare(model_specs, path, None)


def _compare(model_specs, path: Path, mode):
    aggs = {}
    for label, fname in model_specs:
        fp = path / fname
        if not fp.exists():
            print(f"  [Uyarı: {fname} bulunamadı, atlanıyor.]")
            continue
        text = fp.read_text(encoding="utf-8")
        sec2_start = text.find("BÖLÜM 2")
        if sec2_start == -1:
            print(f"  [Uyarı: {fname} içinde BÖLÜM 2 bulunamadı, atlanıyor.]")
            continue
        aggs[label] = parse_section(text[sec2_start:])

    labels = [label for label, _ in model_specs if label in aggs]
    if not labels:
        print("  [Karşılaştırma için veri bulunamadı.]")
        return

    print("\n" + "=" * 100)
    mode_note = f" [{mode}]" if mode else ""
    print(f"      MODEL KARŞILAŞTIRMASI (BÖLÜM 2: Geçmiş Modellere Karşı Çapraz Test){mode_note}")
    print("=" * 100)

    for ic in IC_MODES + ["TOPLAM"]:
        print(f"\n  --- {ic} ---")
        col_w = max(12, max(len(l) for l in labels) + 2)
        header = f"  {'Metrik':<10} | " + " | ".join(f"{l:>{col_w}}" for l in labels)
        print(header)
        print("  " + "-" * (len(header) - 2))
        for k in OUTCOME_KEYS:
            row = f"  {OUTCOME_LABELS[k]:<10} | "
            cells = []
            for l in labels:
                b = aggs[l][ic]
                ep = b["episodes"] or 1
                cells.append(f"{100*b[k]/ep:>{col_w}.1f}")
            print(row + " | ".join(cells))
        n_row = f"  {'n':<10} | " + " | ".join(f"{aggs[l][ic]['episodes']:>{col_w}}" for l in labels)
        print(n_row)


def print_all_aggregated_metrics(results_dir="tasks/dogfight_sf_scratch/eval_results"):
    path = Path(results_dir)
    if not path.exists():
        print(f"Hata: '{results_dir}' klasörü bulunamadı.")
        return

    txt_files = sorted(path.glob("*.txt"))
    if not txt_files:
        print(f"'{results_dir}' dizininde .txt dosyası bulunamadı.")
        return

    print("\n" + "=" * 100)
    print("      TÜM MODELLER İÇİN SENARYO BAZLI VE GENEL SONUÇ ÖZETİ")
    print("=" * 100)

    for file_path in txt_files:
        summarize_file(file_path)

    print("\n" + "=" * 100)


if __name__ == "__main__":
    print_all_aggregated_metrics()
    compare_models()
