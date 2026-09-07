import re
from pathlib import Path
from collections import defaultdict

def parse_and_sum_all_metrics(file_path):
    totals = defaultdict(float)
    
    # Toplanmasını istemediğimiz, metrik olmayan ID veya meta veri etiketleri
    skip_keywords = ["TEST EDİLEN MODEL", "Rakip Havuzu", "Rakip Checkpoint"]
    
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            
            # Tarih, model ID vb. içeren satırların sayı gibi toplanmasını engelle
            if any(kw in line for kw in skip_keywords):
                continue
                
            # Regex düzeltildi: '.', '<', '>', '°' karakterleri eklendi.
            # Böylece "Ort. Fine(<3°)" veya "Ort. Adım" tam olarak yakalanacak.
            matches = re.findall(r"([A-Za-z0-9_\s\(\)/%şŞıİğĞüÜöÖçÇ.<>°-]+?)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", line)
            
            for key, val_str in matches:
                key = key.strip(" -_*#|")
                
                # Sadece geçerli metrik isimlerini al
                if key and not key.replace(".", "").isdigit():
                    totals[key] += float(val_str)
                    
    return totals

def print_all_aggregated_metrics(results_dir="eval_results"):
    path = Path(results_dir)
    
    if not path.exists():
        print(f"Hata: '{results_dir}' klasörü bulunamadı.")
        return

    txt_files = sorted(path.glob("*.txt"))
    if not txt_files:
        print(f"'{results_dir}' dizininde .txt dosyası bulunamadı.")
        return

    print("\n" + "="*65)
    print("      TÜM SENARYOLAR VE METRİKLERİN GENEL TOPLAMI")
    print("="*65)

    for idx, file_path in enumerate(txt_files, 1):
        metrics = parse_and_sum_all_metrics(file_path)
        
        print(f"\n{idx}. Model: {file_path.stem}")
        print("-" * 65)
        
        if not metrics:
            print("   [Uyarı: Bu dosyada okunabilir metrik/sayı çifti bulunamadı.]")
            continue

        for key, total_val in metrics.items():
            # Tamsayı ise küsurat gösterme, float ise 2 basamak bas
            val_str = f"{int(total_val)}" if total_val.is_integer() else f"{total_val:.2f}"
            print(f"   • {key:<40}: {val_str}")
            
    print("\n" + "="*65)

if __name__ == "__main__":
    print_all_aggregated_metrics()