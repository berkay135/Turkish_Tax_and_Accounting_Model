import json
import csv
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

def json_to_csv(input_file, output_file):
    print(f"Dosya okunuyor: {input_file}...")
    
    if not os.path.exists(input_file):
        print("Hata: JSON dosyası bulunamadı!")
        return

    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"Toplam yüklenen kayıt: {len(data)}")

    # Çift kayıtları (duplicate) ID'ye göre temizleme
    unique_data = []
    seen_ids = set()

    for item in data:
        item_id = item.get('id')
        if item_id not in seen_ids:
            seen_ids.add(item_id)
            unique_data.append(item)

    duplike_sayisi = len(data) - len(unique_data)
    print(f"Tekil kayıt sayısı: {len(unique_data)}")
    print(f"Temizlenen çift kayıt (duplicate) sayısı: {duplike_sayisi}")

    if unique_data:
        # Sütun başlıklarını ilk veriden al (Sabit: id, title, date, number, law_number, law_title, content, url)
        headers = list(unique_data[0].keys())
        
        print(f"\nCSV dosyası oluşturuluyor: {output_file}...")
        # utf-8-sig formatı Microsoft Excel'in Türkçe karakterleri (ş, ğ, ç vb.) bozmadan açmasını sağlar
        with open(output_file, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(unique_data)
            
        print("İşlem başarıyla tamamlandı! CSV dosyanız hazır.")

if __name__ == "__main__":
    json_path = ROOT / "tum_ozelgeler.json"
    csv_path = ROOT / "tum_ozelgeler_temiz.csv"
    json_to_csv(json_path, csv_path)
