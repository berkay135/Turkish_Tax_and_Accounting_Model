from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
folder = ROOT / "güncelOranlar"
output_file = ROOT / "güncelOranlar_icerik.txt"

with open(output_file, "w", encoding="utf-8") as f_out:
    for pdf_path in sorted(folder.glob("*.pdf")):
        f_out.write(f"\n--- {pdf_path.name} ---\n")
        try:
            reader = PdfReader(pdf_path)
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    f_out.write(text + "\n")
        except Exception as e:
            f_out.write(f"Error reading {pdf_path.name}: {e}\n")
print(f"Contents written to {output_file}")
