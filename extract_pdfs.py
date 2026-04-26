import os
from pypdf import PdfReader

folder = r"c:\Users\Admin\Desktop\VergiProje\güncelOranlar"
output_file = r"c:\Users\Admin\Desktop\VergiProje\güncelOranlar_icerik.txt"

with open(output_file, "w", encoding="utf-8") as f_out:
    for file in os.listdir(folder):
        if file.endswith(".pdf"):
            pdf_path = os.path.join(folder, file)
            f_out.write(f"\n--- {file} ---\n")
            try:
                reader = PdfReader(pdf_path)
                for page in reader.pages:
                    text = page.extract_text()
                    if text:
                        f_out.write(text + "\n")
            except Exception as e:
                f_out.write(f"Error reading {file}: {e}\n")
print(f"Contents written to {output_file}")
