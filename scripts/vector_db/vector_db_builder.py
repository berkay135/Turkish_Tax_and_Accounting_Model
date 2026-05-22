import os
import re
import sys
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# ChromaDB'nin çalışırken telemetry hatası vermemesi için
os.environ["ANONYMIZED_TELEMETRY"] = "False"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]


def slugify_embedding_model(model_name: str) -> str:
    slug = str(model_name or "").lower().replace("/", "_")
    slug = re.sub(r"[^a-z0-9_]+", "_", slug).strip("_")
    return slug or "embedding_model"


# İleride RAG kodlarında kullanılacak ayarlar
CSV_FILE = "tum_ozelgeler_temiz.csv"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")
EMBEDDING_DB_SLUG = os.getenv("EMBEDDING_DB_SLUG", slugify_embedding_model(EMBEDDING_MODEL))
DB_DIR = os.getenv("CHROMA_DB_DIR", str(ROOT / "vector_dbs" / EMBEDDING_DB_SLUG / "chroma_db"))


class RecursiveCharacterTextSplitter:
    def __init__(self, chunk_size: int, chunk_overlap: int, separators: list[str] | None = None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ".", " ", ""]

    def split_text(self, text: str) -> list[str]:
        value = str(text or "").strip()
        if not value:
            return []
        chunks = []
        start = 0
        while start < len(value):
            end = min(start + self.chunk_size, len(value))
            split_at = self._best_split(value, start, end)
            chunk = value[start:split_at].strip()
            if chunk:
                chunks.append(chunk)
            if split_at >= len(value):
                break
            start = max(split_at - self.chunk_overlap, start + 1)
        return chunks

    def _best_split(self, text: str, start: int, end: int) -> int:
        if end >= len(text):
            return len(text)
        window = text[start:end]
        for separator in self.separators:
            if not separator:
                continue
            index = window.rfind(separator)
            if index > self.chunk_size * 0.45:
                return start + index + len(separator)
        return end

def build_vector_database():
    if not os.path.exists(CSV_FILE):
        print(f"HATA: {CSV_FILE} dosyası bulunamadı!")
        return

    print("1. Adım: Veritabanı (CSV) belleğe alınıyor...")
    # İlk denemede / prototip aşamasında her şeyin hızlı bitmesi için istersen:
    # df = pd.read_csv(CSV_FILE).head(1000) # Sadece ilk 1000 kaydı almak için
    df = pd.read_csv(CSV_FILE)
    
    # Boş verileri temizleyelim
    df = df.dropna(subset=['content', 'id'])
    toplam_kayit = len(df)
    print(f"Toplam okunan benzersiz özelge sayısı: {toplam_kayit}")

    print("\n2. Adım: Özelgeler parçalara (chunk) ayrılıyor...")
    # Özelgeler çok uzun olabileceği için 1000'er karakterlik, 150 karakter kesişimli parçalara bölüyoruz
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    documents = []
    metadatas = []
    ids = []

    # tqdm ile ekranda bir ilerleme çubuğu göstereceğiz
    for index, row in tqdm(df.iterrows(), total=toplam_kayit, desc="Bölümleniyor"):
        # Aramada kolaylık olması için başlığı içeriğin başına ekliyoruz
        full_text = f"BAŞLIK: {row['title']}\nKONU: {row['law_title']}\nMETİN: {row['content']}"
        
        chunks = text_splitter.split_text(full_text)
        
        for i, chunk in enumerate(chunks):
            documents.append(chunk)
            metadatas.append({
                "source_id": str(row['id']),
                "number": str(row['number']),
                "date": str(row['date']),
                "url": str(row['url'])
            })
            ids.append(f"{row['id']}_chunk_{i}")

    toplam_chunk = len(documents)
    print(f"\nOluşturulan toplam parça (chunk) sayısı: {toplam_chunk}")

    print("\n3. Adım: Yapay Zeka (Embedding) Modeli yükleniyor...")
    print("Bu aşama ilk çalıştırmada HuggingFace'ten model indireceği için boyutuna göre 1-2 dk sürebilir.")
    # Türkçe destegi en iyi olan çok dilli ve hafif modellerden biri
    # RTX 4060'ın gücünü kullanmak için device: 'cuda' eklemesi yapıyoruz!
    embedding_function = create_embeddings()

    print(f"\n4. Adım: ChromaDB Vektör Veritabanı '{DB_DIR}' klasöründe oluşturuluyor ve veriler işleniyor...")
    # Verileri 5000'lik dev paketler (batch) halinde kaydediyoruz (RAM şişmesin diye)
    batch_size = 5000
    
    # Mevcut db varsa ona bağlanır yoksa sıfırdan klasör açar
    vector_db = Chroma(persist_directory=DB_DIR, embedding_function=embedding_function)

    # İlerleme çubuğunu batch sayısına göre ayarlıyoruz
    for i in tqdm(range(0, toplam_chunk, batch_size), desc="Vektörleştiriliyor & Kaydediliyor"):
        batch_docs = documents[i : i + batch_size]
        batch_metadatas = metadatas[i : i + batch_size]
        batch_ids = ids[i : i + batch_size]
        
        # Veritabanına ekleme
        vector_db.add_texts(
            texts=batch_docs,
            metadatas=batch_metadatas,
            ids=batch_ids
        )

    print("\n--- İŞLEM TAMAMLANDI! ---")
    print(f"Toplam {toplam_chunk} adet veri parçası vektörel veritabanına ({DB_DIR}) başarılı bir şekilde gömüldü.")
    print("Artık özelgelerde kendi içinde 'anlamsal' (semantic) arama yapma sistemimiz hazırdır.")

def create_embeddings() -> HuggingFaceEmbeddings:
    try:
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": EMBEDDING_DEVICE},
        )
    except Exception as exc:
        if EMBEDDING_DEVICE.lower() == "cuda":
            raise RuntimeError(f"CUDA embedding acilamadi; CPU fallback kapali: {exc}") from exc
        print(f"CUDA embedding acilamadi, CPU deneniyor: {exc}")
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )


if __name__ == "__main__":
    build_vector_database()
