import os
import pandas as pd
from tqdm import tqdm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# ChromaDB'nin çalışırken telemetry hatası vermemesi için
os.environ["ANONYMIZED_TELEMETRY"] = "False"

# İleride RAG kodlarında kullanılacak ayarlar
DB_DIR = "chroma_db"
CSV_FILE = "tum_ozelgeler_temiz.csv"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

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
    embedding_function = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cuda'}
    )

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

if __name__ == "__main__":
    build_vector_database()