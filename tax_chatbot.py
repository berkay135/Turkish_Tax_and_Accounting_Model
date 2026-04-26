import os
import json
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

# Sistemin ana beyni (Motor ayarları)
DB_DIR = "chroma_db"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OPENAI_API_KEY = "sk-..." # BURAYA KENDİ OPENAI API ANAHTARINI GİRMELİSİN!

# 1. Aşama: Sabit Kuralları ve Oranları (Hafızayı) Yükleme
def load_system_memory():
    with open("guncel_oranlar.json", "r", encoding="utf-8") as f:
        guncel_oranlar = json.load(f)
    
    with open("terimler.json", "r", encoding="utf-8") as f:
        terimler = json.load(f)
        
    return guncel_oranlar, terimler

# 2. Aşama: Olasteleşik Veritabanını (ChromaDB) Yükleme
def get_vector_db():
    print("Vektör veritabanı yükleniyor... Lütfen bekleyin.")
    # GPU kullanarak hızlı arama yapması için cuda tanımladık
    embedding_function = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cuda'}
    )
    
    vector_db = Chroma(persist_directory=DB_DIR, embedding_function=embedding_function)
    return vector_db

# 3. Aşama: Yapay Zekayı (Chatbot) Kurma
def ask_tax_consultant(query: str):
    guncel_oranlar, terimler = load_system_memory()
    vector_db = get_vector_db()
    
    print(f"\nSoru: {query}")
    print("Mevzuat ve Özelgeler taranıyor...")
    
    # Sorulan soruya en yakın 5 özelgeyi veritabanından çek (Semantic Search)
    relevant_docs = vector_db.similarity_search(query, k=5)
    
    # Çekilen özelgeleri tek bir metinde birleştir
    context_text = "\n\n".join([doc.page_content for doc in relevant_docs])
    
    # LM Studio Local Server Bağlantısı (OpenAI API formatını kullanır ama bilgisayarında çalışır)
    llm = ChatOpenAI(
        base_url="http://localhost:1234/v1",
        api_key="lm-studio", # LM Studio gerçek bir şifre aramaz, rastgele bir şey yazabiliriz.
        model="local-model", # LM Studio'da o an hangi model açıksa onu kullanır.
        temperature=0.1 # Düşük sıcaklık (kesin ve net cevaplar, halüsinasyon yapmaması için)
    )
    
    # Yapay Zekaya verilecek kesin emirler (System Prompt)
    prompt_template = """
    Sen uzman bir Türk Vergi Danışmanısın. Amacın kullancıların vergi ve muhasebe sorunlarına güncel mevzuata ve emsal özelgelere dayanarak kesin ve profesyonel cevaplar vermektir.

    KURALLAR:
    1. Asla kendi kafandan vergi oranı, asgari ücret veya ceza tutarı uydurma. Sadece aşağıdaki "2026 GÜNCEL BİLGİLER" tablosundaki verileri kullan.
    2. Eğer sana sorulan sorunun iptali, cezası veya detayı aşağıdaki "EMSAL ÖZELGELER" kısmında geçiyorsa, cevabında mutlaka o özelgelere atıfta bulun.
    3. Hukuki terimleri kullan ama mükellefin anlayacağı dilde açıkla. Gerekirse aşağıdaki "TERİMLER SÖZLÜĞÜ"nü referans al.
    4. Soru vergi dışıysa kibarca cevaplayamayacağını belirt.

    ---
    2026 GÜNCEL BİLGİLER (KESİN DOĞRU VERİLER):
    {guncel_oranlar}

    TERİMLER SÖZLÜĞÜ:
    {terimler}
    
    ---
    GEÇMİŞ EMSAL ÖZELGELER (Referans alacağın mahkeme/GİB kararları):
    {context}
    
    ---
    Kullanıcının Sorusu: {query}
    Cevabın:
    """

    prompt = PromptTemplate(
        input_variables=["guncel_oranlar", "terimler", "context", "query"],
        template=prompt_template
    )
    
    # Yapay zekaya soruyu gönder
    chain = prompt | llm
    
    print("Yapay Zeka cevabı hazırlıyor...")
    response = chain.invoke({
        "guncel_oranlar": json.dumps(guncel_oranlar, ensure_ascii=False, indent=2),
        "terimler": json.dumps(terimler, ensure_ascii=False, indent=2),
        "context": context_text,
        "query": query
    })
    
    print("\n" + "="*50)
    print("🤖 VERGİ DANIŞMANI CEVABI:")
    print("="*50)
    print(response.content)
    print("="*50)

if __name__ == "__main__":
    print("\n--- Vergi Asistanı Sistemine Hoş Geldiniz ---")
    while True:
        soru = input("\nVergi/Muhasebe sorunuzu yazın (Çıkmak için 'q' tuşlayın): ")
        if soru.lower() == 'q':
            break
        
        try:
            ask_tax_consultant(soru)
        except Exception as e:
            print(f"Hata oluştu, lütfen API anahtarınızı kontrol edin: {e}")
