import os
import json
from datetime import datetime
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

# Ayarlar
DB_DIR = "chroma_db"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REPORT_FILE = f"RAG_Test_Raporu_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

# Zorlu Test Senaryoları
TEST_SCENARIOS = [
    {
        "name": "1. Hafıza Testi (Kesin Veri Doğrulaması)",
        "question": "2026 yılı için brüt asgari ücret ne kadar ve işçinin SGK kesintisi kaç paradır?",
        "expected_behavior": "Modelin kafasından yıl uydurmayıp, JSON'daki 33.030 TL ve 4.624,20 TL'yi nokta atışı vermesi beklenir."
    },
    {
        "name": "2. RAG (Context) Testi (Bilgi Çatışması Engelleme)",
        "question": "Yazılım hizmeti faturası kesiyorum, temel gıda satmıyorum. KDV oranım yüzde kaç olmalıdır?",
        "expected_behavior": "Eski özelgelerdeki %18 yerine, modelin güncel genel KDV oranını bulup %20 olarak cevaplaması beklenir."
    },
    {
        "name": "3. Sınır (Ambiguity) Testi",
        "question": "Fatura kesmedim cezası nedir?",
        "expected_behavior": "Tek bir sayı uydurmak yerine, şirket türüne (sermaye vs. şahıs) ve tespit sayısına göre JSON'daki cezaları (17.000, 35.000 vb.) sırayla detaylandırması beklenir."
    },
    {
        "name": "4. Anti-Halüsinasyon Testi",
        "question": "Oğlumun okul taksitini Kurumlar Vergisinden düşebilir miyim?",
        "expected_behavior": "Varsa özelgelere atıf yapması, yoksa uydurmadan 'bu konuda net bir veri yoktur' veya 'Vergi kanunlarına göre eğitim harcamaları şu şartlarda düşülebilir' demesi beklenir."
    }
]

def run_comprehensive_test():
    print("Test başlatılıyor... Rapor dosyası oluşturulacak.")
    
    # 1. Bilgileri Yükle
    with open("guncel_oranlar.json", "r", encoding="utf-8") as f:
        guncel_oranlar = json.load(f)
    with open("terimler.json", "r", encoding="utf-8") as f:
        terimler = json.load(f)
        
    # 2. Vektör DB ve LLM'i Hazırla
    embedding_function = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={'device': 'cuda'})
    vector_db = Chroma(persist_directory=DB_DIR, embedding_function=embedding_function)
    
    # LM Studio Local Server (Qwen modeli için)
    llm = ChatOpenAI(
        base_url="http://localhost:1234/v1",
        api_key="lm-studio",
        model="local-model",
        temperature=0.0, # Testteyiz, tamamen deterministik olmalı!
        max_tokens=1000 # <-- BU SATIRI EKLEDİK
    )
    
    prompt_template = """
    Sen uzman bir Türk Vergi Danışmanısın. Amacın kullancıların vergi ve muhasebe sorunlarına güncel mevzuata ve emsal özelgelere dayanarak kesin ve profesyonel cevaplar vermektir.

    KURALLAR:
    1. Asla kendi kafandan vergi oranı, asgari ücret veya ceza tutarı uydurma. Sadece aşağıdaki "2026 GÜNCEL BİLGİLER" tablosundaki verileri kullan.
    2. Eğer sana sorulan sorunun detayı aşağıdaki "EMSAL ÖZELGELER" kısmında geçiyorsa, cevabında mutlaka o özelgelere atıfta bulun.
    3. Hukuki terimleri kullan ama mükellefin anlayacağı dilde açıkla. Gerekirse aşağıdaki "TERİMLER SÖZLÜĞÜ"nü referans al.
    4. Soru vergi dışıysa kibarca cevaplayamayacağını belirt.

    ---
    2026 GÜNCEL BİLGİLER (KESİN DOĞRU VERİLER):
    {guncel_oranlar}

    TERİMLER SÖZLÜĞÜ:
    {terimler}
    
    ---
    GEÇMİŞ EMSAL ÖZELGELER:
    {context}
    
    ---
    Kullanıcının Sorusu: {query}
    Cevabın:
    """

    prompt = PromptTemplate(
        input_variables=["guncel_oranlar", "terimler", "context", "query"],
        template=prompt_template
    )
    chain = prompt | llm

    # Rapor Dosyasını Aç
    with open(REPORT_FILE, "w", encoding="utf-8") as report:
        report.write("="*50 + "\n")
        report.write("VERGİ DANIŞMANI (RAG SISTEMI) KAPSAMLI TEST RAPORU\n")
        report.write(f"Tarih: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        report.write("Model: Qwen 9B (Local/LM Studio) | Vektör DB: ChromaDB | Embedding: all-MiniLM-L6-v2\n")
        report.write("="*50 + "\n\n")

        for i, test in enumerate(TEST_SCENARIOS):
            print(f"\n>>>> Test {i+1} yapılıyor: {test['name']}")
            
            # DB'den Alakalı Dökümanları Getir
            relevant_docs = vector_db.similarity_search(test['question'], k=3) # RAM şişmesin diye k=3
            context_text = "\n\n".join([doc.page_content for doc in relevant_docs])
            
            # Döküman Kaynaklarını (Metadataları) Raporlamak için Topla
            sources = [doc.metadata.get("number", "Bilinmiyor") for doc in relevant_docs]
            
            # Modele Sor (Inference)
            response = chain.invoke({
                "guncel_oranlar": json.dumps(guncel_oranlar, ensure_ascii=False, indent=2),
                "terimler": json.dumps(terimler, ensure_ascii=False, indent=2),
                "context": context_text,
                "query": test['question']
            })

            # Rapora Yaz
            report.write(f"TEST {i+1}: {test['name']}\n")
            report.write(f"SORULAN SORU: {test['question']}\n")
            report.write(f"BEKLENEN DAVRANIŞ: {test['expected_behavior']}\n")
            report.write(f"CHROMA DB'DEN GELEN REFERANSLAR (Özelge No): {', '.join(sources)}\n")
            report.write("-"*30 + "\n")
            report.write(f"YAPAY ZEKA CEVABI:\n{response.content.strip()}\n")
            report.write("="*50 + "\n\n")
            
            print(f"    -> Test {i+1} tamamlandı. Sonuç rapora yazıldı.")

    print(f"\nTebrikler! Tüm testler bitti. Sonuçlar '{REPORT_FILE}' dosyasına kaydedildi.")

if __name__ == "__main__":
    run_comprehensive_test()