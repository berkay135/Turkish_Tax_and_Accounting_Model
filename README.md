# 🇹🇷 AI-Vergi: RAG Destekli Otonom Vergi Danışmanı

Bu proje, vergi ve muhasebe mevzuatındaki karmaşık yapıyı analiz etmek ve kullanıcılara güncel hukuki çerçeveye dayalı, "sıfır halüsinasyon (zero-hallucination)" prensibiyle çalışan bir danışmanlık hizmeti sunmak amacıyla geliştirilmiş bir **Büyük Dil Modeli (LLM)** ve **RAG (Retrieval-Augmented Generation)** entegrasyonudur.

## 🧠 Arkasındaki Mühendislik ve Kullanılan Teknolojiler

Geleneksel üretici yapay zeka modelleri, geçmiş yılların vergi oranlarını güncel oranlarla karıştırma veya yasal bir metni uydurma eğilimindedir. Bu sorunu çözmek için projede aşağıdaki mimari kurgulanmıştır:

### 1. Veri Madenciliği ve Vektörel Hafıza (ChromaDB)
Gelir İdaresi Başkanlığı'na (GİB) ait yaklaşık **18.162 adet** güncel özelge (emsal karar), özel bir veri kazıma (scraping) betiği kullanılarak elde edilmiştir. Toplanan bu devasa veri seti, temizleme (deduplication) işlemlerinin ardından HuggingFace tabanlı çok dilli bir model (`paraphrase-multilingual-MiniLM-L12-v2`) kullanılarak anlamsal uzayda 123.000'den fazla "chunk"a (parçaya) bölünmüş ve **ChromaDB** vektör veri tabanına indekslenmiştir. Bu sayede modelin, kullanıcının sorusuna en uygun emsal kararı saniyeler içinde "bulup getirmesi (retrieval)" sağlanmıştır.

### 2. Bilgi Sabitleme (Knowledge Grounding)
Modelin geçmiş kanunları veya iptal edilmiş oranları uydurmasını engellemek için, 2026 yılına ait kesin veriler (asgari ücret rakamları, SGK kesintileri, KDV oranları, VUK ceza limitleri) ve hukuki terim sözlükleri `guncel_oranlar.json` formatında sisteme dışarıdan "katı birer kural" olarak enjekte edilmiştir. Bu "sabit hafıza" sayesinde modelin sayısal verilerde halüsinasyon yapması tamamen engellenmiştir.

### 3. Yerel & Otonom Algoritma Yönetimi
Proje, hiçbir dış API'ye (OpenAI vb.) veya internet veritabanına bağımlı kalmadan, veri gizliliğini %100 sağlamak amacıyla çevrimdışı (offline) çalışacak şekilde tasarlanmıştır. Bu kapsamda, **LM Studio** sunucusu üzerinden açık kaynaklı modeller (örneğin Qwen 9B Quantize Q4_K_M) kullanılmış; doğal dil anlama zincirleri ise **LangChain** kütüphanesi üzerinden NVIDIA CUDA (RTX 4060) ile donanımsal olarak hızlandırılarak orkestre edilmiştir.

### 4. Akademik Test Mimarisi
Geliştirilen RAG sistemi; statik hafıza onayı, emsal karar eşleştirme doğruluğu, bilgi çatışması (knowledge conflict) önleme ve sınır/belirsizlik testleri gibi zorlu stres testlerinden (*comprehensive test*) geçirilmiş ve literatüre uygun şekilde raporlanmıştır.

---
---

# 🇬🇧 AI-Tax: RAG-Powered Autonomous Tax Consultant

This project is a sophisticated integration of **Large Language Models (LLMs)** and **Retrieval-Augmented Generation (RAG)** architecture, developed to analyze the complex structure of tax and accounting legislation. It aims to provide consulting services based strictly on the current legal framework with a "zero-hallucination" principle.

## 🧠 Engineering Architecture and Core Technologies

Traditional generative AI models tend to confuse historical tax rates with current ones or invent non-existent legal clauses. To overcome this limitation, the following architecture was engineered:

### 1. Data Mining and Semantic Vector Memory (ChromaDB)
Approximately **18,162 current legal rulings (özelgeler)** from the Turkish Revenue Administration were aggregated using custom web scraping scripts. After rigorous deduplication, this massive dataset was chunked into over 123,000 semantic pieces using a HuggingFace multilingual embedding model (`paraphrase-multilingual-MiniLM-L12-v2`). These embeddings were then indexed into a **ChromaDB** vector database, allowing the system to instantly retrieve the most relevant precedents for any given user query.

### 2. Knowledge Grounding Framework
To strictly prohibit the model from hallucinating outdated limits or abolished laws, definitive figures for 2026 (such as minimum wage numbers, VAT brackets, and penalty limits) along with legal terminology dictionaries were injected externally into the system's prompt using static `guncel_oranlar.json` files. This "grounded memory" forces the model to adhere exclusively to the deterministic rules provided, completely eliminating numerical hallucinations.

### 3. Local & Autonomous Algorithmic Orchestration
To ensure 100% data privacy, the project was designed to operate entirely offline without reliance on commercial APIs (like OpenAI). Open-source models (e.g., Qwen 9B Quantized Q4_K_M) are executed locally via **LM Studio**. The natural language reasoning and retrieval chains are dynamically orchestrated utilizing the **LangChain** framework, hardware-accelerated by NVIDIA CUDA architecture (RTX 4060).

### 4. Academic Testing Suite
The developed RAG system has been subjected to rigorous academic stress tests (*comprehensive testing*). These include static memory validation, precedent-matching accuracy, knowledge conflict prevention, and ambiguity handling—with results systematically logged for scientific reporting.