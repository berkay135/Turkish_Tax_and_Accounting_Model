## Plan: AI Tax Consultant Development Plan

Girişimciler ve mali müşavirler için özelleştirilmiş, RAG (Retrieval-Augmented Generation) tabanlı yapay zekâ vergi danışmanlığı projesi. GİB üzerindeki ~18.000 özelgeyi okuyup analiz edecek ve hedefe kitleye göre uygun dilde tavsiye verecek bir danışman uygulaması geliştireceğiz.

**Steps**

**Phase 1: Veri Madenciliği ve Temizliği (1-3. Hafta)**

1. Python projesi ve kazıma (scraping) altyapısının (BeautifulSoup/Scrapy) kurulması.
2. GİB sitesinden özelgelerin Başlık, Tarih, Sayı, İlgili Kanunlar, Olay ve Karar başlıkları altında çekilmesini sağlayan script'in yazılması.
3. Kazınan verilerdeki HTML etiketlerinin, mükerrer kayıtların ve kişisel verilerin (TC vb.) temizlenmesi.
4. Temizlenen verilerin ilişkisel JSON formatına dönüştürülmesi.
5. Terminoloji eşleştirme ve güncel oranlar veritabanının (JSON) oluşturulması.

**Phase 2: Vektör Veri Tabanı ve RAG Mimarisi (4-6. Hafta)**
6. Gömme (Embedding) modeli boru hattının (text-embedding-3-small veya BGE-M3) oluşturulması.
7. Vektör Veritabanının (ChromaDB, Pinecone vb.) kurulması (*Python kazıma adımlarına bağladır*).
8. Temizlenen GİB özelgelerinin ve kanun metinlerinin Vektör DB'ye yüklenmesi.
9. Sonuçların uygunluk kontrolü ("Yazılım ihracı" vb. için manuel RAG testinin yapılması).

**Phase 3: LLM Ajanı ve Mod Yönetimi (7-9. Hafta)**
10. Bağlama dayalı "Source Attribution" (Kaynak Gösterimi) destekli sorgu modülünün yazılması.
11. "Girişimci Modu" ve "Mali Müşavir Modu" için "System Prompt"ların (açıklayıcı dil vs mesleki teknik terimler) ayrı ayrı yapılandırılması.
12. Halüsinasyon (Model uydurma) engelleme filtrelerinin sıkılaştırılması.

**Phase 4: Arayüz ve Kullanıcı Deneyimi (10-12. Hafta)**
13. Next.js veya React tabanlı frontend iskeletinin ayağa kaldırılması.
14. Chat arayüzünün ve "Sade Dil / Teknik Dil" (Mode Switcher) butonunun tasarlanması.
15. Backend (RAG) API uçlarının Frontend ile entegrasyonu.
16. Sohbet çıktılarının ve dayanak belgelerin profesyonel bir rapor olarak PDF formatında indirebilmesinin sağlanması.

**Phase 5: Test ve Yayın (13. Hafta+)**
17. Gerçek vergi vakaları (use-case) üzerinden kapsamlı sistem doğruluğu ve model testleri yapılması.
18. Backend mimarisinin (AWS vb.) ve Frontend mimarisinin (Vercel vb.) dağıtımının yapılması.

**Relevant files**

- `scraper/gib_scraper.py` — GİB web sitesinden veriyi çekecek ana veri madenciliği mantığı *(ilk oluşturulacak dosya)*
- `scraper/data_cleaner.py` — Veri temizleme, HTML parse etme ve JSON olarak kaydetme.
- `backend/rag_pipeline.py` — ChromaDB/Pinecone entegrasyonu ve RAG araması.
- `backend/agent.py` — Mode bazlı "System Prompt" rotalama, bağlamı LLM'e besleme.
- `frontend/` — Next.js/React arayüz klasörü.

**Verification**

1. GİB sitesinden test amaçlı 50 vergi özelgesi çekilip JSON şemasının beklenen formata uygun olup olmadığının test edilmesi.
2. Vektör veritabanı kurulduğunda "e-ihracat vergi muafiyeti" sorgusu yapılarak dönen ilk 5 belgenin ilgililiğinin kontrol edilmesi.
3. Aynı belgenin (Ham Veri) hem "Girişimci" hem de "Mali Müşavir" promptları ile test edilip dil farklılığının ve detay doygunluğunun ölçülmesi.

**Decisions**

- Uygulama sadece arama motoru görevi görmeyecek; GİB özelgeleri ve kanunları işlenebilir bir kaynak gösterecek şekilde yorumlanacaktır.
- Mimari olarak Backend tabanında Python (FastAPI vb.), Web tarafında Next.js/React kullanılacaktır.
