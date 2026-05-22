# RAG Destekli Türk Vergi Asistanı

Bu proje, Türk vergi mevzuatına ilişkin kullanıcı sorularını güncel oranlar, kanun metinleri, tebliğler, sirkülerler ve özelge kaynaklarıyla destekleyerek yanıtlayan bir RAG tabanlı vergi asistanı prototipidir. Çalışmanın temel amacı, genel amaçlı dil modellerinin vergi alanında sık yaptığı yıl, oran, istisna ve mevzuat karıştırma hatalarını azaltmak; cevapları daha sade, kaynakla desteklenebilir ve kullanıcı tarafından anlaşılabilir hale getirmektir.

## Mimari

Sistem kullanıcı sorusunu önce konu, yıl ve risk bakımından analiz eder. Ardından yerel oran hafızası, konuya özel guardrail kuralları ve ChromaDB üzerinde tutulan vektörel kaynaklar kullanılarak modele sınırlı ve ilgili bir bağlam sağlanır. Üretim katmanında Gemini Flash API kullanılmıştır. Modelden dönen cevap, kaynak uygunluğu ve cevap dili bakımından son işlemden geçirilir.

Ana bileşenler:

- `rag_api.py`: RAG akışı, retrieval, prompt oluşturma, resmi web doğrulama ve cevap üretimi.
- `rag_rules.py`: Intent sınıflandırma, konu bazlı guardrail ve yıl/oran yönlendirme kuralları.
- `guncel_oranlar.json`: Yıl bazlı vergi oranları, istisnalar, hadler ve harç bilgileri.
- `terimler.json`: Vergi terimleri için kısa açıklama hafızası.
- `scripts/vector_db/`: Vektör veritabanı üretim ve embedding ablation hazırlık betikleri.
- `scripts/evaluation/`: Benchmark, ablation, audit ve RAGAS değerlendirme betikleri.

## Veri Kaynakları

Çalışmada Gelir İdaresi Başkanlığı kaynaklı özelgeler, kanun metinleri, tebliğler, sirkülerler ve güncel oran duyuruları kullanılmıştır. Büyük ham veri dosyaları ve ChromaDB vektör veritabanları depo dışında tutulacak şekilde yapılandırılmıştır. Bu tercih, deponun boyutunu düşük tutmak ve yeniden üretilebilir deney betiklerini kod deposunda korumak amacıyla yapılmıştır.

## Vektör Veritabanı ve Embedding Deneyleri

Vektör veritabanı olarak ChromaDB tercih edilmiştir. ChromaDB'nin yerel çalışabilmesi, Python ekosistemiyle doğrudan bütünleşmesi ve metadata filtreleme desteği sunması, özelge, kanun ve resmi kaynak parçalarının ayrı indekslerde yönetilmesini kolaylaştırmıştır.

Embedding ablation çalışmasında üç model karşılaştırılmıştır:

- MiniLM multilingual
- Turkish LegalBERT
- Turkish BERT

Aynı 63 soruluk birleşik test seti üzerinde yapılan koşumlarda MiniLM tabanlı mevcut RAG hattı yüzde 92.4 ortalama doğruluk ve 57/63 başarı üretmiştir. Turkish LegalBERT yüzde 92.9 ortalama doğruluk ve 57/63 başarı; Turkish BERT ise yüzde 92.5 ortalama doğruluk ve 57/63 başarı üretmiştir. Sonuçlar, alan odaklı embedding modelinin sınırlı bir ortalama artış sağlayabildiğini, ancak mevcut test koşulunda başarılı test sayısının değişmediğini göstermiştir.

## Değerlendirme Yaklaşımı

Değerlendirme yalnızca tek bir skor üzerinden yapılmamıştır. Gündelik vergi soruları, gerçek hayat senaryoları ve kapsamlı mevzuat testlerinden oluşan birleşik benchmark kullanılmış; ayrıca No-RAG ve RAG koşulları karşılaştırılmıştır. RAGAS tabanlı kör değerlendirme ile cevapların verilen bağlama bağlılığı ve soru ile ilgisi ayrıca ölçülmüştür.

Önemli değerlendirme notları:

- Yüzde 98.2 sonucu seçilmiş 20 soruluk küçük ve stabil regresyon koşumunu ifade eder.
- Genel performans yorumu için 63 soruluk birleşik test sonuçları esas alınmıştır.
- Kör RAGAS soruları geliştirme sırasında kullanılmamış ayrı bir değerlendirme seti olarak tutulmuştur.

## Sınırlılıklar

Bu çalışma bir akademik prototip niteliğindedir. Vergi mevzuatı yıl içinde değişebildiği için oran hafızasının ve resmi kaynak indekslerinin güncel tutulması gerekir. Ayrıca otomatik değerlendirme skorları, uzman incelemesinin yerine geçmez; özellikle sınırda kalan veya yüksek mali sonuç doğurabilecek cevaplar için manuel kontrol gereklidir.

## Depo Düzeni

```text
.
├── rag_api.py
├── rag_rules.py
├── guncel_oranlar.json
├── terimler.json
├── scripts/
│   ├── evaluation/
│   ├── vector_db/
│   └── data_prep/
├── docs/
│   ├── reports/
│   └── reference/
├── frontend/
└── scraper/
```

Vektör veritabanları, ham büyük veri dosyaları, test çıktıları, sanal ortam ve geçici dosyalar `.gitignore` ile depo dışında bırakılmıştır.
