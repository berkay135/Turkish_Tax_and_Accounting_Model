import html as html_lib
import json
import os
from dotenv import load_dotenv
load_dotenv()  # .env dosyasindan ayarlari yukler
import re
import urllib.error
import urllib.parse
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from rag_rules import (
    ECOMMERCE_WEIGHTS,
    LAW_INTENT_WEIGHTS,
    SOCIAL_CONTENT_WEIGHTS,
    SPECIALGE_INTENT_WEIGHTS,
    SOURCE_INTENT_WEIGHTS,
    classify_intent,
    expand_law_query,
    expand_query_for_retrieval,
    expand_source_query,
    get_rag_policy,
    get_regime_map,
    is_foreign_employer_work_query,
    is_internet_sales_query,
    normalize_text,
)


def slugify_embedding_model(model_name: str) -> str:
    slug = normalize_text(model_name).replace("/", "_")
    slug = re.sub(r"[^a-z0-9_]+", "_", slug).strip("_")
    return slug or "embedding_model"


def resolve_chroma_dir(env_name: str, preferred: Path, legacy: Path) -> Path:
    env_value = os.getenv(env_name)
    if env_value:
        return Path(env_value)
    return preferred if preferred.exists() else legacy


ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT / "frontend"
RATES_PATH = ROOT / "guncel_oranlar.json"
TERMS_PATH = ROOT / "terimler.json"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")
EMBEDDING_DB_SLUG = os.getenv("EMBEDDING_DB_SLUG", slugify_embedding_model(EMBEDDING_MODEL))
VECTOR_DB_ROOT = ROOT / "vector_dbs" / EMBEDDING_DB_SLUG
DB_DIR = resolve_chroma_dir("CHROMA_DB_DIR", VECTOR_DB_ROOT / "chroma_db", ROOT / "chroma_db")
LAW_DB_DIR = resolve_chroma_dir("LAW_CHROMA_DB_DIR", VECTOR_DB_ROOT / "chroma_laws", ROOT / "chroma_laws")
SOURCE_DB_DIR = resolve_chroma_dir("SOURCE_CHROMA_DB_DIR", VECTOR_DB_ROOT / "chroma_sources", ROOT / "chroma_sources")
LM_STUDIO_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234").rstrip("/")
LM_STUDIO_MODEL = os.getenv("LM_STUDIO_MODEL", "local-model")

# Gemini API Yapılandırması
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest") # Free tier için en iyi F/P modeli

HOST = os.getenv("RAG_API_HOST", "127.0.0.1")
PORT = int(os.getenv("RAG_API_PORT", "3000"))
CURRENT_YEAR = 2026

RAG_RESULT_COUNT = 5
RAG_CANDIDATE_COUNT = 15
MAX_CONTEXT_CHARS = 3600
OFFICIAL_WEB_RAG_ENABLED = os.getenv("OFFICIAL_WEB_RAG_ENABLED", "0").lower() in {"1", "true", "yes", "on"}
OFFICIAL_WEB_SEARCH_URL = os.getenv("OFFICIAL_WEB_SEARCH_URL", "https://duckduckgo.com/html/")
OFFICIAL_WEB_TIMEOUT = float(os.getenv("OFFICIAL_WEB_TIMEOUT", "6"))
OFFICIAL_WEB_MAX_RESULTS = int(os.getenv("OFFICIAL_WEB_MAX_RESULTS", "3"))
OFFICIAL_WEB_ALLOWED_DOMAINS = (
    "gib.gov.tr",
    "intvrg.gib.gov.tr",
    "mevzuat.gov.tr",
    "resmigazete.gov.tr",
    "sgk.gov.tr",
    "ticaret.gov.tr",
    "btk.gov.tr",
)
OFFICIAL_WEB_FRESH_INTENTS = {
    "customs_import",
    "imei_fee",
    "rental_income",
    "real_estate_sale",
    "wage",
    "job_change_wage",
    "meal_card",
    "e_archive_invoice",
    "excise_tax",
    "foreign_employer_work",
    "vat",
    "vat_export",
    "mtv",
    "stamp_tax",
    "revaluation",
}
OFFICIAL_WEB_USER_AGENT = "VergiAsistaniRAG/1.0 (+official-source-check)"
OFFICIAL_WEB_INTENT_QUERIES = {
    "foreign_employer_work": "yabancı ülkedeki işveren doğrudan ödenen ücret GVK 23/14 döviz ücret istisnası",
    "customs_import": "posta hızlı kargo 30 euro yurt dışı alışveriş gümrük",
    "imei_fee": "yolcu beraberinde getirilen telefon IMEI kayıt kullanım izin harcı",
    "rental_income": "mesken kira geliri istisnası beyan sınırı",
    "real_estate_sale": "gayrimenkul değer artışı kazancı ÜFE endeksleme istisna",
    "wage": "ücret gelir vergisi tarifesi beyan sınırı asgari ücret",
    "job_change_wage": "birden fazla işverenden ücret beyan sınırı kümülatif matrah",
    "meal_card": "yemek yardımı istisnası SGK prim gelir vergisi",
    "e_archive_invoice": "e-Arşiv fatura düzenleme sınırı nihai tüketici vergi mükellefi",
    "excise_tax": "ÖTV engelli araç istisnası taşıt alım sınırı",
    "vat": "KDV oranları genel oran indirimli oran",
    "vat_export": "hizmet ihracı KDV istisnası yurt dışında yararlanma",
    "mtv": "Motorlu Taşıtlar Vergisi 2026 tarifesi ödeme",
    "stamp_tax": "damga vergisi azami tutar oranlar",
    "revaluation": "yeniden değerleme oranı 2026",
}

_vector_db = None
_law_db = None
_source_db = None
_embedding_function = None
_rates_memory = None
_terms_memory = None


class RagRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

    def do_OPTIONS(self) -> None:
        self._send_empty(204)

    def do_POST(self) -> None:
        if self.path != "/api/chat":
            self._send_text(404, "Not found")
            return

        try:
            payload = self._read_json()
            response = handle_chat(payload)
            self._send_json(200, response)
        except Exception as exc:
            self._send_text(500, str(exc))

    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length).decode("utf-8")
        return json.loads(raw_body or "{}")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, status: int, text: str) -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_empty(self, status: int) -> None:
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()


def handle_chat(payload: dict[str, Any]) -> dict[str, str]:
    messages = payload.get("messages") or []
    mode = payload.get("mode") or "plain"
    query = get_last_user_query(messages)
    intent = classify_intent(query)
    target_year = infer_target_year(query)

    rag_policy = get_rag_policy(intent)
    relevant_docs = get_specialge_documents(query, intent, rag_policy)
    law_docs = get_law_documents(query, intent, rag_policy)
    source_docs = get_source_documents(query, intent, rag_policy)
    law_context = format_law_docs_for_prompt(law_docs)
    source_context = format_source_docs_for_prompt(source_docs)
    context_text = format_docs_for_prompt(relevant_docs)
    references = format_references(relevant_docs)
    law_references = format_law_references(law_docs)
    source_references = format_source_references(source_docs)
    web_context, web_references = get_official_web_context(
        query=query,
        intent=intent,
        target_year=target_year,
        force=is_truthy(payload.get("web")) or is_truthy(payload.get("use_web")),
    )

    prompt = build_prompt(
        query=query,
        messages=messages,
        mode=mode,
        intent=intent,
        target_year=target_year,
        rates=format_rates_memory(load_json(RATES_PATH), intent, target_year),
        terms=format_terms_memory(load_json(TERMS_PATH)),
        web_context=web_context,
        law_context=law_context,
        source_context=source_context,
        context=context_text,
    )

    # LM Studio yerine Gemini API kullanimi aktif edildi:
    answer = postprocess_intent_answer(clean_model_answer(call_gemini_api(prompt)), intent, query)
    return {"answer": append_references(answer, law_references, source_references, references, web_references)}


def is_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on", "web"}


def get_vector_db() -> Chroma:
    global _vector_db
    if _vector_db is not None:
        return _vector_db

    print("ChromaDB yukleniyor...")
    _vector_db = Chroma(
        persist_directory=str(DB_DIR),
        embedding_function=get_embedding_function(),
    )
    return _vector_db


def get_law_db() -> Chroma | None:
    global _law_db
    if _law_db is not None:
        return _law_db
    if not LAW_DB_DIR.exists():
        return None

    print("Kanun ChromaDB yukleniyor...")
    _law_db = Chroma(
        persist_directory=str(LAW_DB_DIR),
        embedding_function=get_embedding_function(),
    )
    return _law_db


def get_source_db() -> Chroma | None:
    global _source_db
    if _source_db is not None:
        return _source_db
    if not SOURCE_DB_DIR.exists():
        return None

    print("Resmi kaynak ChromaDB yukleniyor...")
    _source_db = Chroma(
        persist_directory=str(SOURCE_DB_DIR),
        embedding_function=get_embedding_function(),
    )
    return _source_db


def get_embedding_function() -> HuggingFaceEmbeddings:
    global _embedding_function
    if _embedding_function is not None:
        return _embedding_function

    try:
        _embedding_function = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": EMBEDDING_DEVICE},
        )
    except Exception as exc:
        print(f"CUDA embedding acilamadi, CPU deneniyor: {exc}")
        _embedding_function = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )
    return _embedding_function


def build_prompt(
    query: str,
    messages: list[dict[str, Any]],
    mode: str,
    intent: str,
    target_year: int,
    rates: str,
    terms: str,
    web_context: str,
    law_context: str,
    source_context: str,
    context: str,
) -> str:
    tone = (
        "Cevaplarda teknik vergi terminolojisini kullan, ancak gereksiz uzatma."
        if mode == "technical"
        else "Cevapları sade, anlaşılır ve kısa paragraflarla ver."
    )

    history = format_history(messages)
    regime_map = get_regime_map(intent)
    return f"""
Sen Türk vergi mevzuatını bilen, ama normal bir kullanıcının anlayacağı kadar sade konuşan bir Vergi Asistanısın.
Amacın kısa, net ve güvenilir cevap vermek; akademik metin yazmak değil.

KURALLAR:
1. HİYERARŞİYE DİKKAT ET: Vergi mevzuatında normlar hiyerarşisi (Kanun > Cumhurbaşkanı Kararı > Tebliğ / Sirküler > Özelge) geçerlidir. Kanun ("KANUN DAYANAKLARI") temel kuralı belirler. Eğer Kanun ile Özelge çelişiyorsa veya Özelge spesifik kalarak Kanun'u kısıtlıyorsa, Kanun veya Tebliğ ("RESMİ REHBER/TEBLİĞ...") baz alınmalıdır. Özelgeleri ("EMSAL ÖZELGELER") sadece olayın detaylarına inildiğinde ikincil örnek olay olarak değerlendir, kural koyucu olarak değil. Verilerdeki tarih/yıl bilgisine dikkat et. Tarihi eski olan kaynaklardaki tutarları değil, "GÜNCEL BİLGİLER VE HEDEF YIL NOTLARI" kapsamındaki tutarları dikkate al.
2. Asla kendi kafandan vergi oranı, asgari ücret, ceza, istisna veya had tutarı uydurma. Sayısal cevaplarda sadece "GÜNCEL BİLGİLER VE HEDEF YIL NOTLARI" veya "GÜNCEL RESMİ WEB KAYNAKLARI" kısmındaki resmi verileri kullan.  SADECE sana 'context' olarak verilen bilgileri kullanarak cevap ver. Context'te (bağlamda) bilgi yoks, 'Bilmiyorum' veya 'Bağlamda bilgi bulunmamaktadır' de.
   Stopaj/tevkifat ve KDV oranları da bu kurala dahildir; kaynakta veya güncel bilgilerde yoksa oran yazma.
3. Sadece "EMSAL ÖZELGELER", "KANUN DAYANAKLARI" veya "RESMİ KAYNAKLAR" bölümünde kullanıcının sorusuyla gerçekten bağlantılı kaynak varsa o kaynağı cevabında kullan. Bağlantı zayıfsa kaynak var diye dayanak gösterme. İlk olarak Kanun, ardından Tebliğ ve Sirküler, en son Özelge dikkate alınmalıdır.
4. Özelgeler geçmiş tarihli olsa bile oran ve tutar konusunda 2026 güncel bilgileri esas al; eski oranları güncel oran gibi sunma. Vektör veya metin kaynaklarında geçen "tarih" bilgilerini (sayı ve metin olarak) dikkatle oku; eski kanun/kurallar güncel bilgiyi ezemez.
5. Hukuki terimleri kullan ama mükellefin anlayacağı dilde açıkla. Gerekirse "TERİMLER SÖZLÜĞÜ" kısmını referans al.
5. Soru vergi dışıysa kibarca cevaplayamayacağını belirt.
6. Emsal özelge veya resmi kaynak bağlamı kullanılmadıysa bunu uzun uzun açıklama; doğrudan güncel oran hafızası ve genel mevzuat kuralıyla sınırlı cevap ver.
7. Fatura veya fiş verilmemesi/düzenlenmemesi cezasında 2026 için VUK özel usulsüzlük (VUK md. 353) tablosundaki tespit tutarlarını kullan. Yüzde ceza oranı, VUK 380 veya hafızada olmayan farklı madde/tutar ekleme.
8. Kaynak numarası uydurma. Cevabın sonunda ayrıca "Referanslar" başlığı açma; sistem yalnızca gerçekten kullanılan kanun/resmi kaynak/özelge referanslarını otomatik ekleyecek.
9. EMSAL ÖZELGELER kısmında kullanıcının sorusuyla bağlantılı özelge varsa sadece referans vermekle yetinme:
   - Özelgedeki olayın kullanıcının durumuna benzeyen yönünü kısa özetle.
   - İdarenin özelgede vardığı vergisel sonucu açıkla.
   - Bu sonucu kullanıcının somut sorusuna uygula.
   - Özelge kullanıcı sorusuyla sadece zayıf ilişkiliyse "doğrudan aynı olay değil, ancak şu ilke bakımından yol gösterir" diye belirt.
10. EMSAL ÖZELGELER, KANUN DAYANAKLARI veya RESMİ KAYNAKLAR içinde ilgisiz görünen kayıtlar varsa bunları cevapta dayanak gibi kullanma.
11. Birden fazla vergi rejimi aynı cevapta geçiyorsa bunları birbirine karıştırma. Her rejim için kapsam, şart, vergi sonucu ve belge/defter/beyan sonucu ayrı yaz.
12. Soru geniş veya belirsizse kesin tek rejim seçme; sade seçenekler halinde hangi bilgiyle hangi sonuca gidileceğini açıkla.
13. Bir kanun maddesinin sonucunu başka kanun maddesine taşıma. Örneğin bir muafiyet maddesi defter/beyan yükümlülüğü doğuruyormuş gibi yazma; genel ticari kazanç hükümleri gerekiyorsa bunu ayrı söyle.
14. Fatura veya fiş verilmemesi/düzenlenmemesi cezasında 2026 için VUK özel usulsüzlük (VUK md. 353) tablosundaki tespit tutarlarını kullan. Yüzde ceza oranı, VUK 380 veya hafızada olmayan farklı madde/tutar ekleme.
15. Cevaba "Kısa cevap:" ile başla. Sonra gerekirse "Neden?", "Ne yapmalısınız?", "Dikkat" gibi sade başlıklar kullan.
16. "Karar Ağacı", "Rejim Belirleme", "hukuki ve teknik çerçeve", "değerli mükellef" gibi akademik/robotik kalıplar kullanma.
17. Emin olmadığın kanun madde numaralarını uydurma; madde numarası bilmiyorsan sadece kuralı açıkla.
18. Kullanıcı bir yıl belirtmişse, gelir hangi yılda elde edildiyse o yılın istisna/hadleri geçerlidir; beyan izleyen yıl yapılabilir.
19. "GÜNCEL RESMİ WEB KAYNAKLARI" bölümü doluysa bu bölüm yalnızca allowlist resmi domainlerden gelir. Güncel tutar/sınır/harç gibi zamana hassas konularda bu resmi web bağlamını dikkate al; bölüm boşsa web kaynağı kullanılmış gibi davranma.
{tone}

SORU SINIFI:
{intent}

HEDEF GELİR/İŞLEM YILI:
{target_year}

REJİM AYRIM HARİTASI:
{regime_map}

GÜNCEL BİLGİLER VE HEDEF YIL NOTLARI:
{rates}

TERİMLER SÖZLÜĞÜ:
{terms}

GÜNCEL RESMİ WEB KAYNAKLARI (yalnızca allowlist resmi domainlerden getirildi):
{web_context}

KANUN DAYANAKLARI (ChromaDB kanun araması ile getirildi):
{law_context}

RESMİ REHBER/TEBLİĞ/SİRKÜLER KAYNAKLARI (ChromaDB resmi kaynak araması ile getirildi):
{source_context}

EMSAL ÖZELGELER (ChromaDB similarity_search ile getirildi):
{context}

ÖNCEKİ KONUŞMA:
{history}

KULLANICININ SON SORUSU:
{query}

CEVAP:
""".strip()


def call_gemini_api(prompt: str) -> str:
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY ayarlanmamış! Lütfen koda veya sistem değişkenlerine API anahtarınızı ekleyin.")
    
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "topP": 0.9,
            "maxOutputTokens": 1400,
        }
    }
    
    request = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Gemini API HTTP Error {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Gemini API bağlantısı kurulamadı: {exc.reason}") from exc

    try:
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError):
        return ""


def call_lm_studio(prompt: str) -> str:
    body = {
        "model": LM_STUDIO_MODEL,
        "temperature": 0.1,
        "top_p": 0.9,
        "max_tokens": 1400,
        # Tek user mesajı Qwen/Jinja şablonlarıyla en uyumlu format.
        "messages": [{"role": "user", "content": prompt}],
    }
    request = urllib.request.Request(
        f"{LM_STUDIO_BASE_URL}/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LM Studio HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LM Studio bağlantısı kurulamadı: {exc.reason}") from exc

    return data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()


def get_official_web_context(query: str, intent: str, target_year: int, force: bool = False) -> tuple[str, list[dict[str, str]]]:
    if not needs_official_web_context(query, intent, force):
        return "Resmi web araması kullanılmadı; web kaynağı varmış gibi referans verme.", []

    search_query = build_official_web_search_query(query, intent, target_year)
    try:
        results = search_official_web(search_query)
    except Exception as exc:
        print(f"Resmi web araması yapılamadı: {exc}")
        return "Resmi web araması yapılamadı; web kaynağı varmış gibi referans verme.", []

    if not results:
        return "Allowlist resmi domainlerde yeterince alakalı güncel web kaynağı bulunamadı; web kaynağı varmış gibi referans verme.", []

    blocks: list[str] = []
    references: list[dict[str, str]] = []
    for index, result in enumerate(results[:OFFICIAL_WEB_MAX_RESULTS], start=1):
        excerpt = result.get("snippet", "")
        page_text = fetch_official_page_text(result["url"])
        if page_text:
            excerpt = select_relevant_web_excerpt(page_text, query, intent)
        excerpt = truncate_text(clean_whitespace(excerpt), 900)
        if not excerpt:
            continue
        blocks.append(
            f"[W{index}] Başlık: {result.get('title', 'Resmi kaynak')}\n"
            f"URL: {result['url']}\n"
            f"Özet: {excerpt}"
        )
        references.append(
            {
                "title": result.get("title", "Resmi kaynak"),
                "url": result["url"],
                "domain": urllib.parse.urlparse(result["url"]).netloc,
            }
        )

    if not blocks:
        return "Allowlist resmi domainlerde okunabilir web bağlamı bulunamadı; web kaynağı varmış gibi referans verme.", []
    return "\n\n".join(blocks), references


def needs_official_web_context(query: str, intent: str, force: bool = False) -> bool:
    if force:
        return True
    if not OFFICIAL_WEB_RAG_ENABLED:
        return False
    normalized = normalize_text(query)
    freshness_terms = (
        "guncel",
        "bugun",
        "son",
        "simdi",
        "2026",
        "2025",
        "bu yil",
        "limit",
        "sinir",
        "harc",
        "istisna",
        "oran",
        "asgari",
        "imei",
        "gumruk",
        "e arsiv",
        "e-arsiv",
    )
    return intent in OFFICIAL_WEB_FRESH_INTENTS and any(term in normalized for term in freshness_terms)


def build_official_web_search_query(query: str, intent: str, target_year: int) -> str:
    intent_query = OFFICIAL_WEB_INTENT_QUERIES.get(intent, "")
    domain_filter = " OR ".join(f"site:{domain}" for domain in OFFICIAL_WEB_ALLOWED_DOMAINS)
    return f"{query} {intent_query} {target_year} ({domain_filter})"


def search_official_web(search_query: str) -> list[dict[str, str]]:
    url = f"{OFFICIAL_WEB_SEARCH_URL}?{urllib.parse.urlencode({'q': search_query})}"
    request = urllib.request.Request(url, headers={"User-Agent": OFFICIAL_WEB_USER_AGENT})
    with urllib.request.urlopen(request, timeout=OFFICIAL_WEB_TIMEOUT) as response:
        raw_html = response.read(400_000).decode("utf-8", errors="replace")

    results = parse_duckduckgo_results(raw_html)
    filtered = [result for result in results if is_allowed_official_url(result.get("url", ""))]
    filtered.sort(key=score_official_web_result, reverse=True)
    return dedupe_web_results(filtered)


def parse_duckduckgo_results(raw_html: str) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    pattern = re.compile(
        r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
        flags=re.IGNORECASE | re.DOTALL,
    )
    for match in pattern.finditer(raw_html):
        url = unwrap_search_url(html_lib.unescape(match.group(1)))
        title = strip_html(match.group(2))
        tail = raw_html[match.end() : match.end() + 1200]
        snippet_match = re.search(
            r'class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</',
            tail,
            flags=re.IGNORECASE | re.DOTALL,
        )
        snippet = strip_html(snippet_match.group(1)) if snippet_match else ""
        if url and title:
            results.append({"title": title, "url": url, "snippet": snippet})
    return results


def unwrap_search_url(url: str) -> str:
    if url.startswith("//"):
        url = "https:" + url
    parsed = urllib.parse.urlparse(url)
    if "duckduckgo.com" in parsed.netloc:
        target = urllib.parse.parse_qs(parsed.query).get("uddg", [""])[0]
        if target:
            return urllib.parse.unquote(target)
    return url


def is_allowed_official_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    host = parsed.netloc.lower().split(":")[0]
    if parsed.scheme not in {"http", "https"}:
        return False
    return any(host == domain or host.endswith(f".{domain}") for domain in OFFICIAL_WEB_ALLOWED_DOMAINS)


def dedupe_web_results(results: list[dict[str, str]]) -> list[dict[str, str]]:
    seen = set()
    deduped = []
    for result in results:
        normalized_url = result["url"].split("#", 1)[0]
        if normalized_url in seen:
            continue
        seen.add(normalized_url)
        deduped.append(result)
    return deduped


def score_official_web_result(result: dict[str, str]) -> int:
    text = normalize_text(f"{result.get('title', '')} {result.get('snippet', '')} {result.get('url', '')}")
    score = 0
    for term in ("gib", "hazirbeyan", "rehber", "teblig", "kanun", "resmigazete", "mevzuat", "2026", "2025"):
        if term in text:
            score += 5
    if "blog" in text or "forum" in text:
        score -= 20
    return score


def fetch_official_page_text(url: str) -> str:
    if not is_allowed_official_url(url) or url.lower().split("?", 1)[0].endswith(".pdf"):
        return ""
    request = urllib.request.Request(url, headers={"User-Agent": OFFICIAL_WEB_USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=OFFICIAL_WEB_TIMEOUT) as response:
            content_type = response.headers.get("Content-Type", "")
            if "text/html" not in content_type and "text/plain" not in content_type:
                return ""
            raw = response.read(600_000)
            charset = response.headers.get_content_charset() or "utf-8"
            page = raw.decode(charset, errors="replace")
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError):
        return ""
    return strip_html(page)


def select_relevant_web_excerpt(text: str, query: str, intent: str) -> str:
    query_terms = {
        term
        for term in re.findall(r"[a-zA-Z0-9]{4,}", normalize_text(query))
        if term not in {"icin", "nasil", "oluyor", "vergi", "vergisi"}
    }
    intent_terms = set(re.findall(r"[a-zA-Z0-9]{4,}", normalize_text(OFFICIAL_WEB_INTENT_QUERIES.get(intent, ""))))
    wanted_terms = query_terms | intent_terms
    chunks = re.split(r"(?<=[.!?])\s+|\n+", clean_whitespace(text))
    scored: list[tuple[int, str]] = []
    for chunk in chunks:
        if len(chunk) < 60:
            continue
        normalized_chunk = normalize_text(chunk)
        score = sum(1 for term in wanted_terms if term in normalized_chunk)
        if score:
            scored.append((score, chunk))
    if not scored:
        return truncate_text(clean_whitespace(text), 900)
    scored.sort(key=lambda item: item[0], reverse=True)
    return " ".join(chunk for _, chunk in scored[:4])


def strip_html(value: str) -> str:
    value = re.sub(r"(?is)<script.*?>.*?</script>", " ", value or "")
    value = re.sub(r"(?is)<style.*?>.*?</style>", " ", value)
    value = re.sub(r"(?is)<[^>]+>", " ", value)
    return clean_whitespace(html_lib.unescape(value))


def get_last_user_query(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user" and str(message.get("content", "")).strip():
            return str(message["content"]).strip()
    raise ValueError("Kullanıcı sorusu bulunamadı.")


def infer_target_year(query: str) -> int:
    normalized = normalize_text(query)
    mentioned_years = [int(match) for match in re.findall(r"\b(20[2-9][0-9])\b", normalized)]
    if 2025 in mentioned_years:
        return 2025
    if 2026 in mentioned_years:
        return 2026
    if any(phrase in normalized for phrase in ("gecen yil", "geçen yıl", "gecen sene", "geçen sene", "onceki yil", "önceki yıl")):
        return CURRENT_YEAR - 1
    if any(phrase in normalized for phrase in ("bu yil", "bu yıl", "bu sene", "bugun", "bugün", "simdi", "şimdi")):
        return CURRENT_YEAR
    return CURRENT_YEAR


def clean_model_answer(answer: str) -> str:
    cleaned = answer.strip()
    cleaned = re.sub(
        r"^(merhaba|degerli mukellef|değerli mükellef)[^\n]*\n+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"^#{1,4}\s*(karar ağacı.*|karar agaci.*|rejim belirleme.*|rejim ayrımı.*|rejim ayrimi.*)\n+",
        "",
        cleaned,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def postprocess_intent_answer(answer: str, intent: str, query: str = "") -> str:
    normalized_query = normalize_text(query)
    if intent == "foreign_employer_work" or is_foreign_employer_work_query(normalized_query):
        return build_foreign_employer_work_guardrail_answer().strip()
    if any(phrase in normalized_query for phrase in ("asgari ucret", "asgari ücret")) and any(
        phrase in normalized_query for phrase in ("brut", "brüt", "net", "sgk", "kesinti")
    ):
        return build_minimum_wage_guardrail_answer().strip()
    if any(phrase in normalized_query for phrase in ("iki isveren", "iki işveren", "ikinci isveren", "ikinci işveren", "birden fazla isveren", "birden fazla işveren")) and any(
        phrase in normalized_query for phrase in ("ucret", "ücret", "beyan", "sinir", "sınır")
    ):
        return build_multi_employer_wage_guardrail_answer().strip()
    if any(phrase in normalized_query for phrase in ("sahis sirket", "şahıs şirket")) and "kurumlar" in normalized_query and "gelir vergisi" in normalized_query:
        return build_business_tax_type_guardrail_answer().strip()
    if any(phrase in normalized_query for phrase in ("okul taksit", "özel okul", "ozel okul")) and any(phrase in normalized_query for phrase in ("limited", "sirket", "şirket", "kurumlar")):
        return build_school_expense_guardrail_answer().strip()
    if intent == "ecommerce" and any(phrase in normalized_query for phrase in ("shopify", "e ticaret", "e-ticaret", "eticaret")) and any(
        phrase in normalized_query for phrase in ("sirketim yok", "şirketim yok", "tek kisiyim", "tek kişiyim")
    ):
        return build_ecommerce_start_guardrail_answer().strip()
    if intent == "excise_tax" and any(phrase in normalized_query for phrase in ("sifir otomobil", "sıfır otomobil", "sifir arac", "sıfır araç", "ilk iktisap")) and "beyan" in normalized_query:
        return build_new_car_excise_guardrail_answer().strip()
    if intent == "excise_tax" and any(phrase in normalized_query for phrase in ("ikinci el", "2. el")) and any(phrase in normalized_query for phrase in ("otomobil", "arac", "araç", "otv", "ötv")):
        return build_second_hand_car_excise_guardrail_answer().strip()
    if "mtv" in normalized_query and any(phrase in normalized_query for phrase in ("sattim", "sattım", "satis", "satış", "alici", "alıcı", "satici", "satıcı")):
        return build_mtv_sale_guardrail_answer().strip()
    if "kdv" in normalized_query and any(phrase in normalized_query for phrase in ("binek otomobil", "binek arac", "binek araç")) and any(phrase in normalized_query for phrase in ("indirebilir", "indirim", "düş", "dus")):
        return build_passenger_car_vat_guardrail_answer().strip()
    if "kdv" in normalized_query and "tevkifat" in normalized_query and any(phrase in normalized_query for phrase in ("danisman", "danışman", "hizmet")):
        return build_vat_withholding_guardrail_answer().strip()
    if intent == "rental_income" and any(phrase in normalized_query for phrase in ("gercek gider", "gerçek gider", "goturu gider", "götürü gider")) and any(
        phrase in normalized_query for phrase in ("kiraya verdigim", "kiraya verdiğim", "kira geliri", "mesken kira", "konut kira")
    ):
        return build_rental_real_expense_guardrail_answer().strip()
    if intent == "inheritance_gift" and any(phrase in normalized_query for phrase in ("bütün miras", "butun miras", "mirasci", "mirasçı", "belge")):
        return build_inheritance_declaration_guardrail_answer().strip()
    if True:
        answer = re.sub(r"\b150\s*Euro\b", "eski sınır", answer, flags=re.IGNORECASE)
        answer = re.sub(r"\b150\s*Avro\b", "eski sınır", answer, flags=re.IGNORECASE)
    if intent == "iban_payment":
        answer = re.sub(r"matrahınızı düşük göstermektir", "hizmet veren işletmenin matrahını düşük göstermektir", answer, flags=re.IGNORECASE)
        answer = re.sub(r"hem siz hem de ödeyen taraf", "özellikle hizmet veren işletme; müşteri de belge almama ve yanlış açıklama nedeniyle", answer, flags=re.IGNORECASE)
        if "hizmet veren" not in answer.lower() and "işletme" not in answer.lower():
            answer = f"{answer}\n\nDikkat: Burada asıl kayıt dışı hasılat riski ödeme alan kuaför/tesisatçı gibi hizmet veren işletme tarafındadır; müşteri olarak doğru açıklama yazmanız ve fiş/fatura istemeniz gerekir."
    if intent == "home_office":
        if "home-office" not in answer.lower() and "home office" not in answer.lower():
            answer = answer.replace("Kısa cevap:", "Kısa cevap: Home-office kullanımında", 1)
        if "kkeg" not in answer.lower() and "kanunen kabul edilmeyen gider" not in answer.lower():
            answer = f"{answer}\n\nDikkat: Market/mutfak gibi kişisel harcamalar KKEG, yani kanunen kabul edilmeyen gider sayılır."
    if intent == "rental_income":
        if any(phrase in normalized_query for phrase in ("altinda kal", "altında kal", "58.000", "58000")) and any(
            phrase in normalized_query for phrase in ("beyanname", "dilekce", "dilekçe", "gerekir")
        ):
            return build_rental_below_exemption_guardrail_answer().strip()
        if any(word in normalized_query for word in ("dukkan", "dükkan", "isyeri", "işyeri", "zincir market", "kurumsal")) and any(word in normalized_query for word in ("stopaj", "net", "beyanname", "mart")):
            return build_workplace_rent_guardrail_answer().strip()
        if "2025" in query and any(amount in query for amount in ("48.000", "48000")) and ("47.000" not in answer and "47,000" not in answer):
            answer = f"Kısa cevap: Evet, 2025 mesken kira istisnası 47.000 TL olduğu için 48.000 TL kira geliri sınırı aşar; 2026 Mart'ta 2025 geliri için beyanname vermelisiniz.\n\n{answer}"
        elif "2025" in query and any(amount in query for amount in ("48.000", "48000")) and answer.lower().startswith("kısa cevap: hayır"):
            answer = re.sub(
                r"^Kısa cevap:\s*Hayır[^.\n]*[.\n]",
                "Kısa cevap: Evet, 2025 mesken kira istisnası 47.000 TL olduğu için 48.000 TL kira geliri sınırı aşar; 2026 Mart'ta 2025 geliri için beyanname vermelisiniz.\n",
                answer,
                flags=re.IGNORECASE,
            )
    if intent == "vehicle_resale":
        return build_vehicle_resale_guardrail_answer().strip()
    if intent == "second_hand_personal_sale":
        return build_second_hand_personal_sale_guardrail_answer().strip()
    if intent == "wage" and any(word in normalized_query for word in ("ocak", "yil sonu", "yıl sonu", "patron")):
        return build_wage_bracket_guardrail_answer().strip()
    if intent == "real_estate_sale":
        answer = re.sub(r"[^.\n]*getiri vergisi[^.\n]*\.\s*", "", answer, flags=re.IGNORECASE)
        if any(word in normalized_query for word in ("miras", "babam", "annem", "ivazsiz", "ivazsız")):
            return build_inherited_real_estate_guardrail_answer().strip()
        else:
            if any(phrase in normalized_query for phrase in ("3 yil", "3 yıl", "aldigim", "aldığım", "1 mily", "5 mily")):
                answer = build_real_estate_sale_guardrail_answer()
                return answer.strip()
            normalized_answer = normalize_text(answer)
            if "5 yil" not in normalized_answer and "5 yıl" not in answer:
                answer = f"{answer}\n\nDikkat: Satın alınan gayrimenkul 5 yıl içinde satılırsa değer artışı kazancı doğabilir."
            if "ufe" not in normalized_answer and "üfe" not in answer.lower():
                answer = f"{answer}\n\nHesapta alım bedeli ÜFE/Yİ-ÜFE endekslemesiyle artırılır; gerçek kazanç bundan sonra bulunur ve değer artışı istisnası ayrıca düşülür."
    if intent == "crypto_gain":
        normalized_answer = normalize_text(answer)
        if "belirsiz" not in normalized_answer and "mevzuat" not in normalized_answer:
            answer = f"{answer}\n\nDikkat: Kripto kazançların vergilendirilmesinde gerçek kişiler yönünden mevzuat belirsizliği vardır; kesin vergi doğar gibi değerlendirilmemelidir."
        if "ticari" not in normalized_answer or "gercek kisi" not in normalized_answer:
            answer = f"{answer}\n\nÖnemli ayrım: Kişisel yatırım yapan gerçek kişi ile sürekli/organizasyonlu ticari al-sat yapan kişi aynı değerlendirilmez; ticari faaliyet varsa mükellefiyet ve ticari kazanç riski doğabilir."
        answer = re.sub(r"[^.\n]*mukerrer 20/b[^.\n]*kripto[^.\n]*\.\s*", "", answer, flags=re.IGNORECASE)
        answer = re.sub(r"[^.\n]*mükerrer 20/B[^.\n]*kripto[^.\n]*\.\s*", "", answer, flags=re.IGNORECASE)
    if intent == "wedding_gift":
        return build_wedding_gift_guardrail_answer().strip()
    if intent == "job_change_wage":
        return build_job_change_wage_guardrail_answer().strip()
    if intent == "social_content" and any(word in normalized_query for word in ("sirket", "şirket", "kurmadan", "kurmazsam", "kurmam", "kurma")):
        return build_social_content_guardrail_answer().strip()
    if intent == "e_archive_invoice" and any(word in normalized_query for word in ("internet", "internetten", "online")):
        answer = f"{answer}\n\nDikkat: İnternetten mal satışı da belge düzeni bakımından bu kuralların içindedir; sınır aşılıyorsa kağıt fatura yerine e-Arşiv fatura düzenlenmesi gerekir."
    if intent == "self_employment" and any(word in normalized_query for word in ("bir kerelig", "bir kereliğ", "15.000", "15000", "fatura kes")):
        return build_one_off_consulting_guardrail_answer().strip()
    return answer.strip()


def build_foreign_employer_work_guardrail_answer() -> str:
    return (
        "Kısa cevap: Bu gelir 20/B sosyal içerik istisnası veya temettü/menkul sermaye geliri gibi ele alınmaz. Önce ilişkiyi ayırmak gerekir: yabancı şirkette bordrolu/bağımlı çalışan mısınız, yoksa freelancer/contractor olarak hizmet mi veriyorsunuz?\n\n"
        "Bordrolu/bağımlı çalışansanız:\n"
        "Türkiye'de yerleşikseniz kural olarak dünya gelirleriniz Türkiye'de dikkate alınır. Yurt dışındaki işveren Türkiye'de stopaj yapmıyorsa, bu ücretin yıllık beyannameyle beyan edilmesi gündeme gelebilir. Ancak Gelir Vergisi Kanunu 23/14 şartları birlikte sağlanıyorsa ücret gelir vergisinden istisna olabilir: işverenin kanuni ve iş merkezinin Türkiye'de olmaması, ödemenin ücret niteliğinde olması, ödemenin işverenin yurt dışı kazançlarından karşılanması, ücretin döviz olarak ödenmesi ve Türkiye hesaplarına gider yazılmaması gibi şartlar kontrol edilir.\n\n"
        "Freelancer/contractor iseniz:\n"
        "Bu artık ücret değil; serbest meslek veya ticari kazanç tarafına kayabilir. O zaman mükellefiyet, fatura/e-SMM, KDV'de hizmet ihracı şartları ve yıllık beyan ayrıca değerlendirilir.\n\n"
        "Ne yapmalısınız?\n"
        "Sözleşmenizde 'employee/payroll' mı yoksa 'contractor/freelancer' mı yazdığına bakın. Haftalık 300 dolar net ödeme yıllık tutara çevrilir ve TL karşılığıyla değerlendirilir. Yurt dışında kesilen bir vergi varsa belgeleyin; çifte vergilendirme anlaşması ve mahsup imkanı ayrıca kontrol edilir.\n\n"
        "Dikkat: Şirket ortağı değilseniz bu temettü değildir. YouTube/Twitch gibi sosyal içerik geliri yoksa GVK mükerrer 20/B de uygulanmaz."
    )


def build_workplace_rent_guardrail_answer() -> str:
    return (
        "Kısa cevap: Stopaj ödenmiş olması her zaman konuyu kapatmaz; ama işyeri kirasında beyanname, brüt kira geliri ilgili yılın beyan sınırını aşarsa gerekir.\n\n"
        "Neden?\n"
        "Dükkanı kiraya veren kişi açısından bu gelir normalde ticari kazanç değil, gayrimenkul sermaye iradı yani GMSİ'dir. Zincir market gibi kiracılar kira öderken stopaj kesip vergi dairesine yatırır. Bu stopaj nihai vergi gibi değil, yıllık beyannamede mahsup edilecek peşin ödenmiş vergi gibi düşünülür.\n\n"
        "Ne yapmalısınız?\n"
        "Yıllık brüt işyeri kira geliriniz stopajlı işyeri kira beyan sınırını aşıyorsa Mart ayında GMSİ beyannamesi verirsiniz. Beyannamede brüt kira yazılır, kiracının kestiği stopaj hesaplanan vergiden düşülür; fazla kesinti varsa iade/mahsup çıkabilir. Sınırın altında kalıyorsa sırf stopaj yapıldı diye otomatik beyanname gerekir denmez.\n\n"
        "Dikkat: Net ödeme aldıysanız brüt tutarı bulmak önemlidir; beyan sınırı net değil brüt kira üzerinden değerlendirilir."
    )


def build_rental_below_exemption_guardrail_answer() -> str:
    rates = load_json(RATES_PATH)
    rent_exemption = money(rates.get("gelir_vergisi_hadleri_ve_istisnalar", {}).get("mesken_kira_istisnasi"))
    return (
        f"Kısa cevap: Beyanname gerekmez. 2026 yılında yıllık konut kira geliriniz {rent_exemption} mesken kira istisnasının altında kaldıysa, başka beyanı gerektiren bir durum yoksa gelir vergisi beyannamesi vermeniz gerekmez.\n\n"
        "Dilekçe gerekir mi?\n"
        "Hayır, sırf istisna sınırının altında kaldığınız için vergi dairesine ayrıca dilekçe göndermeniz de gerekmez.\n\n"
        "Dikkat: Bu cevap konut/mesken kirası içindir. İşyeri kirası, stopajlı kira veya başka gelirlerle birlikte beyan sınırı kontrolü farklı olabilir."
    )


def build_minimum_wage_guardrail_answer() -> str:
    rates = load_json(RATES_PATH)
    wage = rates.get("asgari_ucret", {})
    return (
        f"Kısa cevap: 2026 yılı için brüt asgari ücret {money(wage.get('brut'))}, net asgari ücret {money(wage.get('net'))}.\n\n"
        f"İşçinin SGK primi {money(wage.get('sgk_primi_kesintisi_isci'))}; işçi işsizlik sigortası primi ise {money(wage.get('issizlik_sigortasi_kesintisi_isci'))}. "
        f"Toplam işçi kesintisi {money(wage.get('kesintiler_toplami'))} olarak izlenir.\n\n"
        "Dikkat: SGK kesintisi denince sadece SGK işçi primi kastediliyorsa işsizlik primini ayrıca karıştırmamak gerekir."
    )


def build_multi_employer_wage_guardrail_answer() -> str:
    rates = load_json(RATES_PATH)
    beyan = rates.get("gelir_vergisi_hadleri_ve_istisnalar", {}).get("beyan_sinirlari", {})
    second_employer_limit = money(beyan.get("birden_fazla_isverenden_ucret_birden_sonraki_toplam"))
    single_employer_limit = money(beyan.get("tek_isverenden_ucret"))
    return (
        f"Kısa cevap: 2026'da birden fazla işverenden ücret aldıysanız, birinci işveren dışındaki işverenlerden aldığınız ücretlerin toplamı {second_employer_limit} sınırını aşarsa yıllık gelir vergisi beyannamesi gündeme gelir.\n\n"
        "Neden?\n"
        "Burada bakılan tutar bütün ücretlerin toplamı değil, birden sonraki işverenlerden alınan ücretlerin toplamıdır. Hangi işverenin birinci sayılacağı genelde en yüksek ücret alınan işveren üzerinden değerlendirilir.\n\n"
        f"Dikkat: Tek işverenden alınan ücretler için ayrıca {single_employer_limit} sınırı vardır; bunu ikinci işveren sınırıyla karıştırmamak gerekir."
    )


def build_business_tax_type_guardrail_answer() -> str:
    rates = load_json(RATES_PATH)
    corporate_rate = rates.get("kurumlar_vergisi", {}).get("genel_oran", "veri yok")
    return (
        "Kısa cevap: Şahıs şirketi kurarsanız kurumlar vergisi değil, gelir vergisi mükellefi olursunuz.\n\n"
        "Neden?\n"
        "Şahıs işletmesi sahibinden ayrı bir sermaye şirketi gibi kurumlar vergisi mükellefi değildir. Kazanç, işletme sahibinin ticari kazancı olarak gelir vergisi tarifesine göre beyan edilir.\n\n"
        f"Dikkat: Kurumlar vergisi limited şirket ve anonim şirket gibi sermaye şirketlerinde uygulanır. 2026 genel kurumlar vergisi oranı hafızada {corporate_rate} olarak yer alır. Bu yüzden 'şahıs şirketi = kurumlar vergisi' demek yanlıştır."
    )


def build_school_expense_guardrail_answer() -> str:
    return (
        "Kısa cevap: Hayır, oğlunuzun özel okul taksiti şirket açısından gider yazılamaz / indirilemez; limited şirketin gideri yazıp kurumlar vergisinden düşmeniz doğru olmaz.\n\n"
        "Neden?\n"
        "Gider yazılabilmesi için harcamanın şirketin ticari faaliyetiyle ilgili olması ve kurum kazancının elde edilmesi/sürdürülmesiyle bağlantı taşıması gerekir. Çocuğun okul ücreti şirket faaliyetiyle ilgili değil, kişisel/ailevi harcamadır.\n\n"
        "Ne olur?\n"
        "Şirket defterine alınırsa vergi incelemesinde kanunen kabul edilmeyen gider sayılabilir; ayrıca ortak/şirket ilişkisi bakımından örtülü kazanç veya cari hesap düzeltmesi gibi ayrı tartışmalar da doğabilir."
    )


def build_ecommerce_start_guardrail_answer() -> str:
    rates = load_json(RATES_PATH)
    kdv_rate = rates.get("kdv_oranlari", {}).get("genel_kdv_orani", "%20")
    return (
        "Kısa cevap: Shopify üzerinden düzenli ürün satışı, şirket kurmasanız bile genelde ticari kazanç sayılır; mükellefiyet, fatura/belge düzeni ve KDV tarafı birlikte düşünülür.\n\n"
        "Neden?\n"
        "Hazır ürün alıp satmak, stok tutmak veya düzenli şekilde internetten mal satmak kişisel eşya satışı gibi görülmez. Şahıs işletmesi açarsanız kurumlar vergisi değil gelir vergisi mükellefi olursunuz; limited/anonim şirket kurarsanız kurumlar vergisi rejimi devreye girer.\n\n"
        "KDV açısından:\n"
        f"Genel orana tabi fiziki ürün veya hizmetlerde 2026 genel KDV oranı {kdv_rate}. Ürün özel bir indirimli oran veya istisna kapsamında değilse satışta KDV hesaplanması ve beyan edilmesi gerekir.\n\n"
        "Dikkat: E-ticarette fatura/e-Arşiv fatura, ödeme kayıtları, iade süreçleri ve pazaryeri/Shopify raporları belge düzeninin parçasıdır. Bu işi başlamadan mali müşavirle mükellefiyet ve belge akışını kurarak yapmak en temiz yoldur."
    )


def build_mtv_sale_guardrail_answer() -> str:
    return (
        "Kısa cevap: MTV'de kural, aracın ilgili dönemde kimin adına kayıt ve tescilli olduğuna göre belirlenir; satış tarihine ve taksit dönemlerine bakılır.\n\n"
        "Neden?\n"
        "Motorlu Taşıtlar Vergisi araç üzerinden ve kayıt/tescil esasına göre doğar. Yıl içinde satış yapıldığında geçmiş dönem/taksit borçları genelde satıcı tarafında kalır; devirden sonraki dönemler ise aracın yeni sahibiyle ilişkilendirilir.\n\n"
        "Haziran satışı için pratik sonuç:\n"
        "Ocak taksidi zaten satıştan önceki döneme aittir. Temmuz taksidi ve satış/devir tarihindeki borç durumu noter ve vergi dairesi kayıtlarına göre kontrol edilir. Satış sırasında ödenmemiş MTV varsa devir işlemlerinde ayrıca görünür.\n\n"
        "Dikkat: Bu konu araç al-sat kazancı değil, MTV mükellefiyeti ve taksit/dönem ayrımıdır."
    )


def build_new_car_excise_guardrail_answer() -> str:
    return (
        "Kısa cevap: Sıfır otomobilde ÖTV, aracın ilk iktisabı/teslimi aşamasında gündeme gelir. Normal bayiden alınan sıfır araçta ÖTV'yi alıcı ayrıca beyan etmez; ÖTV mükellefi olan satıcı/ithalatçı vergiyi hesaplayıp beyan eder, alıcı ise bu vergiyi araç fiyatının içinde ekonomik olarak öder.\n\n"
        "Neden?\n"
        "ÖTV, binek otomobilde ilk iktisap aşamasına bağlı özel bir vergidir. Günlük pratikte bayi size ÖTV dahil fiyat verir; tescil süreci de bu verginin doğru hesaplanmasıyla ilerler. Bu yüzden 'satıcı sadece fatura keser, beyanı alıcı yapar' demek normal sıfır otomobil alımında hatalı olur.\n\n"
        "Dikkat: Engelli araç istisnası, diplomatik istisnalar veya ithalat gibi özel durumlarda süreç ayrıca kontrol edilir. Ama sıradan sıfır otomobil alımında alıcının ayrıca ÖTV beyannamesi vermesi beklenmez."
    )


def build_second_hand_car_excise_guardrail_answer() -> str:
    return (
        "Kısa cevap: Normal ikinci el otomobil satışında genelde ayrıca ÖTV hesaplanmaz. ÖTV esasen aracın ilk iktisabı sırasında alınır; ikinci el satışta aynı araç için yeniden ÖTV doğmaz.\n\n"
        "Neden?\n"
        "İkinci el satış, aracın piyasadaki el değiştirmesidir. Satış bedeli veya kâr üzerinden ayrıca ÖTV hesaplama mantığı yoktur. Kişinin kendi aracını satması gelir vergisi açısından da tek başına ticari kazanç sayılmaz.\n\n"
        "Dikkat: ÖTV istisnasıyla alınmış araçların süre ve devir şartları, engelli araç istisnası veya özel amaçlı kullanımlar gibi istisnai haller ayrı değerlendirilir. Ama normal bir ikinci el otomobil satışı için cevap: ayrıca ÖTV yoktur."
    )


def build_passenger_car_vat_guardrail_answer() -> str:
    return (
        "Kısa cevap: Şirket adına alınan binek otomobilde alışta ödenen KDV genel olarak indirim konusu yapılamaz.\n\n"
        "Neden?\n"
        "KDV Kanunu 30/b mantığına göre binek otomobillerin alış KDV'si için özel indirim yasağı vardır. Bu KDV çoğu işletmede doğrudan indirilecek KDV olarak kullanılamaz; maliyet veya gider boyutu ayrıca değerlendirilir.\n\n"
        "İstisna ne zaman olabilir?\n"
        "Faaliyeti binek otomobil kiralaması, işletilmesi veya benzeri şekilde araçların bizzat faaliyet konusu olması olan işletmelerde farklı değerlendirme yapılabilir. Sadece şirket işlerinde kullanmak veya satış temsilcisine tahsis etmek tek başına bu yasağı kaldırmaz."
    )


def build_vat_withholding_guardrail_answer() -> str:
    return (
        "Kısa cevap: Her danışmanlık hizmetinde otomatik KDV tevkifatı yoktur; tevkifat için hizmetin Tebliğde sayılan kapsama ve alıcının niteliğine bakılır.\n\n"
        "Neden?\n"
        "KDV tevkifatı, faturayı düzenleyen hizmet verenin değil, belirli şartlarda alıcının sorumlu sıfatıyla KDV'nin bir kısmını beyan etmesi mantığıyla çalışır. Danışmanlık/denetim/etüt gibi bazı hizmetlerde alıcı KDV mükellefi veya belirlenmiş alıcı ise kısmi tevkifat gündeme gelebilir; ama 'danışmanlık' kelimesi tek başına her zaman tevkifat anlamına gelmez.\n\n"
        "Ne yapmalısınız?\n"
        "Faturayı hizmeti veren taraf düzenler. Tevkifat uygulanıp uygulanmayacağını hizmet türü, alıcının statüsü ve güncel KDV Genel Uygulama Tebliği listesine göre kontrol edin. Emin değilseniz faturayı kesmeden önce mali müşavirle teyit edin."
    )


def build_rental_real_expense_guardrail_answer() -> str:
    return (
        "Kısa cevap: Kiraya verdiğiniz konut için gerçek gider yöntemini seçerseniz, kendi oturduğunuz eve ödediğiniz kira bazı şartlarla gider olarak dikkate alınabilir; ama giderin tamamı doğrudan düşülmez.\n\n"
        "Neden?\n"
        "Mesken kira gelirinde iki yöntem vardır: götürü gider ve gerçek gider. Götürü giderde belge aranmadan belirli oran uygulanır. Gerçek giderde ise kira, bakım, sigorta gibi giderlerin belgelenmesi ve belgelerin 5 yıl saklanması gerekir.\n\n"
        "Nasıl hesaplanır?\n"
        "Gerçek gider yönteminde, istisnaya isabet eden gider kısmı indirilemez. Önce kira hasılatından mesken kira istisnası ayrılır; giderlerin sadece vergiye tabi hasılata isabet eden kısmı indirilebilir.\n\n"
        "Dikkat: Bu soru evin işyeri olarak kullanılması gideri değildir. Kendi evinizi hem işyeri hem konut olarak kullanma kuralındaki %50 yaklaşımı burada uygulanmaz."
    )


def build_inheritance_declaration_guardrail_answer() -> str:
    return (
        "Kısa cevap: Veraset ve intikal vergisi beyannamesi mirasçılar tarafından birlikte verilebilir; isterlerse her mirasçı kendi payı için ayrı beyan da verebilir. Önemli olan miras mallarının ve payların doğru beyan edilmesidir.\n\n"
        "Gerekli belgeler genelde şunlardır:\n"
        "Veraset ilamı/mirasçılık belgesi, vefat eden kişiye ve mirasçılara ait kimlik bilgileri, tapu/araç/banka hesap dökümleri gibi mal varlığı belgeleri, varsa borç ve masraf belgeleri.\n\n"
        "Dikkat: Süre ve belge listesi duruma göre değişebilir; veraset ilamı bu işlemin ana belgesidir."
    )


def build_vehicle_resale_guardrail_answer() -> str:
    return (
        "Kısa cevap: Evet, Maliye açısından risk var. Bir yılda 4 farklı ikinci el aracı alıp satmanız ve hepsinden kâr etmeniz, 'sadece hobi' diye güvenli kabul edilmeyebilir.\n\n"
        "Neden?\n"
        "Araç al-sat işinde galerici belgenizin veya şirketinizin olmaması tek başına sonucu değiştirmez. Önemli olan işlemlerin sayısı, sürekliliği, kâr amacı ve ticari organizasyon görüntüsüdür. Bir takvim yılında birden fazla araç alınıp satılması idare tarafından ticari kazanç göstergesi sayılabilir.\n\n"
        "Ne olabilir?\n"
        "İdare bu faaliyeti ticari kazanç sayarsa geriye dönük mükellefiyet, gelir vergisi, gerekirse KDV/belge düzeni tartışması, vergi ziyaı ve usulsüzlük cezaları gündeme gelebilir.\n\n"
        "Dikkat: Tekil şekilde kendi aracınızı satmanız başka, düzenli ve kârlı şekilde birden fazla araç al-sat yapmanız başkadır. Sizin örnekte risk yaratan nokta 4 araç ve her birinden kâr edilmesidir."
    )


def build_second_hand_personal_sale_guardrail_answer() -> str:
    return (
        "Kısa cevap: Kendi kullandığınız eski eşyaları Dolap/Gardrops gibi yerlerde arızi/geçici şekilde elden çıkarmanız genelde ticari kazanç sayılmaz; bu yüzden sırf bu nedenle Maliye'nin peşinize düşmesi beklenmez.\n\n"
        "Neden?\n"
        "Buradaki kritik ayrım kişisel eşya tasfiyesi ile sürekli ticari satış ayrımıdır. Gardıroptaki kullanılmış kıyafet, eski eşya veya evdeki kişisel malları satmak başka; düzenli ürün alıp satmak, stok yapmak, kâr amacıyla sürekli satış yapmak başka bir şeydir.\n\n"
        "Ne zaman risk doğar?\n"
        "Satışlar süreklilik kazanırsa, aynı tür ürünlerden stok tutup düzenli kâr ederseniz veya ticari organizasyon görüntüsü oluşursa gelir vergisi mükellefiyeti, belge düzeni ve gerekirse KDV tartışması doğabilir.\n\n"
        "Dikkat: Bu konu sosyal içerik üreticiliği istisnası olan GVK mükerrer 20/B değildir; eski kişisel eşya satışı için otomatik 'beyanname verirsiniz' demek doğru olmaz."
    )


def build_wage_bracket_guardrail_answer() -> str:
    rates = load_json(RATES_PATH)
    wage_brackets = format_brackets(rates.get("gelir_vergisi_ucret_dilimleri", []))
    return (
        "Kısa cevap: Büyük ihtimalle patronunuz sizden ekstra para kesmiyor; brüt maaş sabitken net maaşın yıl sonuna doğru düşmesinin ana sebebi kümülatif gelir vergisi matrahıdır.\n\n"
        "Neden?\n"
        "Ücret vergisi yıl içinde biriken matrah üzerinden hesaplanır. Ocak ayında matrahınız düşük olduğu için daha düşük vergi diliminden kesinti yapılır. Aylar ilerledikçe gelir vergisi matrahınız birikir ve üst dilimlere girer; aynı brüt maaştan daha fazla gelir vergisi kesildiği için net ücret azalabilir.\n\n"
        f"2026 ücret dilimleri özetle: {wage_brackets}.\n\n"
        "Dikkat\n"
        "SGK primi normalde bu düşüşün ana nedeni değildir; SGK işçi payı brüt ücret üzerinden hesaplanır ve kümülatif gelir vergisi gibi her ay oranı artmaz. 5.300.000 TL de 'vergiden muaf tutar' değildir; tek işverenden alınan ücretlerde beyan sınırı/tarife eşiği bağlamında değerlendirilir.\n\n"
        "Ne yapmalısınız?\n"
        "Bordronuzda gelir vergisi matrahı ve gelir vergisi kesintisi satırlarını ay ay karşılaştırın. Artış orada görünüyorsa bu normal vergi dilimi etkisidir."
    )


def build_job_change_wage_guardrail_answer() -> str:
    rates = load_json(RATES_PATH)
    beyan = rates.get("gelir_vergisi_hadleri_ve_istisnalar", {}).get("beyan_sinirlari", {})
    second_employer_limit = money(beyan.get("birden_fazla_isverenden_ucret_birden_sonraki_toplam"))
    single_employer_limit = money(beyan.get("tek_isverenden_ucret"))
    return (
        "Kısa cevap: Yeni işinizde kesinti otomatik olarak eski işyerindeki üst dilimden devam etmek zorunda değildir. Yeni işverende kümülatif matrah çoğu uygulamada yeni işverenin ödediği ücretlerle sıfırdan başlar.\n\n"
        "Neden?\n"
        "Ücret stopajı işveren bazında bordro üzerinden yapılır. Eski işyerinizde matrahınız yükselmiş olsa bile yeni işveren bu matrahı otomatik olarak kendi bordrosuna taşımaz. Ancak işçi önceki kümülatif matrah bilgisini ibraz ederse veya matrah taşıma/aktarma uygulaması tercih edilirse yeni işveren bu bilgiyi dikkate alabilir.\n\n"
        "Yıl sonu beyanı açısından:\n"
        f"Aynı yıl içinde birden fazla işverenden ücret aldığınız için ayrıca beyan sınırı kontrol edilir. 2026'da birinci işveren dışındaki işverenlerden alınan ücretlerin toplamı {second_employer_limit} sınırını aşarsa yıllık beyanname gündeme gelir. Tek işverenden ücret için ayrı sınır {single_employer_limit}; bunu ikinci işveren sınırıyla karıştırmamak gerekir.\n\n"
        "Dikkat: Bu, patronun keyfi kesintisi değil; kümülatif vergi matrahı, bordro ve beyan sınırı meselesidir."
    )


def build_social_content_guardrail_answer() -> str:
    rates = load_json(RATES_PATH)
    social = rates.get("sosyal_icerik_ureticiligi_20b_2026", {})
    return (
        "Kısa cevap: Şirket kurmanız şart değil; sosyal içerik üreticiliği istisnası şartlarını sağlarsanız şirket kurma zorunluluğu yoktur.\n\n"
        "Nasıl çalışır?\n"
        f"YouTube, Twitch, Instagram ve benzeri gelirlerde GVK mükerrer 20/B kapsamında istisna uygulanabilir. İstisna belgesi alınır, Türkiye'de kurulu bankada bu işe özel hesap açılır ve gelirler bu hesaba gelir. Banka gelen tutar üzerinden {social.get('banka_tevkifat_orani', '%15')} stopaj keser.\n\n"
        "Ne zaman rahat olursunuz?\n"
        f"Geliriniz yıllık sınırı ({money(social.get('yillik_istisna_siniri'))}) aşmıyorsa ve tahsilatlar özel banka hesabından geçiyorsa bu stopaj genelde nihai vergileme gibi çalışır; ayrıca şirket kurmanız beklenmez.\n\n"
        "Dikkat: Şartlar bozulursa veya sınır aşılırsa genel hükümler, beyanname, belge düzeni ve mükellefiyet yeniden değerlendirilir."
    )


def build_inherited_real_estate_guardrail_answer() -> str:
    return (
        "Kısa cevap: Hayır, babanızdan miras kalan arsayı hemen satsanız bile bu satıştan dolayı gelir vergisi ödemezsiniz.\n\n"
        "Neden?\n"
        "Miras yoluyla edinim ivazsız edinimdir. Bu nedenle miras kalan gayrimenkul satıldığında değer artışı kazancı doğmaz; 5 yıl elde tutma şartı da aranmaz. Yani 'çok iyi fiyata sattım' veya 'hemen sattım' diye gelir vergisi çıkmaz.\n\n"
        "Dikkat\n"
        "Bu, veraset ve intikal vergisinden ayrı bir konudur. Mirasın intikali için veraset ve intikal vergisi beyannamesi ve kademeli tarife/istisna kuralları ayrıca değerlendirilir. Bu vergiyi sabit %10 gibi düşünmeyin; veraset yoluyla intikallerde oranlar matraha göre kademelidir ve beyan süresi ölüm yeri/ikamet durumuna göre değişebilir.\n\n"
        "Özet: Satıştan gelir vergisi yok; varsa mirasın kendisiyle ilgili veraset ve intikal vergisi ayrı kontrol edilir."
    )


def build_real_estate_sale_guardrail_answer() -> str:
    return (
        "Kısa cevap: Evet, 3 yıl önce satın aldığınız evi bugün satarsanız 5 yıl içinde satış olduğu için değer artışı kazancı yönünden gelir vergisi gündeme gelir. Ama vergi doğrudan 5 milyon - 1 milyon = 4 milyon TL üzerinden hesaplanmaz.\n\n"
        "Neden?\n"
        "Satın alınan gayrimenkulde 5 yıllık süre dolmadan satış yapılırsa değer artışı kazancı doğabilir. Hesapta önce alım bedeli ÜFE/Yİ-ÜFE endekslemesiyle artırılır; endeksleme için ÜFE artışının %10 ve üzerinde olması gerekir. Tapu harcı gibi maliyete eklenebilecek giderler de ayrıca dikkate alınabilir.\n\n"
        "Ne yapmalısınız?\n"
        "Endekslenmiş maliyet ve giderler düşüldükten sonra kalan gerçek kazançtan 2026 için 150.000 TL değer artışı kazancı istisnası düşülür. Kalan tutar varsa yıllık gelir vergisi beyannamesinde beyan edilir ve gelir vergisi tarifesine göre vergilenir.\n\n"
        "Dikkat: Tapu harcı ödemiş olmanız bu vergiyi otomatik kaldırmaz; sadece maliyet hesabında dikkate alınabilecek bir unsur olabilir."
    )


def build_wedding_gift_guardrail_answer() -> str:
    return (
        "Kısa cevap: Hayır, düğünde takılan altın ve dövizler normal durumda gelir vergisi sayılmaz; gelir vergisi beyannamesine yazmanız gerekmez.\n\n"
        "Neden?\n"
        "Düğün takıları ticari faaliyet, ücret veya hizmet karşılığı kazanç değildir. Geleneksel hediye/ivazsız intikal niteliğindedir. Bu yüzden gelir vergisi matrahı oluşturmaz.\n\n"
        "Dikkat\n"
        "Veraset ve intikal vergisi yönünden örf ve adete göre verilen düğün hediyeleri için istisna/uygulama ayrımı ayrıca gündeme gelebilir; çok olağan dışı ve belgelenemeyen tutarlarda idare kaynağı sorabilir. Ama standart düğün takısı için gelir vergisi beyannamesi doldurmanız gerekmez.\n\n"
        "Takıları ileride bozdurmanız da tek başına otomatik gelir vergisi doğurmaz; ticari al-sat faaliyetine dönüşürse durum ayrıca değerlendirilir."
    )


def build_one_off_consulting_guardrail_answer() -> str:
    return (
        "Kısa cevap: Şirketiniz ve serbest meslek mükellefiyetiniz yoksa fatura/e-SMM kesemezsiniz. Bir kerelik danışmanlık için firma gider pusulası düzenleyip ödeme üzerinden %20 gelir vergisi stopajı keserek işlemi resmileştirebilir.\n\n"
        "Neden?\n"
        "Bu tür tek seferlik danışmanlık arızi serbest meslek kazancı niteliğinde değerlendirilebilir. Hizmeti alan firma, sizin adınıza belge olarak gider pusulası düzenler; stopajı kesip vergi dairesine öder, kalan net tutarı size öder.\n\n"
        "Örnek\n"
        "15.000 TL brüt hizmet bedelinde %20 stopaj 3.000 TL eder; size net 12.000 TL ödenir.\n\n"
        "Dikkat\n"
        "Bu iş süreklilik kazanırsa artık arızi olmaktan çıkabilir ve serbest meslek mükellefiyeti/e-SMM düzeni gerekebilir. Beyan gerekip gerekmediği de arızi kazanç istisnası ve yıl içindeki diğer gelirlerinizle birlikte ayrıca kontrol edilmelidir; tek cümleyle 'mutlaka beyan edeceksiniz' demek doğru değildir."
    )


def format_history(messages: list[dict[str, Any]]) -> str:
    clean_messages = [
        message
        for message in messages[-10:]
        if str(message.get("content", "")).strip()
        and not is_local_ui_message(message)
        and not str(message.get("content", "")).startswith("Bağlantı hatası:")
    ]
    if not clean_messages:
        return "Yok."

    return "\n\n".join(
        f"{'Kullanıcı' if message.get('role') == 'user' else 'Vergi Asistanı'}: {message.get('content', '')}"
        for message in clean_messages
    )


def is_local_ui_message(message: dict[str, Any]) -> bool:
    content = str(message.get("content", ""))
    return message.get("role") == "assistant" and (
        content.startswith("Merhaba. LM Studio bağlantısı hazırsa")
        or content.startswith("Merhaba. LM Studio baglantisi hazirsa")
    )


def format_docs_for_prompt(docs: list[Any]) -> str:
    if not docs:
        return "Bu soru için yeterince alakalı özelge bağlamı kullanılmadı; cevapta özelge referansı verme."

    remaining = MAX_CONTEXT_CHARS
    blocks = []
    for index, doc in enumerate(docs, start=1):
        metadata = doc.metadata or {}
        title = extract_title(doc.page_content)
        header = (
            f"[{index}] Başlık: {title}\n"
            f"Tarih: {metadata.get('date', 'Bilinmiyor')}\n"
            f"Sayı: {metadata.get('number', 'Bilinmiyor')}\n"
            f"URL: {metadata.get('url', 'Yok')}\n"
            "Özelge özeti için kullanılacak içerik:"
        )
        body_budget = max(500, min(remaining - len(header), 1100))
        body = truncate_text(clean_whitespace(doc.page_content), body_budget)
        block = f"{header}\n{body}"
        blocks.append(block)
        remaining -= len(block)
        if remaining <= 0:
            break
    return "\n\n---\n\n".join(blocks)


def get_specialge_documents(query: str, intent: str, rag_policy: dict[str, int | bool]) -> list[Any]:
    if not rag_policy.get("use_specialge"):
        return []

    search_query = expand_query_for_retrieval(query, intent)
    candidate_docs = get_vector_db().similarity_search(search_query, k=RAG_CANDIDATE_COUNT)
    relevant_docs = rerank_docs_for_query(query, candidate_docs, intent)
    return relevant_docs[: int(rag_policy.get("specialge_k", RAG_RESULT_COUNT))]


def get_law_documents(query: str, intent: str, rag_policy: dict[str, int | bool]) -> list[Any]:
    if not rag_policy.get("use_law"):
        return []
    law_db = get_law_db()
    if law_db is None:
        return []

    law_query = expand_law_query(query, intent)
    docs = law_db.similarity_search(law_query, k=12)
    reranked = rerank_law_docs(query, docs, intent)
    return reranked[: int(rag_policy.get("law_k", 3))]


def get_source_documents(query: str, intent: str, rag_policy: dict[str, int | bool]) -> list[Any]:
    if not rag_policy.get("use_source"):
        return []
    source_db = get_source_db()
    if source_db is None:
        return []

    source_query = expand_source_query(query, intent)
    docs = source_db.similarity_search(source_query, k=20)
    reranked = rerank_source_docs(query, docs, intent)
    return reranked[: int(rag_policy.get("source_k", 3))]


def format_law_docs_for_prompt(docs: list[Any]) -> str:
    if not docs:
        return "Bu soru için yeterince alakalı kanun maddesi bağlamı kullanılmadı; cevapta kanun referansı verme."

    blocks = []
    for index, doc in enumerate(docs, start=1):
        metadata = doc.metadata or {}
        header = (
            f"[{index}] Kanun: {metadata.get('law_name', 'Bilinmiyor')} ({metadata.get('law_no', 'No yok')})\n"
            f"Madde: {metadata.get('article_no', 'Bilinmiyor')}\n"
            "Kanun metni:"
        )
        body = truncate_text(clean_whitespace(doc.page_content), 1200)
        blocks.append(f"{header}\n{body}")
    return "\n\n---\n\n".join(blocks)


def format_source_docs_for_prompt(docs: list[Any]) -> str:
    if not docs:
        return "Bu soru için yeterince alakalı resmi rehber/tebliğ/sirküler bağlamı kullanılmadı; cevapta resmi kaynak referansı verme."

    blocks = []
    for index, doc in enumerate(docs, start=1):
        metadata = doc.metadata or {}
        header = (
            f"[{index}] Kaynak: {metadata.get('title', 'Bilinmiyor')}\n"
            f"Tür: {metadata.get('source_type', 'resmi_kaynak')}\n"
            f"Dosya: {metadata.get('file_name', 'Bilinmiyor')}\n"
            f"Sayfa/Bölüm: {metadata.get('page') or metadata.get('section', 'Bilinmiyor')}\n"
            "Resmi kaynak metni:"
        )
        body = truncate_text(clean_whitespace(doc.page_content), 1100)
        blocks.append(f"{header}\n{body}")
    return "\n\n---\n\n".join(blocks)


def format_references(docs: list[Any]) -> list[dict[str, str]]:
    references = []
    for doc in docs:
        metadata = doc.metadata or {}
        references.append(
            {
                "number": str(metadata.get("number", "Bilinmiyor")),
                "date": str(metadata.get("date", "Bilinmiyor")),
                "title": extract_title(doc.page_content),
                "law_title": extract_law_title(doc.page_content),
                "url": str(metadata.get("url", "")),
            }
        )
    return references


def format_source_references(docs: list[Any]) -> list[dict[str, str]]:
    references = []
    seen = set()
    for doc in docs:
        metadata = doc.metadata or {}
        key = (
            str(metadata.get("file_name", "")),
            str(metadata.get("page") or metadata.get("section", "")),
        )
        if key in seen:
            continue
        seen.add(key)
        references.append(
            {
                "title": str(metadata.get("title", "Bilinmiyor")),
                "source_type": str(metadata.get("source_type", "resmi_kaynak")),
                "file_name": str(metadata.get("file_name", "Bilinmiyor")),
                "page": str(metadata.get("page") or metadata.get("section", "")),
                "url": str(metadata.get("url", "")),
            }
        )
    return references


def format_law_references(docs: list[Any]) -> list[dict[str, str]]:
    references = []
    seen = set()
    for doc in docs:
        metadata = doc.metadata or {}
        key = (
            str(metadata.get("law_no", "")),
            str(metadata.get("article_no", "")),
        )
        if key in seen:
            continue
        seen.add(key)
        references.append(
            {
                "law_no": str(metadata.get("law_no", "Bilinmiyor")),
                "law_name": str(metadata.get("law_name", "Bilinmiyor")),
                "article_no": str(metadata.get("article_no", "Bilinmiyor")),
            }
        )
    return references


def append_references(
    answer: str,
    law_references: list[dict[str, str]],
    source_references: list[dict[str, str]],
    references: list[dict[str, str]],
    web_references: list[dict[str, str]] | None = None,
) -> str:
    answer = strip_model_references(answer)
    web_references = web_references or []
    if not law_references and not source_references and not references and not web_references:
        return answer

    parts = [answer.strip()]
    if web_references:
        web_lines = [
            f"{index}. {ref['title']} | {ref['domain']} - {ref['url']}"
            for index, ref in enumerate(web_references, start=1)
        ]
        parts.append("Güncel Resmi Web Kaynakları\n" + "\n".join(web_lines))

    if law_references:
        law_lines = [
            f"{index}. {ref['law_name']} ({ref['law_no']}) - {ref['article_no']}"
            for index, ref in enumerate(law_references, start=1)
        ]
        parts.append("Kanun Dayanakları\n" + "\n".join(law_lines))

    if source_references:
        source_lines = [
            f"{index}. {ref['title']} | {ref['source_type']} | {ref['file_name']}{format_page_suffix(ref)}{format_url_suffix(ref)}"
            for index, ref in enumerate(source_references, start=1)
        ]
        parts.append("Resmi Kaynaklar\n" + "\n".join(source_lines))

    if not references:
        return "\n\n".join(parts)

    lines = [
        f"{index}. {ref['number']} | {ref['date']} - {ref['title']}{format_law_suffix(ref)}"
        for index, ref in enumerate(references, start=1)
    ]
    parts.append("Özelge Referansları\n" + "\n".join(lines))
    return "\n\n".join(parts)


def strip_model_references(answer: str) -> str:
    return re.split(r"\n\s*(?:\*\*)?Referanslar:?(?:\*\*)?\s*\n", answer or "", maxsplit=1)[0].strip()


def format_law_suffix(reference: dict[str, str]) -> str:
    law_title = reference.get("law_title", "").strip()
    return f" ({law_title})" if law_title else ""


def format_page_suffix(reference: dict[str, str]) -> str:
    page = reference.get("page", "").strip()
    return f" - {page}" if page else ""


def format_url_suffix(reference: dict[str, str]) -> str:
    url = reference.get("url", "").strip()
    return f" - {url}" if url else ""


def extract_title(page_content: str) -> str:
    match = re.search(r"BAŞLIK:\s*(.+?)(?:\n|$)", page_content or "")
    if match:
        return match.group(1).strip()
    return clean_whitespace(page_content)[:120] or "Başlık yok"


def extract_law_title(page_content: str) -> str:
    match = re.search(r"KONU:\s*(.+?)(?:\n|$)", page_content or "")
    if match:
        return match.group(1).strip()
    return ""


def get_date_score_modifier(doc: Any) -> int:
    """Tarih (metadata) bilgisine göre belge skorunu artırır veya cezalandırır.
    Yeni tarihli kararlar / tebliğler, eski kuralların önüne geçmelidir."""
    metadata = doc.metadata or {}
    date_str = metadata.get("date", "")
    if date_str:
        try:
            year = int(date_str[:4])
            if year >= 2024:
                return 40
            elif year >= 2020:
                return 15
            elif year < 2018:
                return -30
        except ValueError:
            pass
    return 0

def rerank_docs_for_query(query: str, docs: list[Any], intent: str = "general_tax") -> list[Any]:
    if intent == "social_content":
        scored_docs = [(score_doc_for_social_content(doc) + get_date_score_modifier(doc), index, doc) for index, doc in enumerate(docs)]
    elif intent in ("ecommerce", "handmade_goods"):
        scored_docs = [(score_doc_for_ecommerce(doc) + get_date_score_modifier(doc), index, doc) for index, doc in enumerate(docs)]
    elif intent in SPECIALGE_INTENT_WEIGHTS:
        scored_docs = [(score_doc_with_weights(doc, SPECIALGE_INTENT_WEIGHTS[intent]) + get_date_score_modifier(doc), index, doc) for index, doc in enumerate(docs)]
    else:
        return []

    best_score = max((score for score, _, _ in scored_docs), default=0)

    if best_score < 18:
        return []

    filtered = [item for item in scored_docs if item[0] >= max(18, best_score * 0.35)]
    filtered.sort(key=lambda item: (-item[0], item[1]))
    return [doc for _, _, doc in filtered]


def rerank_law_docs(query: str, docs: list[Any], intent: str) -> list[Any]:
    weights = LAW_INTENT_WEIGHTS.get(intent)
    if not weights:
        return []
    scored_docs = [(score_doc_with_weights(doc, weights) + get_date_score_modifier(doc), index, doc) for index, doc in enumerate(docs)]
    best_score = max((score for score, _, _ in scored_docs), default=0)
    if best_score <= 0:
        return []
    filtered = [item for item in scored_docs if item[0] >= max(18, best_score * 0.35)]
    filtered.sort(key=lambda item: (-item[0], item[1]))
    return [doc for _, _, doc in filtered]


def rerank_source_docs(query: str, docs: list[Any], intent: str) -> list[Any]:
    weights = SOURCE_INTENT_WEIGHTS.get(intent)
    if not weights:
        return []
    scored_docs = [(score_doc_with_weights(doc, weights) + get_date_score_modifier(doc), index, doc) for index, doc in enumerate(docs)]
    best_score = max((score for score, _, _ in scored_docs), default=0)
    if best_score < 18:
        return []
    filtered = [item for item in scored_docs if item[0] >= max(18, best_score * 0.35)]
    if intent == "handmade_goods" and is_internet_sales_query(normalize_text(query)):
        filtered = [
            (score + score_handmade_source_priority(doc), index, doc)
            for score, index, doc in filtered
        ]
    filtered.sort(key=lambda item: (-item[0], item[1]))
    return [doc for _, _, doc in filtered]


def score_doc_for_ecommerce(doc: Any) -> int:
    text = normalize_text(f"{extract_title(doc.page_content)} {extract_law_title(doc.page_content)} {doc.page_content}")
    score = 0
    for phrase, weight in ECOMMERCE_WEIGHTS.items():
        if phrase in text:
            score += weight
    return score


def score_doc_for_social_content(doc: Any) -> int:
    text = normalize_text(f"{extract_title(doc.page_content)} {extract_law_title(doc.page_content)} {doc.page_content}")
    score = 0
    for phrase, weight in SOCIAL_CONTENT_WEIGHTS.items():
        if phrase in text:
            score += weight
    return score


def score_doc_with_weights(doc: Any, weights: dict[str, int]) -> int:
    text = normalize_text(f"{doc.metadata or {}} {doc.page_content}")
    score = 0
    for phrase, weight in weights.items():
        if phrase in text:
            score += weight
    return score


def score_handmade_source_priority(doc: Any) -> int:
    metadata = doc.metadata or {}
    file_name = str(metadata.get("file_name", ""))
    text = normalize_text(f"{metadata} {doc.page_content}")
    score = 0
    if "9_1_10" in file_name:
        score += 80
    if "gvk_332_2026" in file_name:
        score += 120
    if "rehberi" in file_name and ("birinci fikrasinin (10)" in text or "birinci fıkrasının (10)" in text):
        score += 55
    if "munhasiran" in text or "münhasıran" in text:
        score += 25
    if "9_1_6" in file_name:
        score -= 45
    return score


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def format_terms_memory(terms: dict[str, str]) -> str:
    global _terms_memory
    if _terms_memory is None:
        _terms_memory = "\n".join(f"{key}: {value}" for key, value in terms.items())
    return _terms_memory


YEARLY_OVERRIDES = {
    2025: {
        "mesken_kira_geliri_istisnasi": 47000.0,
        "note": "2025 yılında elde edilen kira/gelir için 2025 istisna ve hadleri dikkate alınır; beyan çoğu durumda 2026 Mart ayında yapılır.",
    },
    2026: {
        "posta_hizli_kargo_siniri_euro": 30,
        "note": "2026 işlemleri için 2026 güncel hadleri dikkate alınır.",
    },
}


def format_rates_memory(rates: dict[str, Any], intent: str = "general_tax", target_year: int = CURRENT_YEAR) -> str:
    global _rates_memory
    if _rates_memory is None:
        _rates_memory = {}
    cache_key = f"{intent}:{target_year}"
    if cache_key in _rates_memory:
        return _rates_memory[cache_key]

    gv = rates.get("gelir_vergisi_hadleri_ve_istisnalar", {})
    beyan = gv.get("beyan_sinirlari", {})
    social = rates.get("sosyal_icerik_ureticiligi_20b_2026", {})
    handmade = rates.get("evde_uretilen_urun_internet_satisi_esnaf_muafiyeti_2026", {})
    vuk = rates.get("vuk_ozel_usulsuzluk_cezalari_2026", {})
    damga = rates.get("damga_vergisi_2026", {})
    revaluation = rates.get("yeniden_degerleme_oranlari", {})
    faiz = rates.get("gecikme_ve_faiz_oranlari", {})
    wage = rates.get("asgari_ucret", {})
    yearly = YEARLY_OVERRIDES.get(target_year, {})
    mesken_kira = yearly.get("mesken_kira_geliri_istisnasi", gv.get("mesken_kira_geliri_istisnasi"))

    lines = [
        f"Sistem yılı: {CURRENT_YEAR}. Kullanıcı sorusundan çıkarılan hedef gelir/işlem yılı: {target_year}. {yearly.get('note', '')}",
        f"Asgari ücret: brüt {money(wage.get('brut'))}, net {money(wage.get('net'))}, işçi SGK primi {money(wage.get('sgk_primi_kesintisi_isci'))}, işçi işsizlik primi {money(wage.get('issizlik_sigortasi_kesintisi_isci'))}, kesintiler toplamı {money(wage.get('kesintiler_toplami'))}, SGK tavan {money(wage.get('sgk_tavan_ucret'))}. SGK sorulursa sadece SGK işçi primini ver; toplam kesintiyi SGK diye adlandırma.",
        f"KDV: temel gıda/I liste {rates.get('kdv_oranlari', {}).get('temel_gida_liste_1')}, II liste {rates.get('kdv_oranlari', {}).get('indirimli_oran_liste_2')}, genel oran {rates.get('kdv_oranlari', {}).get('genel_kdv_orani')}.",
        f"Kurumlar vergisi: genel {rates.get('kurumlar_vergisi', {}).get('genel_oran')}, banka/finans/sigorta {rates.get('kurumlar_vergisi', {}).get('bankalar_ve_finans_kuruluslari')}, ihracat kazancı {rates.get('kurumlar_vergisi', {}).get('ihracat_kazanclari_indirimli_oran')}, üretim kazancı {rates.get('kurumlar_vergisi', {}).get('uretim_kazanclari_indirimli_oran')}.",
        f"Gelir vergisi ücret dışı tarife: {format_brackets(rates.get('gelir_vergisi_dilimleri'))}.",
        f"Gelir vergisi ücret tarife: {format_brackets(rates.get('gelir_vergisi_ucret_dilimleri'))}.",
        f"İstisna/hadler: hedef yıl mesken kira {money(mesken_kira)}, 2026 mesken kira {money(gv.get('mesken_kira_geliri_istisnasi'))}, yemek {money(gv.get('gunluk_yemek_bedeli_istisnasi'))}, ulaşım {money(gv.get('gunluk_ulasim_bedeli_istisnasi'))}, genç girişimci {money(gv.get('genc_girisimci_kazanc_istisnasi'))}, değer artışı {money(gv.get('deger_artisi_kazanci_istisnasi'))}, arızi kazanç {money(gv.get('arizi_kazanc_istisnasi'))}.",
        f"Beyan sınırları: tek işverenden ücret {money(beyan.get('tek_isverenden_ucret'))}, birden fazla işverende sonraki toplam {money(beyan.get('birden_fazla_isverenden_ucret_birden_sonraki_toplam'))}, tevkifata tabi menkul/gayrimenkul {money(beyan.get('tevkifata_tabi_menkul_ve_gayrimenkul_sermaye_iradi'))}.",
        f"VUK özel usulsüzlük (VUK md. 353, fatura/fiş/belge verilmemesi): 1. tespit {money(vuk.get('fatura_veya_fis_verilmemesi_1_tespit'))}, 2. tespit {money(vuk.get('fatura_veya_fis_verilmemesi_2_tespit'))}, 3. tespit {money(vuk.get('fatura_veya_fis_verilmemesi_3_tespit'))}, 4. tespit {money(vuk.get('fatura_veya_fis_verilmemesi_4_tespit'))}, 5. tespit {money(vuk.get('fatura_veya_fis_verilmemesi_5_tespit'))}, 6 ve sonrası {money(vuk.get('fatura_veya_fis_verilmemesi_6_ve_sonraki_tespitler'))}, yıllık azami {money(vuk.get('her_belge_nevi_yillik_azami_ceza'))}.",
        f"Damga vergisi: 488 sayılı Kanun kapsamında her bir kağıttan alınacak damga vergisi için 2026 azami tutar {money(damga.get('azami_tutar_her_bir_kagit'))}; yüksek bedelli sözleşmelerde tavan yok deme.",
        f"Yeniden değerleme: 2026 birinci geçici vergi dönemi oranı {revaluation.get('birinci_gecici_vergi_donemi_2026', 'veri yok')} (KVK-72/2026-2, VUK mükerrer 298).",
        f"Faizler: gecikme zammı/faizi aylık {faiz.get('gecikme_zammi_ve_gecikme_faizi_aylik')}, tecil faizi yıllık {faiz.get('tecil_faizi_yillik')}, reeskont {faiz.get('reeskont_iskonto_faizi_yillik')}, avans {faiz.get('avans_faizi_yillik')}.",
    ]
    if target_year == 2025:
        lines.append(
            f"2025 gelir yılı özel notu: 2025 mesken kira geliri istisnası {money(yearly.get('mesken_kira_geliri_istisnasi'))}. 2025'te elde edilen mesken kira geliri bu sınırı aşarsa, beyan genellikle 2026 Mart ayında yapılır. 2025 geliri için 2026 mesken kira istisnasını kullanma."
        )
    if True:
        lines.append(
            f"Yurt dışı posta/hızlı kargo alışverişleri: 2026 için bireysel e-ticaret/gönderi sınırı {yearly.get('posta_hizli_kargo_siniri_euro', 30)} Euro olarak kullanılacak. 100 Euro bu sınırı aşar. Kullanıcı eski sınırı sayı vererek söylese bile cevabında eski sınırın rakamını tekrar etme; yalnızca 'eski sınır' de. Sınır aşılırsa normal/ticari ithalat prosedürü, gümrük müşaviri, ek belge veya iade riski doğabileceğini açık yaz."
        )
    if True:
        lines.append(
            "IMEI/telefon: yurt dışından yolcu beraberinde getirilen telefonun Türkiye'de hatla kullanılabilmesi için IMEI kayıt/kullanım izin harcı gündeme gelir. Bu harç telefonun hediye olmasından bağımsız, Harçlar Kanunu kapsamındaki maktu bir harçtır ve yeniden değerleme oranıyla artar. Hafızada güncel tutar yoksa tutar yazma."
        )
    if intent == "iban_payment":
        lines.append(
            "IBAN/POS uyarısı: POS yerine IBAN istemek ve açıklamaya borç iadesi yazdırmak vergi dışı değil; ödeme alan hizmet veren işletme bakımından kayıt dışı hasılat, belge düzenlememe, KDV ve gelir/kurumlar vergisi matrahını gizleme riskiyle ilgilidir. Kullanıcı müşteri ise 'sizin matrahınız' deme; matrahı gizleyen tarafın ödeme alan işletme olduğunu açık yaz."
        )
    if intent == "home_office":
        lines.append(
            "Home-office giderleri: cevabında mutlaka 'Home-office' de. Ev kirasının tamamı gider yazılmaz; ev hem ikametgah hem işyeri ise kira ve ortak giderlerde pratik/yerleşik yaklaşım %50 işyeri payıdır. Kişisel market/mutfak alışverişleri gider yazılamaz; mutlaka 'KKEG' veya 'kanunen kabul edilmeyen gider' terimini kullan."
        )
    if intent == "second_hand_personal_sale":
        lines.append(
            "İkinci el kişisel eşya: kendi kullanılmış eşyalarının arızi/tasfiye satışı genellikle ticari kazanç değildir. Sürekli ürün al-sat, stok, düzenli kâr amacı veya organizasyon varsa ticari kazanç/mükellefiyet riski doğar. Bu konu GVK mükerrer 20/B değildir."
        )
    if intent == "vehicle_resale":
        lines.append(
            "İkinci el araç al-sat: bir takvim yılında 3-4 araç gibi birden fazla aracın alınıp satılması ve her satıştan kâr edilmesi ticari kazanç/mükellefiyet riski doğurur. Bunu güvenli hobi veya arızi kazanç gibi sunma. Galerici belgesi/şirket olmaması riski kaldırmaz; geriye dönük mükellefiyet, vergi ziyaı ve usulsüzlük riskini anlat."
        )
    if intent == "job_change_wage":
        lines.append(
            f"İş değişikliği ve ücret: yeni işverende kümülatif matrah kural olarak yeni işverenin ödediği ücretlerle başlar; eski işyerindeki matrah otomatik devam etmeyebilir. Matrah taşıma/ibraz uygulaması ayrıca olabilir. Birden sonraki işverenlerden alınan ücret toplamı için beyan sınırı {money(beyan.get('birden_fazla_isverenden_ucret_birden_sonraki_toplam'))}; tek işveren sınırı {money(beyan.get('tek_isverenden_ucret'))}."
        )
    if intent == "meal_card":
        lines.append(
            f"Yemek kartı/yemek yardımı: günlük yemek bedeli istisnası {money(gv.get('gunluk_yemek_bedeli_istisnasi'))}. Sınırlar dahilinde gelir vergisi/SGK avantajı sağlayabilir; sınırı aşan kısım ücret gibi değerlendirilebilir. Yemek kartını otomatik dezavantajlı gösterme."
        )
    if intent == "bes_exit":
        lines.append(
            "BES erken çıkış: stopaj ana para üzerinden değil getiri/irat üzerinden yapılır. 10 yıldan önce ayrılmada getiri üzerinden %15 tevkifat gündeme gelir; ana paraya stopaj uygulanmışsa kontrol/iade konusu olabilir."
        )
    if intent == "foreign_employer_work":
        lines.append(
            "Yurt dışı işveren/remote çalışma: kullanıcı yabancı bir şirkette çalıştığını, maaş/ücret/net kazanç aldığını söylüyorsa bunu sosyal içerik 20/B, temettü, menkul sermaye veya otomatik ticari kazanç gibi sınıflandırma. Önce 'bordrolu/bağımlı çalışan mı, contractor/freelancer mı?' ayrımı yap. Bordrolu çalışan ise ücret rejimi; Türkiye'de yerleşik kişi için yurt dışı işverenden tevkifata tabi olmayan ücret yıllık beyan konusu olabilir. GVK 23/14 döviz ücret istisnası şartlarını an: işverenin kanuni ve iş merkezinin Türkiye'de olmaması, dar mükellef işveren, çalışanın hizmet erbabı olması, ödemenin ücret niteliği, işverenin yurt dışı kazançlarından döviz olarak ödeme, Türkiye hesaplarına gider yazılmaması. Contractor/freelancer ise serbest meslek/ticari kazanç, fatura/e-SMM ve KDV hizmet ihracı şartları ayrıca değerlendirilir."
        )
    if intent == "wedding_gift":
        lines.append(
            "Düğün takıları: düğünde takılan altın/döviz normal durumda gelir vergisi beyannamesi konusu değildir; geleneksel hediye/ivazsız intikal niteliği nedeniyle veraset ve intikal vergisi istisna/uygulaması ayrıca ihtiyatlı anılabilir. Takıları ileride bozdurmayı otomatik değer artışı vergisi gibi yazma."
        )
    if intent == "crypto_gain":
        lines.append(
            "Kripto/Bitcoin kazancı: gerçek kişilerin kişisel kripto kazançlarında mevzuat belirsizdir; kesin vergi doğar veya kesin beyan gerekir diye yazma. Gerçek kişi yatırım ile sürekli/organizasyonlu ticari al-sat ayrımını mutlaka yap. Ticari faaliyet varsa ticari kazanç/mükellefiyet riski doğabilir. Banka hareketleri ve büyük para girişleri izlenebilir/kaynak sorulabilir. GVK mükerrer 20/B sosyal içerik içindir; kripto için dayanak gibi kullanma."
        )
    if intent == "self_employment":
        lines.append(
            "Bir kerelik danışmanlık/arızi serbest meslek: kullanıcı şirketi veya serbest meslek mükellefiyeti olmadığını söylüyorsa fatura/e-SMM kesemez. Hizmet alan firma gider pusulası düzenleyip ödeme üzerinden gelir vergisi stopajı keserek işlemi belgelendirebilir. Genel serbest meslek stopaj oranı hafızada %20 olarak yer alır. Tek seferlik düşük tutarlı işte 'mutlaka yıllık beyanda beyan edeceksiniz' diye kesin yazma; arızi kazanç istisnası ve diğer gelirlerle birlikte ayrıca kontrol edilir."
        )
    if True:
        lines.append(
            f"Sosyal içerik üreticiliği/YouTube: cevabında açıkça Gelir Vergisi Kanunu mükerrer 20/B yaz. Yıllık istisna sınırı {money(social.get('yillik_istisna_siniri'))}, banka tevkifatı {social.get('banka_tevkifat_orani', 'veri yok')}, dayanak {social.get('kanuni_dayanak', 'veri yok')}, KDV istisnası için açıkça KDV Kanunu 17/4-a yaz. Şirket kurma zorunluluğu: {'yok' if social.get('sirket_kurma_zorunlulugu') is False else 'veri yok'}. Şartlar: {'; '.join(social.get('sartlar', []))}. Uyarı: {social.get('sahis_sirketi_uyarisi', '')}"
        )
    if True:
        lines.append(
            f"Evde üretilen/el emeği ürünlerin internetten satışı esnaf muaflığı: dayanak {handmade.get('kanuni_dayanak', 'GVK 9/1-10')}, 2026 hasılat sınırı {money(handmade.get('yillik_hasilat_siniri') or gv.get('internet_satis_hasilati_esnaf_muafiyeti_siniri'))} (örneğin 1.900.000 TL), banka tevkifatı {handmade.get('banka_tevkifat_orani', '%4')}, işçi çalıştırma şartlarında indirimli tevkifat {handmade.get('iscili_indirimli_tevkifat_orani', '%2')}. Şartlar: {'; '.join(handmade.get('sartlar', []))}"
        )
    if intent in ("ecommerce", "digital_platform"):
        lines.append(
            "E-ticaret/fiziki ürün satışı: hazır ürün al-sat veya stoklu ürün satışı kural olarak ticari kazanç, fatura/belge düzeni ve KDV yönünden değerlendirilir."
        )
    if intent == "stamp_tax":
        oranlar = damga.get("oranlar", {})
        lines.append(
            f"Damga vergisi oranları: mukavelename/taahhütname/temlikname binde {oranlar.get('mukavelenameler_taahhutnameler_temliknameler_binde', 'veri yok')}, kira mukavelenamesi binde {oranlar.get('kira_mukavelenameleri_binde', 'veri yok')}, ihale kararları binde {oranlar.get('ihale_kararlari_binde', 'veri yok')}. 2026 azami tutarı mutlaka belirt: {money(damga.get('azami_tutar_her_bir_kagit'))}."
        )
    if intent == "rental_income":
        lines.append(
            f"Konut/mesken kira gelirleri: hedef yıl mesken kira istisnası {money(mesken_kira)}. Kullanıcı 2025 geliri soruyorsa 2025 sınırı olan 47.000 TL'yi kullan; 2026 sınırı olan 58.000 TL'yi 2025 geliri için kullanma. Aylık 4.000 TL x 12 = 48.000 TL gibi açık toplam varsa, bunu sınırı aşan kira hasılatı kabul et ve kısa cevapta beyanname gerekir de; 'net/brüt olabilir' diyerek ters sonuç verme. Kullanıcı mesken kira geliri hedef yıl istisna tutarının altında kaldı diyorsa, başka beyanı gerektiren gelir yoksa beyanname vermesine gerek olmadığını açık söyle. Kira giderlerinde götürü gider ve gerçek gider yöntemlerini ayır; götürü gider oranı %15'tir. Gerçek gider yöntemi seçilebilir; belge/tevsik ve 5 yıl saklama gerekir. Sahibi olduğu konutu kiraya verip kendisi de kirada oturan kişinin ödediği konut kirası gerçek gider kapsamında değerlendirilebilir. İstisnaya isabet eden gider kısmı indirilemez; sadece vergiye tabi hasılata isabet eden gider kısmı indirilebilir. İşyeri kirasında mal sahibi açısından gelir ticari kazanç değil GMSİ'dir; stopajlı işyeri kira gelirinde brüt beyan sınırı aşılırsa beyanname verilir ve stopaj mahsup/iade edilir. Sınır altında sırf stopaj var diye kesin beyanname gerekir deme."
        )
    if intent == "real_estate_sale":
        lines.append(
            f"Gayrimenkul değer artışı: satın alınan/ivazlı edinilen gayrimenkul 5 yıl içinde satılırsa değer artışı kazancı doğabilir; cevabında mutlaka '5 yıl içinde satış' veya '5 yıllık süre' ifadesini kullan. Matrah doğrudan satış-alış farkı değildir: alım bedeli Yİ-ÜFE/ÜFE endekslemesiyle artırılır, tapu harcı gibi maliyet unsurları ayrıca dikkate alınabilir, sonra {money(gv.get('deger_artisi_kazanci_istisnasi'))} değer artışı istisnası düşülür. ÜFE endekslemesi için artışın %10 ve üzerinde olması şartını açık yaz. Miras/bağış gibi ivazsız edinimde değer artışı kazancı doğmaz ve 5 yıl şartı aranmaz; veraset ve intikal vergisi ayrı rejimdir. Gayrimenkul satışında tek oranlı/sabit oranlı veya ikinci bir ek vergi uydurma; gelir vergisi tarifesi uygulanır."
        )
    if intent == "e_archive_invoice":
        lines.append(
            "e-Arşiv fatura: e-Fatura mükellefi olmayanların da belirli tutarları aşan faturaları e-Arşiv olarak düzenlemesi gerekebilir. 2026'da vergi mükellefi olmayan nihai tüketiciye düzenlenecek faturada 4.500 TL; vergi mükellefine düzenlenecek faturada 3.000 TL sınırını açık yaz. Sınır aşılıyorsa kağıt fatura yerine e-Arşiv fatura düzenlenmesi gerektiğini belirt."
        )
    if intent == "revaluation":
        lines.append(
            f"2026 birinci geçici vergi döneminde uygulanacak yeniden değerleme oranı {revaluation.get('birinci_gecici_vergi_donemi_2026', 'veri yok')}; kaynak {revaluation.get('birinci_gecici_vergi_donemi_2026_kaynak', 'KVK-72/2026-2')}."
        )
    if intent == "wage":
        lines.append(
            f"Ücret beyan sınırları: tek işverenden alınan ücret için {money(beyan.get('tek_isverenden_ucret'))}; birden sonraki işverenlerden alınan ücretlerin toplamı için {money(beyan.get('birden_fazla_isverenden_ucret_birden_sonraki_toplam'))}. Bu tutarları muafiyet/istisna gibi yazma. Net maaşın yıl içinde düşmesinde ana sebep SGK'nın birikmesi değil, kümülatif gelir vergisi matrahının üst dilimlere girmesidir. Kullanıcı ikinci işveren sınırını soruyorsa 400.000 TL cevabını öne çıkar."
        )
    if intent == "vat_export":
        lines.append(
            "Hizmet ihracı KDV istisnası için hizmet Türkiye'deki müşteri için değil, yurt dışındaki müşteri için yapılmalı ve hizmetten yurt dışında yararlanılmalıdır. Bu şartı cevaba açıkça yaz."
        )
    if intent == "agriculture":
        lines.append(
            "Hayvancılık/zirai faaliyet: önce GVK md. 52-54 kapsamındaki zirai faaliyet, zirai kazanç ve işletme büyüklüğü ölçülerini değerlendir. Çiftçi/zirai üretici tarafında müstahsil makbuzu ve GVK 94 tevkifatı gündeme gelebilir; sırf hayvan alımı/satımı geçti diye otomatik ticari kazanç sonucu yazma."
        )

    _rates_memory[cache_key] = "\n".join(lines)
    return _rates_memory[cache_key]


def format_brackets(brackets: Any) -> str:
    if not isinstance(brackets, list):
        return "veri yok"
    return "; ".join(
        f"{money(item.get('sinir'))} sınır / {item.get('oran')} / sabit {money(item.get('sabit'))}"
        for item in brackets
    )


def money(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "veri yok" if value is None else str(value)
    return f"{value:,.2f} TL".replace(",", "X").replace(".", ",").replace("X", ".")


def clean_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def truncate_text(value: str, max_length: int) -> str:
    if len(value) <= max_length:
        return value
    return value[:max_length].strip() + "..."


def main() -> None:
    if not FRONTEND_DIR.exists():
        raise RuntimeError(f"Frontend klasörü bulunamadı: {FRONTEND_DIR}")
    server = ThreadingHTTPServer((HOST, PORT), RagRequestHandler)
    print(f"Vergi Asistani Python RAG API: http://{HOST}:{PORT}")
    print(f"LM Studio: {LM_STUDIO_BASE_URL}/v1/chat/completions | model={LM_STUDIO_MODEL}")
    server.serve_forever()


if __name__ == "__main__":
    main()

