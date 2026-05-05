import json
import os
import re
import urllib.error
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
    is_internet_sales_query,
    normalize_text,
)


ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT / "frontend"
DB_DIR = ROOT / "chroma_db"
LAW_DB_DIR = ROOT / "chroma_laws"
SOURCE_DB_DIR = ROOT / "chroma_sources"
RATES_PATH = ROOT / "guncel_oranlar.json"
TERMS_PATH = ROOT / "terimler.json"

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LM_STUDIO_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234").rstrip("/")
LM_STUDIO_MODEL = os.getenv("LM_STUDIO_MODEL", "local-model")
HOST = os.getenv("RAG_API_HOST", "127.0.0.1")
PORT = int(os.getenv("RAG_API_PORT", "3000"))

RAG_RESULT_COUNT = 5
RAG_CANDIDATE_COUNT = 15
MAX_CONTEXT_CHARS = 3600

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

    if intent == "out_of_scope":
        return {
            "answer": (
                "Bu soru vergi, muhasebe veya mevzuat danışmanlığı kapsamım dışında olduğu için bu konuda yardımcı olamam. "
                "Vergiyle ilgili bir faaliyet, gelir, gider, fatura, KDV veya beyan durumu sorarsanız yardımcı olabilirim."
            )
        }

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

    prompt = build_prompt(
        query=query,
        messages=messages,
        mode=mode,
        intent=intent,
        rates=format_rates_memory(load_json(RATES_PATH), intent),
        terms=format_terms_memory(load_json(TERMS_PATH)),
        law_context=law_context,
        source_context=source_context,
        context=context_text,
    )

    answer = call_lm_studio(prompt)
    return {"answer": append_references(answer, law_references, source_references, references)}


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
            model_kwargs={"device": "cuda"},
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
    rates: str,
    terms: str,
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
Sen uzman bir Türk vergi danışmanısın. Amacın kullanıcıların vergi ve muhasebe sorunlarına güncel mevzuata ve emsal özelgelere dayanarak kesin ve profesyonel cevaplar vermektir.

KURALLAR:
1. Asla kendi kafandan vergi oranı, asgari ücret, ceza, istisna veya had tutarı uydurma. Sayısal cevaplarda sadece "2026 GÜNCEL BİLGİLER" kısmındaki verileri kullan.
   Stopaj/tevkifat ve KDV oranları da bu kurala dahildir; kaynakta veya güncel bilgilerde yoksa oran yazma.
2. Sadece "EMSAL ÖZELGELER", "KANUN DAYANAKLARI" veya "RESMİ KAYNAKLAR" bölümünde kullanıcının sorusuyla gerçekten bağlantılı kaynak varsa o kaynağı cevabında kullan. Bağlantı zayıfsa kaynak var diye dayanak gösterme.
3. Özelgeler geçmiş tarihli olsa bile oran ve tutar konusunda 2026 güncel bilgileri esas al; eski oranları güncel oran gibi sunma.
4. Hukuki terimleri kullan ama mükellefin anlayacağı dilde açıkla. Gerekirse "TERİMLER SÖZLÜĞÜ" kısmını referans al.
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
12. Soru geniş veya belirsizse kesin tek rejim seçme; önce kısa karar ağacı ver ve hangi bilgiyle hangi rejime gidileceğini açıkla.
13. Bir kanun maddesinin sonucunu başka kanun maddesine taşıma. Örneğin bir muafiyet maddesi defter/beyan yükümlülüğü doğuruyormuş gibi yazma; genel ticari kazanç hükümleri gerekiyorsa bunu ayrı söyle.
14. Fatura veya fiş verilmemesi/düzenlenmemesi cezasında 2026 için VUK özel usulsüzlük (VUK md. 353) tablosundaki tespit tutarlarını kullan. Yüzde ceza oranı, VUK 380 veya hafızada olmayan farklı madde/tutar ekleme.
{tone}

SORU SINIFI:
{intent}

REJİM AYRIM HARİTASI:
{regime_map}

2026 GÜNCEL BİLGİLER:
{rates}

TERİMLER SÖZLÜĞÜ:
{terms}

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


def call_lm_studio(prompt: str) -> str:
    body = {
        "model": LM_STUDIO_MODEL,
        "temperature": 0.1,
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


def get_last_user_query(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user" and str(message.get("content", "")).strip():
            return str(message["content"]).strip()
    raise ValueError("Kullanıcı sorusu bulunamadı.")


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
) -> str:
    answer = strip_model_references(answer)
    if not law_references and not source_references and not references:
        return answer

    parts = [answer.strip()]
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


def rerank_docs_for_query(query: str, docs: list[Any], intent: str = "general_tax") -> list[Any]:
    if intent == "social_content":
        scored_docs = [(score_doc_for_social_content(doc), index, doc) for index, doc in enumerate(docs)]
    elif intent in ("ecommerce", "handmade_goods"):
        scored_docs = [(score_doc_for_ecommerce(doc), index, doc) for index, doc in enumerate(docs)]
    elif intent in SPECIALGE_INTENT_WEIGHTS:
        scored_docs = [(score_doc_with_weights(doc, SPECIALGE_INTENT_WEIGHTS[intent]), index, doc) for index, doc in enumerate(docs)]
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
    scored_docs = [(score_doc_with_weights(doc, weights), index, doc) for index, doc in enumerate(docs)]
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
    scored_docs = [(score_doc_with_weights(doc, weights), index, doc) for index, doc in enumerate(docs)]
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


def format_rates_memory(rates: dict[str, Any], intent: str = "general_tax") -> str:
    global _rates_memory
    if _rates_memory is None:
        _rates_memory = {}
    if intent in _rates_memory:
        return _rates_memory[intent]

    gv = rates.get("gelir_vergisi_hadleri_ve_istisnalar", {})
    beyan = gv.get("beyan_sinirlari", {})
    social = rates.get("sosyal_icerik_ureticiligi_20b_2026", {})
    handmade = rates.get("evde_uretilen_urun_internet_satisi_esnaf_muafiyeti_2026", {})
    vuk = rates.get("vuk_ozel_usulsuzluk_cezalari_2026", {})
    damga = rates.get("damga_vergisi_2026", {})
    revaluation = rates.get("yeniden_degerleme_oranlari", {})
    faiz = rates.get("gecikme_ve_faiz_oranlari", {})
    wage = rates.get("asgari_ucret", {})

    lines = [
        f"Yıl: {rates.get('yil', 2026)}",
        f"Asgari ücret: brüt {money(wage.get('brut'))}, net {money(wage.get('net'))}, işçi SGK primi {money(wage.get('sgk_primi_kesintisi_isci'))}, işçi işsizlik primi {money(wage.get('issizlik_sigortasi_kesintisi_isci'))}, kesintiler toplamı {money(wage.get('kesintiler_toplami'))}, SGK tavan {money(wage.get('sgk_tavan_ucret'))}. SGK sorulursa sadece SGK işçi primini ver; toplam kesintiyi SGK diye adlandırma.",
        f"KDV: temel gıda/I liste {rates.get('kdv_oranlari', {}).get('temel_gida_liste_1')}, II liste {rates.get('kdv_oranlari', {}).get('indirimli_oran_liste_2')}, genel oran {rates.get('kdv_oranlari', {}).get('genel_kdv_orani')}.",
        f"Kurumlar vergisi: genel {rates.get('kurumlar_vergisi', {}).get('genel_oran')}, banka/finans/sigorta {rates.get('kurumlar_vergisi', {}).get('bankalar_ve_finans_kuruluslari')}, ihracat kazancı {rates.get('kurumlar_vergisi', {}).get('ihracat_kazanclari_indirimli_oran')}, üretim kazancı {rates.get('kurumlar_vergisi', {}).get('uretim_kazanclari_indirimli_oran')}.",
        f"Gelir vergisi ücret dışı tarife: {format_brackets(rates.get('gelir_vergisi_dilimleri'))}.",
        f"Gelir vergisi ücret tarife: {format_brackets(rates.get('gelir_vergisi_ucret_dilimleri'))}.",
        f"İstisna/hadler: mesken kira {money(gv.get('mesken_kira_geliri_istisnasi'))}, yemek {money(gv.get('gunluk_yemek_bedeli_istisnasi'))}, ulaşım {money(gv.get('gunluk_ulasim_bedeli_istisnasi'))}, genç girişimci {money(gv.get('genc_girisimci_kazanc_istisnasi'))}, değer artışı {money(gv.get('deger_artisi_kazanci_istisnasi'))}, arızi kazanç {money(gv.get('arizi_kazanc_istisnasi'))}.",
        f"Beyan sınırları: tek işverenden ücret {money(beyan.get('tek_isverenden_ucret'))}, birden fazla işverende sonraki toplam {money(beyan.get('birden_fazla_isverenden_ucret_birden_sonraki_toplam'))}, tevkifata tabi menkul/gayrimenkul {money(beyan.get('tevkifata_tabi_menkul_ve_gayrimenkul_sermaye_iradi'))}.",
        f"VUK özel usulsüzlük (VUK md. 353, fatura/fiş/belge verilmemesi): 1. tespit {money(vuk.get('fatura_veya_fis_verilmemesi_1_tespit'))}, 2. tespit {money(vuk.get('fatura_veya_fis_verilmemesi_2_tespit'))}, 3. tespit {money(vuk.get('fatura_veya_fis_verilmemesi_3_tespit'))}, 4. tespit {money(vuk.get('fatura_veya_fis_verilmemesi_4_tespit'))}, 5. tespit {money(vuk.get('fatura_veya_fis_verilmemesi_5_tespit'))}, 6 ve sonrası {money(vuk.get('fatura_veya_fis_verilmemesi_6_ve_sonraki_tespitler'))}, yıllık azami {money(vuk.get('her_belge_nevi_yillik_azami_ceza'))}.",
        f"Damga vergisi: 488 sayılı Kanun kapsamında her bir kağıttan alınacak damga vergisi için 2026 azami tutar {money(damga.get('azami_tutar_her_bir_kagit'))}; yüksek bedelli sözleşmelerde tavan yok deme.",
        f"Yeniden değerleme: 2026 birinci geçici vergi dönemi oranı {revaluation.get('birinci_gecici_vergi_donemi_2026', 'veri yok')} (KVK-72/2026-2, VUK mükerrer 298).",
        f"Faizler: gecikme zammı/faizi aylık {faiz.get('gecikme_zammi_ve_gecikme_faizi_aylik')}, tecil faizi yıllık {faiz.get('tecil_faizi_yillik')}, reeskont {faiz.get('reeskont_iskonto_faizi_yillik')}, avans {faiz.get('avans_faizi_yillik')}.",
    ]
    if intent in ("social_content", "digital_platform"):
        lines.append(
            f"Sosyal içerik üreticiliği/YouTube: cevabında açıkça Gelir Vergisi Kanunu mükerrer 20/B yaz. Yıllık istisna sınırı {money(social.get('yillik_istisna_siniri'))}, banka tevkifatı {social.get('banka_tevkifat_orani', 'veri yok')}, dayanak {social.get('kanuni_dayanak', 'veri yok')}, KDV istisnası için açıkça KDV Kanunu 17/4-a yaz. Şirket kurma zorunluluğu: {'yok' if social.get('sirket_kurma_zorunlulugu') is False else 'veri yok'}. Şartlar: {'; '.join(social.get('sartlar', []))}. Uyarı: {social.get('sahis_sirketi_uyarisi', '')}"
        )
    if intent in ("handmade_goods", "digital_platform"):
        lines.append(
            f"Evde üretilen/el emeği ürünlerin internetten satışı esnaf muaflığı: dayanak {handmade.get('kanuni_dayanak', 'GVK 9/1-10')}, 2026 hasılat sınırı {money(handmade.get('yillik_hasilat_siniri') or gv.get('internet_satis_hasilati_esnaf_muafiyeti_siniri'))}, banka tevkifatı {handmade.get('banka_tevkifat_orani', '%4')}, işçi çalıştırma şartlarında indirimli tevkifat {handmade.get('iscili_indirimli_tevkifat_orani', '%2')}. Şartlar: {'; '.join(handmade.get('sartlar', []))}"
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
            f"Konut/mesken kira gelirleri: GVK md. 21 kapsamında 2026 mesken kira geliri istisnası {money(gv.get('mesken_kira_geliri_istisnasi'))}; bu tutarı 70.000 TL veya 2025 tutarı gibi yazma. Kullanıcı mesken kira geliri bu istisna tutarının altında kaldı diyorsa, başka beyanı gerektiren gelir yoksa beyanname vermesine gerek olmadığını açık söyle. Kira giderlerinde götürü gider ve gerçek gider yöntemlerini ayır; götürü gider oranı %15'tir. Gerçek gider yöntemi seçilebilir; belge/tevsik ve 5 yıl saklama gerekir. Sahibi olduğu konutu kiraya verip kendisi de kirada oturan kişinin ödediği konut kirası gerçek gider kapsamında değerlendirilebilir. İstisnaya isabet eden gider kısmı indirilemez; sadece vergiye tabi hasılata isabet eden gider kısmı indirilebilir."
        )
    if intent == "real_estate_sale":
        lines.append(
            "Gayrimenkul değer artışı: ivazlı edinilen gayrimenkulde 5 yıllık süre, ÜFE endekslemesi ve istisna kontrol edilir. ÜFE endekslemesi için artışın %10 ve üzerinde olması şartını açık yaz. Miras/bağış gibi ivazsız edinimde değer artışı kazancı doğmaz; veraset ve intikal vergisi ayrı rejimdir."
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
            f"Ücret beyan sınırları: tek işverenden alınan ücret için {money(beyan.get('tek_isverenden_ucret'))}; birden sonraki işverenlerden alınan ücretlerin toplamı için {money(beyan.get('birden_fazla_isverenden_ucret_birden_sonraki_toplam'))}. Kullanıcı ikinci işveren sınırını soruyorsa 400.000 TL cevabını öne çıkar."
        )
    if intent == "vat_export":
        lines.append(
            "Hizmet ihracı KDV istisnası için hizmet Türkiye'deki müşteri için değil, yurt dışındaki müşteri için yapılmalı ve hizmetten yurt dışında yararlanılmalıdır. Bu şartı cevaba açıkça yaz."
        )
    if intent == "agriculture":
        lines.append(
            "Hayvancılık/zirai faaliyet: önce GVK md. 52-54 kapsamındaki zirai faaliyet, zirai kazanç ve işletme büyüklüğü ölçülerini değerlendir. Çiftçi/zirai üretici tarafında müstahsil makbuzu ve GVK 94 tevkifatı gündeme gelebilir; sırf hayvan alımı/satımı geçti diye otomatik ticari kazanç sonucu yazma."
        )

    _rates_memory[intent] = "\n".join(lines)
    return _rates_memory[intent]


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

