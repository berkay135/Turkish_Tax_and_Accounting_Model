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


ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT / "frontend"
DB_DIR = ROOT / "chroma_db"
RATES_PATH = ROOT / "guncel_oranlar.json"
TERMS_PATH = ROOT / "terimler.json"

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LM_STUDIO_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234").rstrip("/")
LM_STUDIO_MODEL = os.getenv("LM_STUDIO_MODEL", "local-model")
HOST = os.getenv("RAG_API_HOST", "127.0.0.1")
PORT = int(os.getenv("RAG_API_PORT", "3000"))

RAG_RESULT_COUNT = 5
MAX_CONTEXT_CHARS = 5200

_vector_db = None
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

    relevant_docs = get_vector_db().similarity_search(query, k=RAG_RESULT_COUNT)
    context_text = format_docs_for_prompt(relevant_docs)
    references = format_references(relevant_docs)

    prompt = build_prompt(
        query=query,
        messages=messages,
        mode=mode,
        rates=format_rates_memory(load_json(RATES_PATH)),
        terms=format_terms_memory(load_json(TERMS_PATH)),
        context=context_text,
    )

    answer = call_lm_studio(prompt)
    return {"answer": append_references(answer, references)}


def get_vector_db() -> Chroma:
    global _vector_db
    if _vector_db is not None:
        return _vector_db

    print("ChromaDB yükleniyor...")
    try:
        embedding_function = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cuda"},
        )
    except Exception as exc:
        print(f"CUDA embedding açılamadı, CPU deneniyor: {exc}")
        embedding_function = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )

    _vector_db = Chroma(
        persist_directory=str(DB_DIR),
        embedding_function=embedding_function,
    )
    return _vector_db


def build_prompt(
    query: str,
    messages: list[dict[str, Any]],
    mode: str,
    rates: str,
    terms: str,
    context: str,
) -> str:
    tone = (
        "Cevaplarda teknik vergi terminolojisini kullan, ancak gereksiz uzatma."
        if mode == "technical"
        else "Cevapları sade, anlaşılır ve kısa paragraflarla ver."
    )

    history = format_history(messages)
    return f"""
Sen uzman bir Türk vergi danışmanısın. Amacın kullanıcıların vergi ve muhasebe sorunlarına güncel mevzuata ve emsal özelgelere dayanarak kesin ve profesyonel cevaplar vermektir.

KURALLAR:
1. Asla kendi kafandan vergi oranı, asgari ücret, ceza, istisna veya had tutarı uydurma. Sayısal cevaplarda sadece "2026 GÜNCEL BİLGİLER" kısmındaki verileri kullan.
2. Eğer sorunun detayı "EMSAL ÖZELGELER" kısmında geçiyorsa cevabında özelgenin tarih/sayı bilgisini kaynak olarak belirt.
3. Özelgeler geçmiş tarihli olsa bile oran ve tutar konusunda 2026 güncel bilgileri esas al; eski oranları güncel oran gibi sunma.
4. Hukuki terimleri kullan ama mükellefin anlayacağı dilde açıkla. Gerekirse "TERİMLER SÖZLÜĞÜ" kısmını referans al.
5. Soru vergi dışıysa kibarca cevaplayamayacağını belirt.
6. Emsal özelge bulunmazsa bunu açıkça söyle; yine de güncel oran hafızasındaki kesin bilgilerle sınırlı kal.
7. Fatura veya fiş verilmemesi/düzenlenmemesi cezasında 2026 için VUK özel usulsüzlük (VUK md. 353) tablosundaki tespit tutarlarını kullan. Yüzde ceza oranı, VUK 380 veya hafızada olmayan farklı madde/tutar ekleme.
8. Kaynak numarası uydurma. Cevabın sonunda ayrıca "Referanslar" başlığı açmana gerek yok; sistem ChromaDB'den gelen özelge referanslarını otomatik ekleyecek.
{tone}

2026 GÜNCEL BİLGİLER:
{rates}

TERİMLER SÖZLÜĞÜ:
{terms}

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
        return "Bu soru için ChromaDB'den ilgili özelge bulunamadı."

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
            "Metin:"
        )
        body_budget = max(500, min(remaining - len(header), 1100))
        body = truncate_text(clean_whitespace(doc.page_content), body_budget)
        block = f"{header}\n{body}"
        blocks.append(block)
        remaining -= len(block)
        if remaining <= 0:
            break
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
                "url": str(metadata.get("url", "")),
            }
        )
    return references


def append_references(answer: str, references: list[dict[str, str]]) -> str:
    if not references:
        return answer

    lines = [
        f"{index}. {ref['number']} | {ref['date']} - {ref['title']}"
        for index, ref in enumerate(references, start=1)
    ]
    return f"{answer.strip()}\n\nReferanslar\n" + "\n".join(lines)


def extract_title(page_content: str) -> str:
    match = re.search(r"BAŞLIK:\s*(.+?)(?:\n|$)", page_content or "")
    if match:
        return match.group(1).strip()
    return clean_whitespace(page_content)[:120] or "Başlık yok"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def format_terms_memory(terms: dict[str, str]) -> str:
    global _terms_memory
    if _terms_memory is None:
        _terms_memory = "\n".join(f"{key}: {value}" for key, value in terms.items())
    return _terms_memory


def format_rates_memory(rates: dict[str, Any]) -> str:
    global _rates_memory
    if _rates_memory is not None:
        return _rates_memory

    gv = rates.get("gelir_vergisi_hadleri_ve_istisnalar", {})
    beyan = gv.get("beyan_sinirlari", {})
    vuk = rates.get("vuk_ozel_usulsuzluk_cezalari_2026", {})
    damga = rates.get("damga_vergisi_2026", {})
    faiz = rates.get("gecikme_ve_faiz_oranlari", {})

    lines = [
        f"Yıl: {rates.get('yil', 2026)}",
        f"Asgari ücret: brüt {money(rates.get('asgari_ucret', {}).get('brut'))}, net {money(rates.get('asgari_ucret', {}).get('net'))}, SGK tavan {money(rates.get('asgari_ucret', {}).get('sgk_tavan_ucret'))}.",
        f"KDV: temel gıda/I liste {rates.get('kdv_oranlari', {}).get('temel_gida_liste_1')}, II liste {rates.get('kdv_oranlari', {}).get('indirimli_oran_liste_2')}, genel oran {rates.get('kdv_oranlari', {}).get('genel_kdv_orani')}.",
        f"Kurumlar vergisi: genel {rates.get('kurumlar_vergisi', {}).get('genel_oran')}, banka/finans/sigorta {rates.get('kurumlar_vergisi', {}).get('bankalar_ve_finans_kuruluslari')}, ihracat kazancı {rates.get('kurumlar_vergisi', {}).get('ihracat_kazanclari_indirimli_oran')}, üretim kazancı {rates.get('kurumlar_vergisi', {}).get('uretim_kazanclari_indirimli_oran')}.",
        f"Gelir vergisi ücret dışı tarife: {format_brackets(rates.get('gelir_vergisi_dilimleri'))}.",
        f"Gelir vergisi ücret tarife: {format_brackets(rates.get('gelir_vergisi_ucret_dilimleri'))}.",
        f"İstisna/hadler: mesken kira {money(gv.get('mesken_kira_geliri_istisnasi'))}, yemek {money(gv.get('gunluk_yemek_bedeli_istisnasi'))}, ulaşım {money(gv.get('gunluk_ulasim_bedeli_istisnasi'))}, genç girişimci {money(gv.get('genc_girisimci_kazanc_istisnasi'))}, değer artışı {money(gv.get('deger_artisi_kazanci_istisnasi'))}, arızi kazanç {money(gv.get('arizi_kazanc_istisnasi'))}.",
        f"Beyan sınırları: tek işverenden ücret {money(beyan.get('tek_isverenden_ucret'))}, birden fazla işverende sonraki toplam {money(beyan.get('birden_fazla_isverenden_ucret_birden_sonraki_toplam'))}, tevkifata tabi menkul/gayrimenkul {money(beyan.get('tevkifata_tabi_menkul_ve_gayrimenkul_sermaye_iradi'))}.",
        f"VUK özel usulsüzlük (VUK md. 353, fatura/fiş/belge verilmemesi): 1. tespit {money(vuk.get('fatura_veya_fis_verilmemesi_1_tespit'))}, 2. tespit {money(vuk.get('fatura_veya_fis_verilmemesi_2_tespit'))}, 3. tespit {money(vuk.get('fatura_veya_fis_verilmemesi_3_tespit'))}, 4. tespit {money(vuk.get('fatura_veya_fis_verilmemesi_4_tespit'))}, 5. tespit {money(vuk.get('fatura_veya_fis_verilmemesi_5_tespit'))}, 6 ve sonrası {money(vuk.get('fatura_veya_fis_verilmemesi_6_ve_sonraki_tespitler'))}, yıllık azami {money(vuk.get('her_belge_nevi_yillik_azami_ceza'))}.",
        f"Damga vergisi: azami tutar {money(damga.get('azami_tutar_her_bir_kagit'))}.",
        f"Faizler: gecikme zammı/faizi aylık {faiz.get('gecikme_zammi_ve_gecikme_faizi_aylik')}, tecil faizi yıllık {faiz.get('tecil_faizi_yillik')}, reeskont {faiz.get('reeskont_iskonto_faizi_yillik')}, avans {faiz.get('avans_faizi_yillik')}.",
    ]
    _rates_memory = "\n".join(lines)
    return _rates_memory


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
    print(f"Vergi Asistanı Python RAG API: http://{HOST}:{PORT}")
    print(f"LM Studio: {LM_STUDIO_BASE_URL}/v1/chat/completions | model={LM_STUDIO_MODEL}")
    server.serve_forever()


if __name__ == "__main__":
    main()
