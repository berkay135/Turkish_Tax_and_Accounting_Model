import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from pypdf import PdfReader
from tqdm import tqdm


os.environ["ANONYMIZED_TELEMETRY"] = "False"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT / "resmi_kaynaklar"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")


def slugify_embedding_model(model_name: str) -> str:
    slug = str(model_name or "").lower().replace("/", "_")
    slug = re.sub(r"[^a-z0-9_]+", "_", slug).strip("_")
    return slug or "embedding_model"


EMBEDDING_DB_SLUG = os.getenv("EMBEDDING_DB_SLUG", slugify_embedding_model(EMBEDDING_MODEL))
DB_DIR = Path(os.getenv("SOURCE_CHROMA_DB_DIR", str(ROOT / "vector_dbs" / EMBEDDING_DB_SLUG / "chroma_sources")))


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

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".json"}
SCRAPED_SOURCE_FILES = [
    ROOT / "tum_tebligler.json",
    ROOT / "tum_sirkulerler.json",
]

SOURCE_URLS = {
    "esnaf_muafligi_9_1_10.pdf": "https://cdn.gib.gov.tr/api/gibportal-file/file/getFileResources?objectKey=arsiv%2Fyardim-kaynaklar%2Finfografikler%2Fpdfs%2Fesnaf_muafiyeti9_1_10.pdf",
    "esnaf_muafligi_rehberi_2025.pdf": "https://cdn.gib.gov.tr/api/gibportal-file/file/getFileResources?objectKey=arsiv%2Fonceki-dokumanlar%2F2025_esnaf_muafligi.pdf",
    "esnaf_muafligi_9_1_6.pdf": "https://cdn.gib.gov.tr/api/gibportal-file/file/getFileResources?objectKey=arsiv%2Fyardim-kaynaklar%2Finfografikler%2Fpdfs%2Fesnaf_muafiyeti9_1_6.pdf",
}


def main() -> None:
    args = parse_args()
    if args.reset and DB_DIR.exists():
        shutil.rmtree(DB_DIR)

    SOURCE_DIR.mkdir(exist_ok=True)

    documents = []
    metadatas = []
    ids = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=220,
        separators=["\n\n", "\n", ".", " ", ""],
    )

    files = sorted(path for path in SOURCE_DIR.rglob("*") if path.suffix.lower() in SUPPORTED_EXTENSIONS)
    files.extend(path for path in SCRAPED_SOURCE_FILES if path.exists())
    for path in files:
        display_path = display_source_path(path)
        print(f"Okunuyor: {display_path}")
        for section_index, section in enumerate(read_source_file(path), start=1):
            text = section["text"]
            if len(text) < 80:
                continue
            title = section.get("title") or infer_title(path, text)
            source_type = section.get("source_type") or infer_source_type(path, text)
            chunks = splitter.split_text(f"KAYNAK: {title}\nTUR: {source_type}\nMETIN: {text}")
            for chunk_index, chunk in enumerate(chunks):
                metadata = {
                    "source_type": source_type,
                    "title": title,
                    "file_name": path.name,
                    "relative_path": display_path,
                    "section": section.get("section", str(section_index)),
                    "page": section.get("page", ""),
                    "url": section.get("url") or SOURCE_URLS.get(path.name, ""),
                    "date": section.get("date", ""),
                    "number": section.get("number", ""),
                    "law_number": section.get("law_number", ""),
                    "law_title": section.get("law_title", ""),
                }
                documents.append(chunk)
                metadatas.append(metadata)
                ids.append(stable_id(path, section.get("section", str(section_index)), chunk_index, chunk))

    if not documents:
        raise RuntimeError(f"Vektorlenecek resmi kaynak bulunamadi: {SOURCE_DIR}")

    embedding_function = create_embeddings()
    vector_db = Chroma(persist_directory=str(DB_DIR), embedding_function=embedding_function)

    batch_size = 1000
    for start in tqdm(range(0, len(documents), batch_size), desc="Resmi kaynaklar vektorlestiriliyor"):
        vector_db.add_texts(
            texts=documents[start : start + batch_size],
            metadatas=metadatas[start : start + batch_size],
            ids=ids[start : start + batch_size],
        )

    print(f"Tamamlandi: {len(documents)} resmi kaynak chunk'i {DB_DIR} icine eklendi.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GIB rehber/teblig/sirkuler gibi resmi kaynaklari ChromaDB icin vektorlestirir.")
    parser.add_argument("--reset", action="store_true", help="Mevcut chroma_sources klasorunu silip bastan olusturur.")
    return parser.parse_args()


def read_source_file(path: Path) -> list[dict[str, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return read_pdf(path)
    if suffix == ".json":
        return read_json(path)
    return [{"section": "metin", "text": path.read_text(encoding="utf-8", errors="replace")}]


def read_json(path: Path) -> list[dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    source_type = scraped_source_type(path)
    if source_type and isinstance(data, list):
        return [section for section in (json_record_to_section(item, source_type, index) for index, item in enumerate(data, start=1)) if section]
    return [{"section": "json", "text": json.dumps(data, ensure_ascii=False, indent=2)}]


def json_record_to_section(item: object, source_type: str, index: int) -> dict[str, str] | None:
    if not isinstance(item, dict):
        return None

    title = clean_whitespace(str(item.get("title") or ""))
    content = clean_whitespace(str(item.get("content") or ""))
    if not title and not content:
        return None

    number = clean_whitespace(str(item.get("number") or item.get("official_gazette_number") or ""))
    date = clean_whitespace(str(item.get("date") or item.get("updated_at") or item.get("created_at") or ""))
    law_number = clean_whitespace(str(item.get("law_number") or ""))
    law_title = clean_whitespace(str(item.get("law_title") or ""))
    summary = clean_whitespace(str(item.get("summary") or ""))
    article_references = format_article_references(item.get("article_references") or [])

    lines = [
        f"BAŞLIK: {title}",
        f"TÜR: {source_type}",
        f"TARİH: {date}",
        f"SAYI: {number}",
        f"KANUN: {law_title} ({law_number})".strip(),
    ]
    if summary:
        lines.append(f"ÖZET: {summary}")
    if article_references:
        lines.append(f"İLGİLİ MADDELER: {article_references}")
    lines.append(f"METİN: {content}")

    return {
        "section": f"{source_type}_{item.get('id') or index}",
        "text": "\n".join(line for line in lines if line.strip()),
        "title": title,
        "source_type": source_type,
        "url": clean_whitespace(str(item.get("url") or "")),
        "date": date,
        "number": number,
        "law_number": law_number,
        "law_title": law_title,
    }


def read_pdf(path: Path) -> list[dict[str, str]]:
    reader = PdfReader(str(path))
    sections = []
    for page_index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            sections.append({"page": f"Sayfa {page_index}", "section": f"Sayfa {page_index}", "text": clean_whitespace(text)})
    return sections


def infer_title(path: Path, text: str) -> str:
    for line in re.split(r"[\r\n]+", text):
        clean = clean_whitespace(line)
        if 12 <= len(clean) <= 140:
            return clean
    return path.stem.replace("_", " ").replace("-", " ").title()


def infer_source_type(path: Path, text: str) -> str:
    scraped_type = scraped_source_type(path)
    if scraped_type:
        return scraped_type
    normalized = normalize_text(f"{path.name} {text[:1000]}")
    if "teblig" in normalized or "tebliğ" in normalized:
        return "teblig"
    if "sirkuler" in normalized or "sirküler" in normalized:
        return "sirkuler"
    if "infografik" in normalized:
        return "infografik"
    if "rehber" in normalized:
        return "rehber"
    if "yararli bilgiler" in normalized or "yararlı bilgiler" in normalized:
        return "yararli_bilgiler"
    return "resmi_kaynak"


def scraped_source_type(path: Path) -> str:
    name = path.name.lower()
    if name == "tum_tebligler.json":
        return "teblig"
    if name == "tum_sirkulerler.json":
        return "sirkuler"
    return ""


def format_article_references(article_references: list[object]) -> str:
    titles = []
    for item in article_references:
        if isinstance(item, dict):
            title = clean_whitespace(str(item.get("title") or ""))
            if title:
                titles.append(title)
    return "; ".join(titles[:8])


def display_source_path(path: Path) -> str:
    try:
        return str(path.relative_to(SOURCE_DIR))
    except ValueError:
        return path.name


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


def stable_id(path: Path, section_key: object, chunk_index: int, chunk: str) -> str:
    digest = hashlib.sha1(chunk.encode("utf-8")).hexdigest()[:12]
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", path.stem.lower()).strip("_")
    safe_section = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(section_key).lower()).strip("_")
    return f"source_{safe_name}_{safe_section}_{chunk_index}_{digest}"


def normalize_text(value: str) -> str:
    return (
        str(value or "")
        .lower()
        .replace("ı", "i")
        .replace("ğ", "g")
        .replace("ü", "u")
        .replace("ş", "s")
        .replace("ö", "o")
        .replace("ç", "c")
        .replace("-", " ")
    )


def clean_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


if __name__ == "__main__":
    main()
