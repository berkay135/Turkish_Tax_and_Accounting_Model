import argparse
import hashlib
import os
import re
import shutil
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from tqdm import tqdm


os.environ["ANONYMIZED_TELEMETRY"] = "False"

ROOT = Path(__file__).resolve().parent
LAW_DIR = ROOT / "kanun"
DB_DIR = ROOT / "chroma_laws"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

LAW_FILES = {
    "kanun_193.pdf": ("193", "Gelir Vergisi Kanunu"),
    "kanun_197_mtv.pdf": ("197", "Motorlu Tasitlar Vergisi Kanunu"),
    "kanun_213.pdf": ("213", "Vergi Usul Kanunu"),
    "kanun_3065.pdf": ("3065", "Katma Deger Vergisi Kanunu"),
    "kanun_4760_otv.pdf": ("4760", "Ozel Tuketim Vergisi Kanunu"),
    "kanun_488_damga.pdf": ("488", "Damga Vergisi Kanunu"),
    "kanun_5520.pdf": ("5520", "Kurumlar Vergisi Kanunu"),
}

ARTICLE_PATTERN = re.compile(
    r"(?im)(?=^\s*(?:mukerrer\s+madde|mükerrer\s+madde|gecici\s+madde|geçici\s+madde|madde)\s+[\w/.-]+)"
)
ARTICLE_NO_PATTERN = re.compile(
    r"(?im)^\s*((?:mukerrer\s+madde|mükerrer\s+madde|gecici\s+madde|geçici\s+madde|madde)\s+[\w/.-]+)"
)


def main() -> None:
    args = parse_args()
    if args.reset and DB_DIR.exists():
        shutil.rmtree(DB_DIR)

    documents = []
    metadatas = []
    ids = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1800,
        chunk_overlap=250,
        separators=["\n\n", "\n", ".", " ", ""],
    )

    for file_name, (law_no, law_name) in LAW_FILES.items():
        pdf_path = LAW_DIR / file_name
        if not pdf_path.exists():
            print(f"Atlandi, dosya yok: {pdf_path}")
            continue

        print(f"Okunuyor: {file_name} - {law_name}")
        text = extract_pdf_text(pdf_path)
        articles = split_articles(text)
        if not articles:
            articles = [("tum_metin", clean_whitespace(text))]

        for article_index, (article_no, article_text) in enumerate(tqdm(articles, desc=f"{law_no} bolunuyor")):
            full_text = f"KANUN: {law_name}\nKANUN NO: {law_no}\nMADDE: {article_no}\nMETIN: {article_text}"
            chunks = splitter.split_text(full_text)
            for chunk_index, chunk in enumerate(chunks):
                chunk_id = stable_id(law_no, article_no, article_index, chunk_index, chunk)
                documents.append(chunk)
                metadatas.append(
                    {
                        "source_type": "law",
                        "law_no": law_no,
                        "law_name": law_name,
                        "article_no": article_no,
                        "file_name": file_name,
                    }
                )
                ids.append(chunk_id)

    if not documents:
        raise RuntimeError("Vektorlenecek kanun metni bulunamadi.")

    embedding_function = create_embeddings()
    vector_db = Chroma(persist_directory=str(DB_DIR), embedding_function=embedding_function)

    batch_size = 1000
    for start in tqdm(range(0, len(documents), batch_size), desc="Kanunlar vektorlestiriliyor"):
        vector_db.add_texts(
            texts=documents[start : start + batch_size],
            metadatas=metadatas[start : start + batch_size],
            ids=ids[start : start + batch_size],
        )

    print(f"Tamamlandi: {len(documents)} kanun chunk'i {DB_DIR} icine eklendi.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kanun PDF'lerini ChromaDB icin vektorlestirir.")
    parser.add_argument("--reset", action="store_true", help="Mevcut chroma_laws klasorunu silip bastan olusturur.")
    return parser.parse_args()


def extract_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages = []
    for page_index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"\n[SAYFA {page_index}]\n{text}")
    return "\n".join(pages)


def split_articles(text: str) -> list[tuple[str, str]]:
    normalized = normalize_article_headers(text)
    parts = [part.strip() for part in ARTICLE_PATTERN.split(normalized) if part.strip()]
    articles = []
    for part in parts:
        match = ARTICLE_NO_PATTERN.search(part)
        article_no = clean_whitespace(match.group(1)) if match else "madde_bilinmiyor"
        if len(part) >= 120:
            articles.append((article_no, clean_whitespace(part)))
    return articles


def normalize_article_headers(text: str) -> str:
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        stripped = re.sub(r"^(MADDE|Madde)\s+", "Madde ", stripped)
        stripped = re.sub(r"^(MÜKERRER MADDE|Mükerrer Madde)\s+", "Mükerrer Madde ", stripped)
        stripped = re.sub(r"^(GEÇİCİ MADDE|Geçici Madde)\s+", "Geçici Madde ", stripped)
        lines.append(stripped)
    return "\n".join(lines)


def create_embeddings() -> HuggingFaceEmbeddings:
    try:
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cuda"},
        )
    except Exception as exc:
        print(f"CUDA embedding acilamadi, CPU deneniyor: {exc}")
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )


def stable_id(law_no: str, article_no: str, article_index: int, chunk_index: int, chunk: str) -> str:
    digest = hashlib.sha1(chunk.encode("utf-8")).hexdigest()[:12]
    safe_article = re.sub(r"[^a-zA-Z0-9_-]+", "_", article_no.lower()).strip("_")
    return f"law_{law_no}_{article_index}_{safe_article}_{chunk_index}_{digest}"


def clean_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


if __name__ == "__main__":
    main()
