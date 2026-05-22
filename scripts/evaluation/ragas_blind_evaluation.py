import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from typing import Any

from datasets import Dataset
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, ResponseRelevancy
from ragas.run_config import RunConfig

from rag_rules import classify_intent, get_rag_policy


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "test_outputs" / "ragas"
QUESTION_PATH = ROOT / "blind_ragas_questions.json"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    load_dotenv(ROOT / ".env")
    args = parse_args()
    configure_google_api_key()

    # Import rag_api after environment setup so it picks up the selected DB/model.
    import rag_api

    questions = load_questions(args.questions)
    if args.limit:
        questions = questions[: args.limit]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now()
    suffix = started_at.strftime("%Y%m%d_%H%M%S")
    json_path = OUT_DIR / f"RAGAS_Blind_Sonuclari_{suffix}.json"
    txt_path = OUT_DIR / f"RAGAS_Blind_Raporu_{suffix}.txt"

    print(f"{len(questions)} kör soru RAGAS ile değerlendirilecek.")
    print("Not: Set LLM tarafından oluşturulmuş ve geliştirme/test optimizasyonu aşamasında kullanılmamıştır.")
    print(f"Rate limit için örnekler arası bekleme: {args.sleep} sn")

    evaluator_llm, evaluator_embeddings = build_ragas_evaluators(args)
    results: list[dict[str, Any]] = []

    for index, item in enumerate(questions, start=1):
        print(f"[{index}/{len(questions)}] {item['id']} - {item['category']}")
        result = run_one(item, args, rag_api, evaluator_llm, evaluator_embeddings)
        results.append(result)
        print(
            f"  faithfulness={format_score(result.get('faithfulness'))} "
            f"answer_relevancy={format_score(result.get('answer_relevancy'))}"
        )
        write_outputs(json_path, txt_path, build_summary(results, started_at, args), results)
        if args.sleep > 0 and index < len(questions):
            time.sleep(args.sleep)

    summary = build_summary(results, started_at, args)
    write_outputs(json_path, txt_path, summary, results)
    print("\nRAGAS değerlendirmesi tamamlandı.")
    print(f"Faithfulness ortalama: {format_score(summary['average_faithfulness'])}")
    print(f"Answer relevancy ortalama: {format_score(summary['average_answer_relevancy'])}")
    print(f"Rapor: {txt_path.relative_to(ROOT)}")
    print(f"JSON: {json_path.relative_to(ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="30 soruluk kör test setinde RAGAS faithfulness ve answer relevancy ölçümü yapar.")
    parser.add_argument("--questions", default=str(QUESTION_PATH), help="Kör soru JSON dosyası.")
    parser.add_argument("--limit", type=int, default=0, help="İlk N soruyu çalıştırır.")
    parser.add_argument("--sleep", type=float, default=20.0, help="Her soru sonrası bekleme. 20 sn yaklaşık 9 RPM altında kalmak için güvenlidir.")
    parser.add_argument("--retries", type=int, default=3, help="RAG cevap üretiminde geçici hata tekrar sayısı.")
    parser.add_argument("--retry-base-sleep", type=float, default=25.0)
    parser.add_argument("--evaluator-model", default=os.getenv("GEMINI_EVALUATOR_MODEL", os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest")))
    parser.add_argument("--embedding-model", default=os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"))
    return parser.parse_args()


def run_one(
    item: dict[str, Any],
    args: argparse.Namespace,
    rag_api: Any,
    evaluator_llm: LangchainLLMWrapper,
    evaluator_embeddings: LangchainEmbeddingsWrapper,
) -> dict[str, Any]:
    question = item["question"]
    started = time.perf_counter()
    answer = ""
    contexts: list[str] = []
    error = ""
    ragas_error = ""
    faithfulness = None
    answer_relevancy = None

    try:
        contexts = collect_contexts(question, rag_api)
        answer = call_rag_with_retry(question, rag_api, args)
    except Exception as exc:
        error = str(exc)

    if answer and contexts:
        try:
            scores = evaluate_ragas_one(
                question=question,
                answer=answer,
                contexts=contexts,
                evaluator_llm=evaluator_llm,
                evaluator_embeddings=evaluator_embeddings,
            )
            faithfulness = scores.get("faithfulness")
            answer_relevancy = scores.get("answer_relevancy")
        except Exception as exc:
            ragas_error = str(exc)

    return {
        "id": item["id"],
        "category": item["category"],
        "question": question,
        "answer": answer,
        "retrieved_contexts": contexts,
        "context_count": len(contexts),
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "error": error,
        "ragas_error": ragas_error,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }


def collect_contexts(question: str, rag_api: Any) -> list[str]:
    intent = classify_intent(question)
    target_year = rag_api.infer_target_year(question)
    policy = get_rag_policy(intent)
    contexts: list[str] = []
    seen = set()

    def add_context(text: str, max_chars: int = 1800) -> None:
        cleaned = clean_context(text, max_chars=max_chars)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            contexts.append(cleaned)

    rates_memory = rag_api.format_rates_memory(rag_api.load_json(rag_api.RATES_PATH), intent, target_year)
    add_context(f"GÜNCEL ORAN VE KURAL HAFIZASI:\n{rates_memory}", max_chars=2600)

    guardrail_context = build_guardrail_context(intent, question, rag_api)
    if guardrail_context:
        add_context(f"KONUYA ÖZEL GUARDRAIL:\n{guardrail_context}", max_chars=2600)

    docs = []
    docs.extend(rag_api.get_law_documents(question, intent, policy))
    docs.extend(rag_api.get_source_documents(question, intent, policy))
    docs.extend(rag_api.get_specialge_documents(question, intent, policy))
    for doc in docs:
        add_context(doc.page_content, max_chars=1600)
    return contexts[:7]


def build_guardrail_context(intent: str, question: str, rag_api: Any) -> str:
    normalized = classify_safe_normalize(question)
    if intent == "foreign_employer_work":
        return rag_api.build_foreign_employer_work_guardrail_answer()
    if intent == "vehicle_resale":
        return rag_api.build_vehicle_resale_guardrail_answer()
    if intent == "second_hand_personal_sale":
        return rag_api.build_second_hand_personal_sale_guardrail_answer()
    if intent == "job_change_wage":
        return rag_api.build_job_change_wage_guardrail_answer()
    if intent == "social_content":
        return rag_api.build_social_content_guardrail_answer()
    if intent == "wedding_gift":
        return rag_api.build_wedding_gift_guardrail_answer()
    if intent == "self_employment":
        return rag_api.build_one_off_consulting_guardrail_answer()
    if intent == "real_estate_sale":
        if any(token in normalized for token in ("miras", "babam", "annem", "dedem", "veraset")):
            return rag_api.build_inherited_real_estate_guardrail_answer()
        return rag_api.build_real_estate_sale_guardrail_answer()
    if intent == "inheritance_gift":
        return rag_api.build_inheritance_declaration_guardrail_answer()
    if intent == "rental_income":
        if any(token in normalized for token in ("dukkan", "dükkan", "isyeri", "işyeri", "stopaj")):
            return rag_api.build_workplace_rent_guardrail_answer()
        if any(token in normalized for token in ("altinda", "altında", "sinirin", "sınırın")):
            return rag_api.build_rental_below_exemption_guardrail_answer()
    if intent == "wage":
        if any(token in normalized for token in ("asgari", "sgk")):
            return rag_api.build_minimum_wage_guardrail_answer()
        if any(token in normalized for token in ("iki is", "iki iş", "birden fazla", "ikinci")):
            return rag_api.build_multi_employer_wage_guardrail_answer()
        return rag_api.build_wage_bracket_guardrail_answer()
    if intent == "ecommerce":
        return rag_api.build_ecommerce_start_guardrail_answer()
    if intent == "mtv":
        return rag_api.build_mtv_sale_guardrail_answer()
    if intent == "excise_tax":
        return rag_api.build_new_car_excise_guardrail_answer()
    if intent == "vat":
        if any(token in normalized for token in ("binek", "otomobil", "arac", "araç")):
            return rag_api.build_passenger_car_vat_guardrail_answer()
        if "tevkifat" in normalized:
            return rag_api.build_vat_withholding_guardrail_answer()
    return ""


def classify_safe_normalize(value: str) -> str:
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
        .replace("/", " ")
    )


def call_rag_with_retry(question: str, rag_api: Any, args: argparse.Namespace) -> str:
    payload = {"mode": "technical", "messages": [{"role": "user", "content": question}]}
    last_error = None
    for attempt in range(max(0, args.retries) + 1):
        try:
            return rag_api.handle_chat(payload).get("answer", "")
        except Exception as exc:
            last_error = exc
            if not is_retryable(str(exc)) or attempt >= args.retries:
                raise
            time.sleep(min(args.retry_base_sleep * (attempt + 1), 120.0))
    raise last_error or RuntimeError("RAG cevap üretimi başarısız oldu.")


def evaluate_ragas_one(
    question: str,
    answer: str,
    contexts: list[str],
    evaluator_llm: LangchainLLMWrapper,
    evaluator_embeddings: LangchainEmbeddingsWrapper,
) -> dict[str, float | None]:
    dataset = Dataset.from_list(
        [
            {
                "user_input": question,
                "response": answer,
                "retrieved_contexts": contexts,
            }
        ]
    )
    result = evaluate(
        dataset,
        metrics=[
            Faithfulness(llm=evaluator_llm),
            ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings, strictness=1),
        ],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        run_config=RunConfig(timeout=180, max_retries=2, max_wait=65, max_workers=1),
        batch_size=1,
        show_progress=False,
        raise_exceptions=False,
    )
    row = result.to_pandas().iloc[0].to_dict()
    return {
        "faithfulness": safe_float(row.get("faithfulness")),
        "answer_relevancy": safe_float(row.get("answer_relevancy")),
    }


def build_ragas_evaluators(args: argparse.Namespace) -> tuple[LangchainLLMWrapper, LangchainEmbeddingsWrapper]:
    llm = ChatGoogleGenerativeAI(model=args.evaluator_model, temperature=0)
    embeddings = HuggingFaceEmbeddings(model_name=args.embedding_model, model_kwargs={"device": "cpu"})
    return LangchainLLMWrapper(llm), LangchainEmbeddingsWrapper(embeddings)


def build_summary(results: list[dict[str, Any]], started_at: datetime, args: argparse.Namespace) -> dict[str, Any]:
    faithfulness_values = [r["faithfulness"] for r in results if isinstance(r.get("faithfulness"), (int, float))]
    relevancy_values = [r["answer_relevancy"] for r in results if isinstance(r.get("answer_relevancy"), (int, float))]
    return {
        "report_title": "RAGAS Kör Test Değerlendirme Raporu",
        "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "question_source": "LLM tarafından oluşturulmuş, geliştirme ve benchmark optimizasyonu aşamasında kullanılmamış kör soru seti",
        "question_count": len(results),
        "evaluator_model": args.evaluator_model,
        "embedding_model": args.embedding_model,
        "average_faithfulness": round(statistics.mean(faithfulness_values), 3) if faithfulness_values else None,
        "average_answer_relevancy": round(statistics.mean(relevancy_values), 3) if relevancy_values else None,
        "successful_ragas_count": sum(1 for r in results if r.get("faithfulness") is not None and r.get("answer_relevancy") is not None),
        "error_count": sum(1 for r in results if r.get("error") or r.get("ragas_error")),
    }


def write_outputs(json_path: Path, txt_path: Path, summary: dict[str, Any], results: list[dict[str, Any]]) -> None:
    json_path.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "=" * 72,
        summary["report_title"].upper(),
        "=" * 72,
        f"Tarih: {summary['started_at']}",
        f"Soru kaynağı: {summary['question_source']}",
        f"Soru sayısı: {summary['question_count']}",
        f"Evaluator model: {summary['evaluator_model']}",
        f"Embedding model: {summary['embedding_model']}",
        f"Faithfulness ortalama: {format_score(summary['average_faithfulness'])}",
        f"Answer relevancy ortalama: {format_score(summary['average_answer_relevancy'])}",
        f"Başarılı RAGAS ölçümü: {summary['successful_ragas_count']}/{summary['question_count']}",
        "",
    ]
    for result in results:
        lines.extend(
            [
                "-" * 72,
                f"{result['id']} | {result['category']}",
                f"Soru: {result['question']}",
                f"Context sayısı: {result['context_count']}",
                f"Faithfulness: {format_score(result.get('faithfulness'))}",
                f"Answer relevancy: {format_score(result.get('answer_relevancy'))}",
            ]
        )
        if result.get("error"):
            lines.append(f"Hata: {result['error']}")
        if result.get("ragas_error"):
            lines.append(f"RAGAS hata: {result['ragas_error']}")
        lines.append("")
    txt_path.write_text("\n".join(lines), encoding="utf-8")


def load_questions(path: str) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload["questions"]


def configure_google_api_key() -> None:
    if not os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY", "")


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def clean_context(text: str, max_chars: int = 1600) -> str:
    value = " ".join(str(text or "").split())
    return value[:max_chars]


def safe_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        number = float(value)
        if number != number:
            return None
        return round(number, 3)
    except Exception:
        return None


def is_retryable(message: str) -> bool:
    normalized = message.lower()
    return any(token in normalized for token in ("429", "503", "quota", "resource_exhausted", "unavailable", "overloaded"))


def format_score(value: Any) -> str:
    return "Yok" if value is None else f"{float(value):.3f}"


if __name__ == "__main__":
    main()
