import argparse
import importlib.util
import json
import os
import re
import statistics
import sys
import time
import types
from datetime import datetime
from pathlib import Path
from typing import Any

from gemini_no_rag_test import (
    PASS_THRESHOLD,
    evaluate_answer,
    extract_references,
    filter_scenarios,
    load_dotenv,
    load_scenarios,
)


ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = Path(os.getenv("RAG_GEMINI_REPORT_DIR", str(ROOT / "test_outputs" / "rag_gemini")))

VENV_PYTHON = ROOT / "venv" / "Scripts" / "python.exe"
if (
    VENV_PYTHON.exists()
    and Path(sys.executable).resolve() != VENV_PYTHON.resolve()
    and not os.environ.get("VERGI_RAG_TEST_NO_REEXEC")
    and importlib.util.find_spec("langchain_community") is None
):
    os.environ["VERGI_RAG_TEST_NO_REEXEC"] = "1"
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])

try:
    import dotenv  # noqa: F401
except ModuleNotFoundError:
    dotenv_stub = types.ModuleType("dotenv")

    def _fallback_load_dotenv(*args: Any, **kwargs: Any) -> bool:
        load_dotenv(ROOT / ".env")
        return True

    dotenv_stub.load_dotenv = _fallback_load_dotenv
    sys.modules["dotenv"] = dotenv_stub

from rag_api import handle_chat

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    load_dotenv(ROOT / ".env")
    args = parse_args()
    scenarios = load_scenarios(args.suite)
    scenarios = filter_scenarios(scenarios, args.from_id, args.to_id)
    scenarios = scenarios[: args.limit] if args.limit else scenarios

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now()
    suffix = started_at.strftime("%Y%m%d_%H%M%S")
    suite_slug = args.suite.replace("-", "_")
    report_path = REPORT_DIR / f"RAG_Gemini_{suite_slug}_Raporu_{suffix}.txt"
    json_path = REPORT_DIR / f"RAG_Gemini_{suite_slug}_Sonuclari_{suffix}.json"

    print(f"{len(scenarios)} senaryo RAG'li Gemini ile test edilecek. Suite: {args.suite}")
    print("Not: Bu test rag_api.handle_chat kullanır; mevcut RAG/prompt/guardrail akışı neyse onu ölçer.")

    results = []
    for index, scenario in enumerate(scenarios, start=1):
        print(f"[{index}/{len(scenarios)}] {scenario['suite']}:{scenario['id']} - {scenario['category']}")
        results.append(run_scenario(scenario, args))
        if args.sleep > 0 and index < len(scenarios):
            time.sleep(args.sleep)

    summary = build_summary(results, started_at, args)
    write_text_report(report_path, summary, results)
    write_json_report(json_path, summary, results)

    print(f"\nOrtalama dogruluk: {summary['average_score']:.1f}%")
    print(f"Basarili test: {summary['passed_count']}/{summary['total_tests']}")
    print(f"Rapor: {report_path.relative_to(ROOT)}")
    print(f"JSON sonuc: {json_path.relative_to(ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mevcut rag_api akışını gemini/real_life/comprehensive test setleriyle tek runner üzerinden test eder."
    )
    parser.add_argument(
        "--suite",
        choices=["gemini", "real_life", "comprehensive", "all"],
        default="all",
        help="Çalıştırılacak test seti. Varsayılan: all",
    )
    parser.add_argument("--limit", type=int, default=0, help="Sadece ilk N testi çalıştırır.")
    parser.add_argument("--from-id", default="", help="Bu test ID'sinden itibaren çalıştırır. Örnek: G05, RL03, T10")
    parser.add_argument("--to-id", default="", help="Bu test ID'sine kadar çalıştırır. Örnek: G10, RL07, T20")
    parser.add_argument(
        "--sleep",
        type=float,
        default=6.5,
        help="Testler arası bekleme. Varsayılan 10 RPM altı güvenli ayardır.",
    )
    parser.add_argument("--retries", type=int, default=3, help="429/503 gibi geçici Gemini API hatalarında tekrar deneme sayısı.")
    parser.add_argument("--retry-base-sleep", type=float, default=20.0, help="Retry-After bilgisi yoksa kullanılacak taban bekleme süresi.")
    parser.add_argument(
        "--ignore-reference-policy",
        action="store_true",
        help="Comprehensive sette RAG referansı beklenen testlerde referans puanını nötrler.",
    )
    return parser.parse_args()


def run_scenario(scenario: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    start = time.perf_counter()
    answer = ""
    error = None

    try:
        response = call_handle_chat_with_retry(scenario["question"], args)
        answer = response.get("answer", "")
    except Exception as exc:
        error = str(exc)

    elapsed = time.perf_counter() - start
    eval_scenario = scenario_without_reference_policy(scenario) if args.ignore_reference_policy else scenario
    evaluation = evaluate_answer(eval_scenario, answer, error)
    references = extract_references(answer)

    return {
        "suite": scenario.get("suite", ""),
        "id": scenario["id"],
        "category": scenario["category"],
        "name": scenario.get("name", scenario["category"]),
        "question": scenario["question"],
        "expected": scenario["expected"],
        "why_confusing": scenario.get("why_confusing", ""),
        "intent": scenario.get("intent", ""),
        "sources": scenario.get("sources", []),
        "answer": answer,
        "references": references,
        "error": error,
        "elapsed_seconds": round(elapsed, 2),
        "reference_policy_used": eval_scenario.get("reference_policy", "optional"),
        **evaluation,
    }


def call_handle_chat_with_retry(question: str, args: argparse.Namespace) -> dict[str, str]:
    payload = {
        "mode": "technical",
        "messages": [{"role": "user", "content": question}],
    }
    last_error = None
    for attempt in range(max(0, args.retries) + 1):
        try:
            return handle_chat(payload)
        except Exception as exc:
            last_error = exc
            message = str(exc)
            if not is_retryable_error(message) or attempt >= args.retries:
                raise
            time.sleep(retry_sleep_seconds(message, attempt, args.retry_base_sleep))
    raise last_error or RuntimeError("RAG çağrısı başarısız oldu.")


def is_retryable_error(message: str) -> bool:
    normalized = message.lower()
    return any(token in normalized for token in ("429", "503", "resource_exhausted", "unavailable", "quota", "overloaded"))


def retry_sleep_seconds(detail: str, attempt: int, base_sleep: float) -> float:
    match = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', detail)
    if not match:
        match = re.search(r"retry\s+in\s+(\d+(?:\.\d+)?)", detail, flags=re.IGNORECASE)
    if match:
        return min(float(match.group(1)) + 1.0, 120.0)
    return min(base_sleep * (attempt + 1), 120.0)


def scenario_without_reference_policy(scenario: dict[str, Any]) -> dict[str, Any]:
    clone = dict(scenario)
    clone["reference_policy"] = "optional"
    return clone


def build_summary(results: list[dict[str, Any]], started_at: datetime, args: argparse.Namespace) -> dict[str, Any]:
    scores = [result["score"] for result in results]
    by_category = {}
    by_suite = {}
    for result in results:
        by_category.setdefault(result["category"], []).append(result["score"])
        by_suite.setdefault(result.get("suite", "unknown"), []).append(result["score"])

    return {
        "report_title": "RAG Gemini Vergi Benchmark Raporu",
        "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "suite": args.suite,
        "embedding_model": os.getenv("EMBEDDING_MODEL", ""),
        "embedding_db_slug": os.getenv("EMBEDDING_DB_SLUG", ""),
        "test_method": "Mevcut rag_api.handle_chat akışıyla kriter bazlı otomatik cevap değerlendirmesi",
        "reference_policy": "ignored" if args.ignore_reference_policy else "same_as_original_tests",
        "pass_threshold": PASS_THRESHOLD,
        "total_tests": len(results),
        "passed_count": sum(1 for result in results if result["passed"]),
        "failed_count": sum(1 for result in results if not result["passed"]),
        "average_score": round(statistics.mean(scores), 1) if scores else 0.0,
        "median_score": round(statistics.median(scores), 1) if scores else 0.0,
        "suite_scores": {
            suite: round(statistics.mean(suite_scores), 1)
            for suite, suite_scores in by_suite.items()
        },
        "category_scores": {
            category: round(statistics.mean(category_scores), 1)
            for category, category_scores in by_category.items()
        },
    }


def write_text_report(path: Path, summary: dict[str, Any], results: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as report:
        report.write("=" * 72 + "\n")
        report.write(summary["report_title"].upper() + "\n")
        report.write("=" * 72 + "\n")
        report.write(f"Tarih: {summary['started_at']}\n")
        report.write("Model/API: rag_api.py mevcut akış / Gemini API / seçici RAG\n")
        if summary.get("embedding_model"):
            report.write(f"Embedding modeli: {summary['embedding_model']}\n")
        if summary.get("embedding_db_slug"):
            report.write(f"Embedding DB slug: {summary['embedding_db_slug']}\n")
        report.write(f"Suite: {summary['suite']}\n")
        report.write(f"Yontem: {summary['test_method']}\n")
        report.write(f"Referans politikasi: {summary['reference_policy']}\n")
        report.write(f"Basari esigi: %{summary['pass_threshold']}\n")
        report.write(f"Test sayisi: {summary['total_tests']}\n")
        report.write(f"Basarili/Basarisiz: {summary['passed_count']}/{summary['failed_count']}\n")
        report.write(f"Ortalama dogruluk: %{summary['average_score']}\n")
        report.write(f"Medyan dogruluk: %{summary['median_score']}\n\n")

        report.write("SUITE BAZLI ORTALAMA\n")
        for suite, score in summary["suite_scores"].items():
            report.write(f"- {suite}: %{score}\n")

        report.write("\nKATEGORI BAZLI ORTALAMA\n")
        for category, score in summary["category_scores"].items():
            report.write(f"- {category}: %{score}\n")

        report.write("\nNOT: Bu rapor RAG'li mevcut sistemin skorudur. No-RAG raporuyla aynı suite ve tarih aralığında karşılaştırılmalıdır.\n\n")

        for result in results:
            status = "BASARILI" if result["passed"] else "BASARISIZ"
            report.write("-" * 72 + "\n")
            report.write(f"{result['suite']} | {result['id']} | {result['category']} | {result['name']} | {status} | %{result['score']}\n")
            report.write(f"Soru: {result['question']}\n")
            report.write(f"Beklenen: {result['expected']}\n")
            if result.get("why_confusing"):
                report.write(f"Neden zor: {result['why_confusing']}\n")
            if result.get("intent"):
                report.write(f"Intent: {result['intent']}\n")
            report.write(f"Sure: {result['elapsed_seconds']} sn\n")
            report.write(f"Referans politikasi: {result['reference_policy_used']}\n")
            if result["error"]:
                report.write(f"Hata: {result['error']}\n")
            report.write(f"Eslesen kriterler: {', '.join(result['matched']) or 'Yok'}\n")
            report.write(f"Eksik kriterler: {', '.join(result['missing']) or 'Yok'}\n")
            report.write(f"Yasakli/hatali ifade: {', '.join(result['forbidden_hits']) or 'Yok'}\n")
            report.write("Referanslar:\n")
            if result["references"]:
                for ref in result["references"]:
                    report.write(f"  {ref}\n")
            else:
                report.write("  Yok\n")
            if result.get("sources"):
                report.write("Orijinal soru kaynak adaylari:\n")
                for source in result["sources"]:
                    report.write(f"  {source}\n")
            report.write("\nModel cevabi:\n")
            report.write((result["answer"] or "Cevap yok").strip() + "\n\n")


def write_json_report(path: Path, summary: dict[str, Any], results: list[dict[str, Any]]) -> None:
    payload = {"summary": summary, "results": results}
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
