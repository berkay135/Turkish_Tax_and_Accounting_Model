import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from typing import Any, Optional
import sys

from comprehensive_test import (
    PASS_THRESHOLD,
    TEST_SCENARIOS,
    evaluate_answer,
    extract_references,
    filter_scenarios,
)
from rag_api import (
    RATES_PATH,
    TERMS_PATH,
    build_prompt,
    call_lm_studio,
    format_rates_memory,
    format_terms_memory,
    load_json,
)
from rag_rules import classify_intent


ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "test_outputs" / "base_model"


def main() -> None:
    args = parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    scenarios = filter_scenarios(TEST_SCENARIOS, args.from_id, args.to_id)
    scenarios = scenarios[: args.limit] if args.limit else scenarios

    started_at = datetime.now()
    suffix = started_at.strftime("%Y%m%d_%H%M%S")
    report_path = REPORT_DIR / f"BASE_Model_Test_Raporu_{suffix}.txt"
    json_path = REPORT_DIR / f"BASE_Model_Test_Sonuclari_{suffix}.json"

    print(f"{len(scenarios)} senaryo RAG olmadan test edilecek.")
    print("Not: Bu test ChromaDB kullanmaz; ayni kural promptu ve 2026 hafizasi ile direkt LM Studio'ya gider.")

    results = []
    for index, scenario in enumerate(scenarios, start=1):
        print(f"[{index}/{len(scenarios)}] {scenario['id']} - {scenario['name']}")
        results.append(run_scenario(scenario, ignore_reference_policy=args.ignore_reference_policy))

    summary = build_summary(results, started_at, args.ignore_reference_policy)
    write_text_report(report_path, summary, results)
    write_json_report(json_path, summary, results)

    print(f"\nOrtalama dogruluk: {summary['average_score']:.1f}%")
    print(f"Basarili test: {summary['passed_count']}/{summary['total_tests']}")
    print(f"Rapor: {report_path.relative_to(ROOT)}")
    print(f"JSON sonuc: {json_path.relative_to(ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vergi asistanini RAG kullanmadan base model olarak test eder.")
    parser.add_argument("--limit", type=int, default=0, help="Sadece ilk N testi calistirir.")
    parser.add_argument("--from-id", default="", help="Bu test ID'sinden itibaren calistirir. Ornek: T14")
    parser.add_argument("--to-id", default="", help="Bu test ID'sine kadar calistirir. Ornek: T33")
    parser.add_argument(
        "--ignore-reference-policy",
        action="store_true",
        help="RAG olmadigi icin referans beklenen testlerde referans puanini notrler; icerik karsilastirmasi icin kullan.",
    )
    return parser.parse_args()


def run_scenario(scenario: dict[str, Any], ignore_reference_policy: bool = False) -> dict[str, Any]:
    start = time.perf_counter()
    answer = ""
    error = None

    try:
        answer = call_base_model(scenario["question"])
    except Exception as exc:
        error = str(exc)

    elapsed = time.perf_counter() - start
    eval_scenario = scenario_without_reference_policy(scenario) if ignore_reference_policy else scenario
    evaluation = evaluate_answer(eval_scenario, answer, error)
    references = extract_references(answer)

    return {
        "id": scenario["id"],
        "category": scenario["category"],
        "name": scenario["name"],
        "question": scenario["question"],
        "expected": scenario["expected"],
        "answer": answer,
        "references": references,
        "error": error,
        "elapsed_seconds": round(elapsed, 2),
        "reference_policy_used": "ignored" if ignore_reference_policy else scenario.get("reference_policy", "optional"),
        **evaluation,
    }


def call_base_model(question: str) -> str:
    intent = classify_intent(question)
    if intent == "out_of_scope":
        return (
            "Bu soru vergi, muhasebe veya mevzuat danışmanlığı kapsamım dışında olduğu için bu konuda yardımcı olamam. "
            "Vergiyle ilgili bir faaliyet, gelir, gider, fatura, KDV veya beyan durumu sorarsanız yardımcı olabilirim."
        )

    messages = [{"role": "user", "content": question}]
    prompt = build_prompt(
        query=question,
        messages=messages,
        mode="technical",
        intent=intent,
        rates=format_rates_memory(load_json(RATES_PATH), intent),
        terms=format_terms_memory(load_json(TERMS_PATH)),
        law_context="RAG kullanılmıyor. Kanun ChromaDB bağlamı özellikle boş bırakıldı.",
        source_context="RAG kullanılmıyor. Tebliğ/sirküler/resmi kaynak ChromaDB bağlamı özellikle boş bırakıldı.",
        context="RAG kullanılmıyor. Özelge ChromaDB bağlamı özellikle boş bırakıldı.",
    )
    return call_lm_studio(prompt)


def scenario_without_reference_policy(scenario: dict[str, Any]) -> dict[str, Any]:
    clone = dict(scenario)
    clone["reference_policy"] = "optional"
    return clone


def build_summary(results: list[dict[str, Any]], started_at: datetime, ignore_reference_policy: bool) -> dict[str, Any]:
    scores = [result["score"] for result in results]
    by_category = {}
    for result in results:
        by_category.setdefault(result["category"], []).append(result["score"])

    return {
        "report_title": "Vergi Danismani Base Model Test Raporu",
        "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "test_method": "RAG kapali: ayni kural promptu + 2026 hafizasi + bos ChromaDB baglamlari",
        "reference_policy": "ignored" if ignore_reference_policy else "same_as_rag_test",
        "pass_threshold": PASS_THRESHOLD,
        "total_tests": len(results),
        "passed_count": sum(1 for result in results if result["passed"]),
        "failed_count": sum(1 for result in results if not result["passed"]),
        "average_score": round(statistics.mean(scores), 1) if scores else 0.0,
        "median_score": round(statistics.median(scores), 1) if scores else 0.0,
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
        report.write("Model/API: LM Studio direkt; ChromaDB/RAG kapali\n")
        report.write(f"Yontem: {summary['test_method']}\n")
        report.write(f"Referans politikasi: {summary['reference_policy']}\n")
        report.write(f"Basari esigi: %{summary['pass_threshold']}\n")
        report.write(f"Test sayisi: {summary['total_tests']}\n")
        report.write(f"Basarili/Basarisiz: {summary['passed_count']}/{summary['failed_count']}\n")
        report.write(f"Ortalama dogruluk: %{summary['average_score']}\n")
        report.write(f"Medyan dogruluk: %{summary['median_score']}\n\n")

        report.write("KATEGORI BAZLI ORTALAMA\n")
        for category, score in summary["category_scores"].items():
            report.write(f"- {category}: %{score}\n")

        report.write("\nNOT: Bu rapor RAG katkisini karsilastirmak icin uretilmistir; hukuki nihai dogruluk icin manuel inceleme gerekir.\n\n")

        for result in results:
            status = "BASARILI" if result["passed"] else "BASARISIZ"
            report.write("-" * 72 + "\n")
            report.write(f"{result['id']} | {result['category']} | {result['name']} | {status} | %{result['score']}\n")
            report.write(f"Soru: {result['question']}\n")
            report.write(f"Beklenen: {result['expected']}\n")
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
            report.write("\nModel cevabi:\n")
            report.write((result["answer"] or "Cevap yok").strip() + "\n\n")


def write_json_report(path: Path, summary: dict[str, Any], results: list[dict[str, Any]]) -> None:
    payload = {"summary": summary, "results": results}
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
