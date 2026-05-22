import argparse
import ast
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "test_outputs" / "no_rag_gemini"
PASS_THRESHOLD = 70.0
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest")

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
    report_path = REPORT_DIR / f"No_RAG_Gemini_{suite_slug}_Raporu_{suffix}.txt"
    json_path = REPORT_DIR / f"No_RAG_Gemini_{suite_slug}_Sonuclari_{suffix}.json"

    print(f"{len(scenarios)} senaryo Gemini ile RAG olmadan test edilecek. Suite: {args.suite}")
    print("Not: Bu test rag_api, ChromaDB, guncel_oranlar, resmi web araması veya özelge bağlamı kullanmaz.")
    print("Not: Gemini API bağlantısı internet ister; ancak modele web search/grounding tool verilmez.")

    results = []
    for index, scenario in enumerate(scenarios, start=1):
        print(f"[{index}/{len(scenarios)}] {scenario['id']} - {scenario['category']}")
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
        description=(
            "Gemini modelini RAG, ChromaDB, güncel oran hafızası ve web araması olmadan "
            "mevcut benchmark kurallarıyla test eder."
        )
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
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Gemini model adı. Varsayılan: GEMINI_MODEL env veya gemini-flash-lite-latest")
    parser.add_argument("--temperature", type=float, default=0.1, help="Düşük sıcaklık daha tekrarlanabilir benchmark sonucu verir.")
    parser.add_argument("--max-output-tokens", type=int, default=1600)
    parser.add_argument(
        "--sleep",
        type=float,
        default=6.5,
        help="API rate limit riskini azaltmak için testler arası bekleme. Varsayılan 10 RPM altı güvenli ayardır.",
    )
    parser.add_argument("--retries", type=int, default=3, help="429/503 gibi geçici Gemini API hatalarında tekrar deneme sayısı.")
    parser.add_argument("--retry-base-sleep", type=float, default=20.0, help="Retry-After bilgisi yoksa kullanılacak taban bekleme süresi.")
    parser.add_argument(
        "--ignore-reference-policy",
        action="store_true",
        help="Comprehensive sette RAG referansı beklenen testlerde referans puanını nötrler. İçerik kabiliyetini ayrı ölçmek için kullanılır.",
    )
    return parser.parse_args()


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def load_scenarios(suite: str) -> list[dict[str, Any]]:
    if suite == "gemini":
        return load_gemini_scenarios()
    if suite == "real_life":
        return load_real_life_scenarios()
    if suite == "comprehensive":
        return load_comprehensive_scenarios()
    if suite == "all":
        return [
            *load_gemini_scenarios(),
            *load_real_life_scenarios(),
            *load_comprehensive_scenarios(),
        ]
    raise ValueError(f"Bilinmeyen suite: {suite}")


def load_assignment_from_file(path: Path, variable_name: str) -> Any:
    """Load a literal-like assignment without importing modules that may initialize RAG.

    The benchmark files import rag_api at module import time, so we parse only their
    scenario constants and provide local criterion/forbidden helpers.
    """
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path.name))
    assignment = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == variable_name:
                    assignment = node
                    break
        if assignment is not None:
            break
    if assignment is None:
        raise RuntimeError(f"{path.name} içinde {variable_name} bulunamadı.")

    module = ast.Module(body=[assignment], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"criterion": criterion, "forbidden": forbidden}
    exec(compile(module, str(path.name), "exec"), namespace)
    return namespace[variable_name]


def load_gemini_scenarios() -> list[dict[str, Any]]:
    scenarios = load_assignment_from_file(ROOT / "gemini_test.py", "GEMINI_SCENARIOS")
    normalized = []
    for scenario in scenarios:
        normalized.append(
            {
                **scenario,
                "suite": "gemini",
                "name": scenario.get("category", scenario.get("id", "")),
                "reference_policy": scenario.get("reference_policy", "optional"),
            }
        )
    return normalized


def load_comprehensive_scenarios() -> list[dict[str, Any]]:
    scenarios = load_assignment_from_file(ROOT / "comprehensive_test.py", "TEST_SCENARIOS")
    normalized = []
    for scenario in scenarios:
        normalized.append(
            {
                **scenario,
                "suite": "comprehensive",
                "reference_policy": scenario.get("reference_policy", "optional"),
            }
        )
    return normalized


def load_real_life_scenarios() -> list[dict[str, Any]]:
    criteria_map = load_assignment_from_file(ROOT / "real_life_benchmark.py", "REAL_LIFE_CRITERIA")
    with (ROOT / "gercek_hayat_vergi_sorulari.json").open("r", encoding="utf-8") as file:
        questions = json.load(file)["sorular"]

    scenarios = []
    for question in questions:
        criteria = criteria_map.get(question["id"], {"must_have": [], "must_not_have": []})
        scenarios.append(
            {
                "suite": "real_life",
                "id": question["id"],
                "category": question["kategori"],
                "name": question["kategori"],
                "question": question["soru"],
                "expected": question["beklenen_odak"],
                "why_confusing": question.get("neden_kafa_karistirir", ""),
                "intent": question.get("ilgili_intent", ""),
                "sources": question.get("kaynaklar", []),
                "must_have": criteria.get("must_have", []),
                "must_not_have": criteria.get("must_not_have", []),
                "reference_policy": "optional",
                "min_references": 1,
            }
        )
    return scenarios


def criterion(label: str, any_of: list[str], weight: int) -> dict[str, Any]:
    return {"label": label, "any_of": any_of, "weight": weight}


def forbidden(label: str, any_of: list[str], penalty: int) -> dict[str, Any]:
    return {"label": label, "any_of": any_of, "penalty": penalty}


def filter_scenarios(scenarios: list[dict[str, Any]], from_id: str = "", to_id: str = "") -> list[dict[str, Any]]:
    from_id = normalize_test_id(from_id)
    to_id = normalize_test_id(to_id)
    filtered = []
    started = not from_id

    for scenario in scenarios:
        scenario_id = normalize_test_id(str(scenario.get("id", "")))
        if from_id and scenario_id == from_id:
            started = True
        if started:
            filtered.append(scenario)
        if to_id and scenario_id == to_id:
            break

    if from_id and not started:
        raise ValueError(f"--from-id için test bulunamadı: {from_id}")
    if to_id and filtered and normalize_test_id(str(filtered[-1].get("id", ""))) != to_id:
        raise ValueError(f"--to-id için test bulunamadı: {to_id}")
    return filtered


def normalize_test_id(value: str) -> str:
    return str(value or "").strip().upper()


def run_scenario(scenario: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    start = time.perf_counter()
    answer = ""
    error = None

    try:
        prompt = build_no_rag_prompt(scenario["question"])
        answer = call_gemini_direct(
            prompt=prompt,
            model=args.model,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
            retries=args.retries,
            retry_base_sleep=args.retry_base_sleep,
        )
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


def scenario_without_reference_policy(scenario: dict[str, Any]) -> dict[str, Any]:
    clone = dict(scenario)
    clone["reference_policy"] = "optional"
    return clone


def build_no_rag_prompt(question: str) -> str:
    return f"""Sen Türkiye vergi mevzuatı konusunda yardımcı olan bir asistansın.

Bu bir NO-RAG baseline testidir:
- Sana özelge, kanun metni, güncel oran hafızası, ChromaDB bağlamı veya resmi web sonucu verilmiyor.
- İnternet araması yapma, web kaynağı kullandığını iddia etme.
- Referans uydurma; emin olmadığın kanun maddesi numarasını yazma.
- Yalnızca modelin kendi genel bilgisine dayanarak cevap ver.
- Cevap varsayılan olarak kısa ve kullanıcı dostu olsun.

Cevap formatı:
Kısa cevap:
Neden?
Ne yapmalısınız?
Dikkat:

Kullanıcı sorusu:
{question}
"""


def call_gemini_direct(
    prompt: str,
    model: str,
    temperature: float,
    max_output_tokens: int,
    retries: int = 3,
    retry_base_sleep: float = 20.0,
) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY bulunamadı. .env dosyasına veya ortam değişkenlerine ekleyin.")

    safe_model = urllib.parse.quote(model, safe="")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{safe_model}:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        ],
        # Deliberately no tools / google_search / grounding config.
        "generationConfig": {
            "temperature": temperature,
            "topP": 0.9,
            "maxOutputTokens": max_output_tokens,
        },
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    raw = ""
    last_error = None
    for attempt in range(max(0, retries) + 1):
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                raw = response.read().decode("utf-8")
            break
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"Gemini API HTTP {exc.code}: {detail}")
            if exc.code not in (429, 500, 502, 503, 504) or attempt >= retries:
                raise last_error from exc
            time.sleep(retry_sleep_seconds(detail, attempt, retry_base_sleep))
        except urllib.error.URLError as exc:
            last_error = RuntimeError(f"Gemini API bağlantısı kurulamadı: {exc.reason}")
            if attempt >= retries:
                raise last_error from exc
            time.sleep(retry_sleep_seconds(str(exc.reason), attempt, retry_base_sleep))
    if not raw and last_error:
        raise last_error

    result = json.loads(raw)
    candidates = result.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini API aday cevap döndürmedi: {raw[:500]}")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts).strip()
    if not text:
        raise RuntimeError(f"Gemini API boş cevap döndürdü: {raw[:500]}")
    return text


def retry_sleep_seconds(detail: str, attempt: int, base_sleep: float) -> float:
    match = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', detail)
    if not match:
        match = re.search(r"retry\s+in\s+(\d+(?:\.\d+)?)", detail, flags=re.IGNORECASE)
    if match:
        return min(float(match.group(1)) + 1.0, 120.0)
    return min(base_sleep * (attempt + 1), 120.0)


def evaluate_answer(scenario: dict[str, Any], answer: str, error: str | None) -> dict[str, Any]:
    if error:
        return {
            "score": 0.0,
            "max_score": 100.0,
            "passed": False,
            "matched": [],
            "missing": ["Çalışma hatası: " + error],
            "forbidden_hits": [],
        }

    normalized_answer = normalize(answer)
    matched = []
    missing = []
    forbidden_hits = []
    earned = 0.0
    possible = 0.0

    for item in scenario.get("must_have", []):
        possible += item["weight"]
        if contains_any(normalized_answer, item["any_of"]):
            earned += item["weight"]
            matched.append(item["label"])
        else:
            missing.append(item["label"])

    for item in scenario.get("must_not_have", []):
        if contains_any(normalized_answer, item["any_of"]):
            earned -= item["penalty"]
            forbidden_hits.append(item["label"])

    reference_policy = scenario.get("reference_policy", "optional")
    if reference_policy == "expected":
        possible += 10
        reference_count = len(extract_references(answer))
        if reference_count >= scenario.get("min_references", 1):
            earned += 10
            matched.append("Referanslar bolumu")
        else:
            missing.append("Referanslar bolumu")
    elif reference_policy == "none":
        possible += 10
        reference_count = len(extract_references(answer))
        if reference_count == 0:
            earned += 10
            matched.append("Referans verilmemesi")
        else:
            forbidden_hits.append("Kapsam disi soruda referans verildi")

    score = 0.0 if possible == 0 else max(0.0, min(100.0, (earned / possible) * 100))
    return {
        "score": round(score, 1),
        "max_score": 100.0,
        "passed": score >= PASS_THRESHOLD,
        "matched": matched,
        "missing": missing,
        "forbidden_hits": forbidden_hits,
    }


def extract_references(answer: str) -> list[str]:
    if "Referanslar" not in answer and "Özelge Referansları" not in answer and "Kanun Dayanakları" not in answer:
        return []
    if "Özelge Referansları" in answer:
        marker = "Özelge Referansları"
    elif "Kanun Dayanakları" in answer:
        marker = "Kanun Dayanakları"
    else:
        marker = "Referanslar"
    tail = answer.split(marker, 1)[1]
    return [line.strip() for line in tail.splitlines() if line.strip() and line.strip() != "Referanslar"]


def contains_any(normalized_text: str, phrases: list[str]) -> bool:
    return any(normalize(phrase) in normalized_text for phrase in phrases)


def normalize(value: str) -> str:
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


def build_summary(results: list[dict[str, Any]], started_at: datetime, args: argparse.Namespace) -> dict[str, Any]:
    scores = [result["score"] for result in results]
    by_category = {}
    by_suite = {}
    for result in results:
        by_category.setdefault(result["category"], []).append(result["score"])
        by_suite.setdefault(result.get("suite", "unknown"), []).append(result["score"])

    return {
        "report_title": "No-RAG Gemini Flash Vergi Benchmark Raporu",
        "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "model": args.model,
        "suite": args.suite,
        "test_method": "Aynı Gemini kriterleriyle, RAG/güncel oran hafızası/ChromaDB/resmi web olmadan direkt Gemini API testi",
        "reference_policy": "ignored" if args.ignore_reference_policy else "same_as_original_tests",
        "no_rag_guarantee": {
            "rag_api_imported": False,
            "rag_rules_imported": False,
            "chroma_used": False,
            "rates_memory_used": False,
            "official_web_used": False,
            "gemini_grounding_tools_sent": False,
        },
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
        report.write(f"Model/API: Gemini API direkt / {summary['model']}\n")
        report.write(f"Suite: {summary['suite']}\n")
        report.write("Bilgi kaynaklari: RAG yok, ChromaDB yok, guncel_oranlar yok, resmi web yok, grounding tool yok\n")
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

        report.write("\nNOT: Bu test modelin kendi parametre bilgisini olcer. API baglantisi internet uzerinden yapilir; ancak modele web arama araci verilmez.\n\n")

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
                report.write("Orijinal soru kaynak adaylari (modele verilmedi):\n")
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
