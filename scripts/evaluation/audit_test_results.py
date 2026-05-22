import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "test_outputs" / "audit"


def main() -> None:
    args = parse_args()
    result_paths = [Path(path) for path in args.files] if args.files else find_latest_result_files()
    audits = [audit_file(path) for path in result_paths]

    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
    markdown_path = DEFAULT_OUTPUT_DIR / f"Audit_Raporu_{suffix}.md"
    json_path = DEFAULT_OUTPUT_DIR / f"Audit_Sonuclari_{suffix}.json"

    write_markdown(markdown_path, audits)
    write_json(json_path, audits)

    print(f"Audit raporu: {markdown_path.relative_to(ROOT)}")
    print(f"Audit JSON: {json_path.relative_to(ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark JSON sonuçları için risk odaklı audit raporu üretir.")
    parser.add_argument("files", nargs="*", help="İsteğe bağlı belirli sonuç JSON dosyaları.")
    return parser.parse_args()


def find_latest_result_files() -> list[Path]:
    suites = {
        "gemini": "Gemini_Test_Sonuclari_*.json",
        "real_life": "Real_Life_Benchmark_Sonuclari_*.json",
        "comprehensive": "RAG_Test_Sonuclari_*.json",
    }
    paths: list[Path] = []
    for suite, pattern in suites.items():
        folder = ROOT / "test_outputs" / suite
        candidates = sorted(folder.glob(pattern), key=lambda path: path.stat().st_mtime, reverse=True)
        if candidates:
            paths.append(candidates[0])
    return paths


def audit_file(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("results", [])
    findings = [audit_result(item) for item in results]
    flagged = [item for item in findings if item["risk"] != "low" or item["flags"]]
    return {
        "file": str(path.relative_to(ROOT)),
        "summary": payload.get("summary", {}),
        "total_results": len(results),
        "flagged_count": len(flagged),
        "findings": findings,
    }


def audit_result(item: dict[str, Any]) -> dict[str, Any]:
    question = normalize(item.get("question", ""))
    answer = normalize(item.get("answer", ""))
    score = float(item.get("score") or 0)
    flags: list[str] = []

    if not item.get("passed", False):
        flags.append("failed_automatic_score")
    if score < 80:
        flags.append("low_or_borderline_score")
    if item.get("forbidden_hits"):
        flags.append("forbidden_hit")
    if not item.get("references") and needs_reference(question, answer):
        flags.append("reference_gap")

    flags.extend(domain_risk_flags(question, answer))
    risk = classify_risk(score, flags)

    return {
        "id": item.get("id"),
        "category": item.get("category"),
        "name": item.get("name"),
        "score": score,
        "passed": bool(item.get("passed")),
        "risk": risk,
        "flags": sorted(set(flags)),
        "missing": item.get("missing", []),
        "question": item.get("question", ""),
    }


def domain_risk_flags(question: str, answer: str) -> list[str]:
    flags: list[str] = []
    if "asgari" in question and "asgari" not in answer:
        flags.append("intent_mismatch_minimum_wage")
    if "mtv" in question and "mtv" not in answer and "motorlu tasit" not in answer and "motorlu taşıt" not in answer:
        flags.append("intent_mismatch_mtv")
    if ("ikinci isveren" in question or "ikinci işveren" in question or "iki isveren" in question or "iki işveren" in question) and "400.000" not in answer and "400000" not in answer:
        flags.append("missing_multi_employer_wage_limit")
    if ("sahis sirket" in question or "şahıs şirket" in question) and ("kurumlar vergisi odenir" in answer or "kurumlar vergisi ödenir" in answer):
        flags.append("wrong_entity_tax_regime")
    if "binek otomobil" in question and "kdv" in question and "indirim konusu yapabilirsiniz" in answer:
        flags.append("passenger_car_vat_overbroad_exception")
    if "tevkifat" in question and "kdv" in question and "fatura kesmediği" in answer:
        flags.append("vat_withholding_conceptual_risk")
    if (
        "gercek gider" in question
        and "kiraya verd" in question
        and "home-office" in answer
        and "home-office gideri degildir" not in answer
        and "home-office gideri değildir" not in answer
        and "%50 yaklasimi burada uygulanmaz" not in answer
        and "%50 yaklaşımı burada uygulanmaz" not in answer
    ):
        flags.append("rental_expense_confused_with_home_office")
    if (
        any(term in question for term in ("yurt dis", "yurtdis", "turkiye dis", "remote", "almanya", "abd", "amerika"))
        and any(term in question for term in ("sirket", "firma", "isveren", "calis", "maas", "ucret"))
        and any(term in answer for term in ("mukerrer 20/b", "mükerrer 20/b", "menkul sermaye", "temettu", "temettü", "divid"))
    ):
        flags.append("foreign_employer_wrong_regime")
    return flags


def needs_reference(question: str, answer: str) -> bool:
    legal_terms = ("kanun", "madde", "teblig", "tebliğ", "kdv", "mtv", "otv", "ötv", "harc", "harç")
    return any(term in question or term in answer for term in legal_terms)


def classify_risk(score: float, flags: list[str]) -> str:
    high_risk_flags = {
        "failed_automatic_score",
        "forbidden_hit",
        "intent_mismatch_minimum_wage",
        "intent_mismatch_mtv",
        "wrong_entity_tax_regime",
        "passenger_car_vat_overbroad_exception",
        "vat_withholding_conceptual_risk",
        "rental_expense_confused_with_home_office",
        "foreign_employer_wrong_regime",
    }
    if any(flag in high_risk_flags for flag in flags):
        return "high"
    material_flags = [flag for flag in flags if flag != "reference_gap"]
    if score < 80 or material_flags:
        return "medium"
    return "low"


def write_markdown(path: Path, audits: list[dict[str, Any]]) -> None:
    lines = ["# Vergi Asistanı Audit Raporu", ""]
    for audit in audits:
        summary = audit["summary"]
        lines.extend(
            [
                f"## {audit['file']}",
                "",
                f"- Ortalama skor: {summary.get('average_score', 'n/a')}",
                f"- Başarılı: {summary.get('passed_count', 'n/a')}/{summary.get('total_tests', audit['total_results'])}",
                f"- Audit bayraklı sonuç: {audit['flagged_count']}/{audit['total_results']}",
                "",
            ]
        )
        for finding in audit["findings"]:
            if finding["risk"] == "low" and not finding["flags"]:
                continue
            label = finding.get("name") or finding.get("category") or ""
            lines.extend(
                [
                    f"### {finding['id']} - {label}",
                    "",
                    f"- Skor: {finding['score']}",
                    f"- Risk: {finding['risk']}",
                    f"- Bayraklar: {', '.join(finding['flags']) if finding['flags'] else 'Yok'}",
                    f"- Eksik kriterler: {', '.join(finding['missing']) if finding['missing'] else 'Yok'}",
                    f"- Soru: {finding['question']}",
                    "",
                ]
            )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_json(path: Path, audits: list[dict[str, Any]]) -> None:
    path.write_text(json.dumps({"audits": audits}, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize(text: str) -> str:
    return (
        text.lower()
        .replace("ı", "i")
        .replace("İ", "i")
        .replace("ğ", "g")
        .replace("Ğ", "g")
        .replace("ü", "u")
        .replace("Ü", "u")
        .replace("ş", "s")
        .replace("Ş", "s")
        .replace("ö", "o")
        .replace("Ö", "o")
        .replace("ç", "c")
        .replace("Ç", "c")
    )


if __name__ == "__main__":
    main()
