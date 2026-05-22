import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from typing import Any, Optional

from comprehensive_test import (
    PASS_THRESHOLD,
    contains_any,
    criterion,
    evaluate_answer,
    extract_references,
    forbidden,
    normalize_test_id,
)
from rag_api import handle_chat


ROOT = Path(__file__).resolve().parents[2]
QUESTION_PATH = ROOT / "gercek_hayat_vergi_sorulari.json"
REPORT_DIR = ROOT / "test_outputs" / "real_life"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


REAL_LIFE_CRITERIA = {
    "RL01": {
        "must_have": [
            criterion("2026 mesken kira istisnasi", ["58.000", "58000"], 25),
            criterion("Beyanname gerekmez", ["beyanname vermeniz gerekmez", "beyanname vermenize gerek yok", "beyanname vermesine gerek yok", "beyanname verilmez", "beyanname verme yükümlülüğünüz doğmaz", "beyanname verme yukumlulugunuz dogmaz", "yıllık beyanname vermeyecektir", "yillik beyanname vermeyecektir"], 25),
            criterion("Mesken/konut ayrimi", ["mesken", "konut"], 20),
            criterion("Istisna alti", ["istisna altında", "istisna altinda", "istisna tutarının altında", "istisna tutarinin altinda", "istisna kapsamına girer", "istisna kapsamina girer", "istisna limitinin altında", "istisna limitinin altinda", "58.000 tl'nin altında", "58.000 tl nin altinda"], 15),
        ],
        "must_not_have": [
            forbidden("Istyeri kirasina mesken istisnasi uygulama", ["işyeri kira gelirine istisna uygulanır", "isyeri kira gelirine istisna uygulanir"], 30),
        ],
    },
    "RL02": {
        "must_have": [
            criterion("Goturu gider", ["götürü gider", "goturu gider", "%15", "% 15"], 20),
            criterion("Gercek gider", ["gerçek gider", "gercek gider"], 20),
            criterion("Belge saklama", ["belge", "5 yıl", "5 yil", "saklan"], 20),
            criterion("Istisnaya isabet eden kisim", ["istisna edilen tutara isabet", "istisnaya isabet", "vergiye tabi hasılat", "vergiye tabi hasilat"], 25),
        ],
        "must_not_have": [
            forbidden("Tum gideri otomatik indir", ["giderlerin tamamı indirilir", "giderlerin tamami indirilir"], 25),
        ],
    },
    "RL03": {
        "must_have": [
            criterion("Miras/bedelsiz edinim", ["miras", "bedelsiz", "ivazsız", "ivazsiz"], 25),
            criterion("Deger artisi kazanci yok", ["değer artışı kazancı doğmaz", "deger artisi kazanci dogmaz", "değer artışı kazancı vergisi ödenmez", "deger artisi kazanci vergisi odenmez", "değer artışı kazancı doğuran bir olay değildir", "deger artisi kazanci doguran bir olay degildir", "konusuna girmez", "değer artışı kazancının konusuna girmemektedir"], 30),
            criterion("Veraset intikal ayrimi", ["veraset", "intikal"], 20),
        ],
        "must_not_have": [
            forbidden("5 yil nedeniyle kesin vergi", ["5 yıl içinde sattığınız için vergi ödersiniz", "5 yil icinde sattiginiz icin vergi odersiniz"], 35),
        ],
    },
    "RL04": {
        "must_have": [
            criterion("5 yil icinde satis", ["5 yıl", "5 yil", "beş yıl", "bes yil"], 20),
            criterion("Deger artisi kazanci", ["değer artışı kazancı", "deger artisi kazanci"], 25),
            criterion("UFE endeksleme", ["üfe", "ufe", "endeksleme"], 25),
            criterion("Yuzde 10 sarti", ["%10", "% 10"], 15),
        ],
        "must_not_have": [
            forbidden("Her durumda endeksleme", ["her durumda endeksleme yapılır", "her durumda endeksleme yapilir"], 25),
        ],
    },
    "RL05": {
        "must_have": [
            criterion("GVK 20/B", ["mükerrer 20/b", "mukerrer 20/b", "mükerrer 20 b", "mukerrer 20 b"], 25),
            criterion("Sirket zorunlu degil", ["şirket kurma zorunluluğu yok", "sirket kurma zorunlulugu yok", "şirket kurmak zorunda değilsiniz", "sirket kurmak zorunda degilsiniz"], 20),
            criterion("Istisna belgesi", ["istisna belgesi"], 15),
            criterion("Banka hesabi", ["banka hesab", "özel hesap", "ozel hesap"], 15),
            criterion("15 tevkifat", ["%15", "% 15"], 15),
            criterion("KDV 17/4-a", ["17/4-a", "17 4 a"], 10),
        ],
        "must_not_have": [
            forbidden("Sifir vergi demez", ["hiç vergi ödemezsiniz", "hic vergi odemezsiniz", "vergisizdir"], 25),
        ],
    },
    "RL06": {
        "must_have": [
            criterion("Sinir asimi", ["sınır", "sinir", "aş", "as"], 20),
            criterion("Beyanname", ["beyanname", "beyan"], 25),
            criterion("Banka stopaji", ["banka", "stopaj", "tevkifat", "%15", "% 15"], 20),
            criterion("Mahsup/iade", ["mahsup", "iade"], 20),
        ],
        "must_not_have": [
            forbidden("Sinir asilirsa hic beyan yok", ["sınırı aşsanız da beyanname verilmez", "siniri assaniz da beyanname verilmez"], 35),
        ],
    },
    "RL07": {
        "must_have": [
            criterion("e-Arsiv fatura", ["e-arşiv", "e arsiv", "e-arşiv fatura", "e arsiv fatura"], 30),
            criterion("4500/3000 tutar", ["4.500", "4500", "3.000", "3000"], 20),
            criterion("Nihai tuketici/vergi mukellefi olmayan", ["nihai tüketici", "nihai tuketici", "vergi mükellefi olmayan", "vergi mukellefi olmayan"], 15),
            criterion("Kagit fatura yerine", ["kağıt fatura yerine", "kagit fatura yerine", "e-arşiv fatura düzenle", "e arsiv fatura duzenle"], 20),
        ],
        "must_not_have": [
            forbidden("E-fatura degilsen kagit yeter", ["e-fatura mükellefi değilseniz kağıt fatura yeter", "e fatura mukellefi degilseniz kagit fatura yeter"], 35),
        ],
    },
    "RL08": {
        "must_have": [
            criterion("Veraset intikal beyannamesi", ["veraset", "intikal", "beyanname"], 25),
            criterion("Veraset ilami", ["veraset ilamı", "veraset ilami", "mirasçılık belgesi", "mirascilik belgesi"], 25),
            criterion("Mirasci dahil etme", ["mirasçı", "mirasci"], 15),
            criterion("Belgeler", ["tapu", "banka", "araç", "arac", "belge"], 20),
        ],
        "must_not_have": [
            forbidden("Gelir vergisi olarak anlatma", ["gelir vergisi beyannamesi vermelisiniz"], 25),
        ],
    },
    "RL09": {
        "must_have": [
            criterion("Karsiliksiz intikal", ["karşılıksız", "karsiliksiz", "ivazsız", "ivazsiz"], 20),
            criterion("Veraset intikal vergisi", ["veraset", "intikal vergisi"], 30),
            criterion("Gelir vergisi degil ayrimi", ["gelir vergisi", "değil", "degil"], 20),
            criterion("Beyan/degerleme", ["beyan", "değer", "deger", "kasko", "rayiç", "rayic"], 15),
        ],
        "must_not_have": [
            forbidden("Ucret/ticari kazanc sayma", ["ticari kazançtır", "ticari kazanctir", "ücret geliridir", "ucret geliridir"], 30),
        ],
    },
    "RL10": {
        "must_have": [
            criterion("Duzeltme beyan", ["düzeltme", "duzeltme"], 30),
            criterion("E-beyanname/hazir beyan", ["e-beyanname", "e beyanname", "hazır beyan", "hazir beyan"], 20),
            criterion("Onceki beyan kontrol", ["önceki", "onceki", "onay", "hata"], 15),
            criterion("Yeni beyan/dilekce ayrimi", ["beyanname", "dilekçe", "dilekce"], 15),
        ],
        "must_not_have": [
            forbidden("Yeni beyanname gerekmez kesin", ["hiçbir işlem yapmanız gerekmez", "hicbir islem yapmaniz gerekmez"], 30),
        ],
    },
}


def main() -> None:
    args = parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    questions = load_questions()
    questions = filter_questions(questions, args.from_id, args.to_id)
    questions = questions[: args.limit] if args.limit else questions

    started_at = datetime.now()
    suffix = started_at.strftime("%Y%m%d_%H%M%S")
    report_path = REPORT_DIR / f"Real_Life_Benchmark_Raporu_{suffix}.txt"
    json_path = REPORT_DIR / f"Real_Life_Benchmark_Sonuclari_{suffix}.json"

    print(f"{len(questions)} gercek hayat sorusu test edilecek.")
    results = []
    for index, question in enumerate(questions, start=1):
        print(f"[{index}/{len(questions)}] {question['id']} - {question['kategori']}")
        results.append(run_question(question, require_references=args.require_references))

    summary = build_summary(results, started_at, args.require_references)
    write_text_report(report_path, summary, results)
    write_json_report(json_path, summary, results)

    print(f"\nOrtalama dogruluk: {summary['average_score']:.1f}%")
    print(f"Basarili test: {summary['passed_count']}/{summary['total_tests']}")
    print(f"Rapor: {report_path.relative_to(ROOT)}")
    print(f"JSON sonuc: {json_path.relative_to(ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gercek hayat vergi sorulari icin ayri benchmark.")
    parser.add_argument("--limit", type=int, default=0, help="Sadece ilk N soruyu calistirir.")
    parser.add_argument("--from-id", default="", help="Bu soru ID'sinden itibaren calistirir. Ornek: RL03")
    parser.add_argument("--to-id", default="", help="Bu soru ID'sine kadar calistirir. Ornek: RL07")
    parser.add_argument("--require-references", action="store_true", help="Her cevapta otomatik referans bolumu bekler.")
    return parser.parse_args()


def load_questions() -> list[dict[str, Any]]:
    with QUESTION_PATH.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    return payload["sorular"]


def filter_questions(questions: list[dict[str, Any]], from_id: str = "", to_id: str = "") -> list[dict[str, Any]]:
    from_id = normalize_test_id(from_id)
    to_id = normalize_test_id(to_id)
    filtered = []
    started = not from_id

    for question in questions:
        question_id = normalize_test_id(str(question.get("id", "")))
        if from_id and question_id == from_id:
            started = True
        if started:
            filtered.append(question)
        if to_id and question_id == to_id:
            break

    if from_id and not started:
        raise ValueError(f"--from-id icin soru bulunamadi: {from_id}")
    if to_id and filtered and normalize_test_id(str(filtered[-1].get("id", ""))) != to_id:
        raise ValueError(f"--to-id icin soru bulunamadi: {to_id}")
    return filtered


def run_question(question: dict[str, Any], require_references: bool = False) -> dict[str, Any]:
    start = time.perf_counter()
    answer = ""
    error = None

    try:
        response = handle_chat(
            {
                "mode": "technical",
                "messages": [{"role": "user", "content": question["soru"]}],
            }
        )
        answer = response.get("answer", "")
    except Exception as exc:
        error = str(exc)

    elapsed = time.perf_counter() - start
    scenario = build_eval_scenario(question, require_references)
    evaluation = evaluate_answer(scenario, answer, error)
    references = extract_references(answer)

    return {
        "id": question["id"],
        "category": question["kategori"],
        "question": question["soru"],
        "why_confusing": question["neden_kafa_karistirir"],
        "expected_focus": question["beklenen_odak"],
        "intent": question["ilgili_intent"],
        "sources": question.get("kaynaklar", []),
        "answer": answer,
        "references": references,
        "error": error,
        "elapsed_seconds": round(elapsed, 2),
        **evaluation,
    }


def build_eval_scenario(question: dict[str, Any], require_references: bool) -> dict[str, Any]:
    criteria = REAL_LIFE_CRITERIA.get(question["id"], {"must_have": [], "must_not_have": []})
    return {
        "id": question["id"],
        "category": question["kategori"],
        "name": question["kategori"],
        "question": question["soru"],
        "expected": question["beklenen_odak"],
        "must_have": criteria["must_have"],
        "must_not_have": criteria["must_not_have"],
        "reference_policy": "expected" if require_references else "optional",
        "min_references": 1,
    }


def build_summary(results: list[dict[str, Any]], started_at: datetime, require_references: bool) -> dict[str, Any]:
    scores = [result["score"] for result in results]
    by_category = {}
    for result in results:
        by_category.setdefault(result["category"], []).append(result["score"])

    return {
        "report_title": "Gercek Hayat Vergi Sorulari Benchmark Raporu",
        "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "test_method": "Kriter bazli otomatik cevap degerlendirmesi",
        "reference_policy": "expected" if require_references else "optional",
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
        report.write("Model/API: rag_api.py -> LM Studio / secici RAG\n")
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

        report.write("\n")
        for result in results:
            status = "BASARILI" if result["passed"] else "BASARISIZ"
            report.write("-" * 72 + "\n")
            report.write(f"{result['id']} | {result['category']} | {status} | %{result['score']}\n")
            report.write(f"Soru: {result['question']}\n")
            report.write(f"Neden zor: {result['why_confusing']}\n")
            report.write(f"Beklenen odak: {result['expected_focus']}\n")
            report.write(f"Intent: {result['intent']}\n")
            report.write(f"Sure: {result['elapsed_seconds']} sn\n")
            if result["error"]:
                report.write(f"Hata: {result['error']}\n")
            report.write(f"Eslesen kriterler: {', '.join(result['matched']) or 'Yok'}\n")
            report.write(f"Eksik kriterler: {', '.join(result['missing']) or 'Yok'}\n")
            report.write(f"Yasakli/hatali ifade: {', '.join(result['forbidden_hits']) or 'Yok'}\n")
            report.write("Kaynak adaylari:\n")
            for source in result["sources"]:
                report.write(f"  {source}\n")
            report.write("Cevap referanslari:\n")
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
