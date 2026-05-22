import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
NO_RAG_DIR = ROOT / "test_outputs" / "no_rag_gemini"
RAG_DIR = ROOT / "test_outputs" / "rag_gemini"
OUT_DIR = ROOT / "test_outputs" / "comparison"
VENV_PYTHON = ROOT / "venv" / "Scripts" / "python.exe"
NO_RAG_TEST = ROOT / "scripts" / "evaluation" / "gemini_no_rag_test.py"
RAG_TEST = ROOT / "scripts" / "evaluation" / "gemini_rag_test.py"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    started_at = datetime.now()
    print("Ablation karsilastirmasi basliyor.")
    print(f"Suite: {args.suite}")
    print("Kosullar: no-RAG Gemini vs mevcut RAG Gemini")

    no_rag_json = None
    rag_json = None

    if args.which in {"both", "no_rag"}:
        no_rag_json = run_child(
            "no_rag",
            [sys.executable, str(NO_RAG_TEST), *common_args(args)],
            NO_RAG_DIR,
            "No_RAG_Gemini_*_Sonuclari_*.json",
        )

    if args.which in {"both", "rag"}:
        python_for_rag = VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable)
        rag_json = run_child(
            "rag",
            [str(python_for_rag), str(RAG_TEST), *common_args(args, include_model=False)],
            RAG_DIR,
            "RAG_Gemini_*_Sonuclari_*.json",
        )

    comparison = build_comparison(no_rag_json, rag_json, started_at, args)
    suffix = started_at.strftime("%Y%m%d_%H%M%S")
    json_path = OUT_DIR / f"Ablation_Karsilastirma_{args.suite}_{suffix}.json"
    txt_path = OUT_DIR / f"Ablation_Karsilastirma_{args.suite}_{suffix}.txt"
    json_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    txt_path.write_text(format_comparison_text(comparison), encoding="utf-8")

    print("\nKarsilastirma ozeti:")
    print(format_short_summary(comparison))
    print(f"Rapor: {txt_path.relative_to(ROOT)}")
    print(f"JSON: {json_path.relative_to(ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="No-RAG Gemini ve mevcut RAG Gemini testlerini tek komutla çalıştırıp karşılaştırır."
    )
    parser.add_argument("--suite", choices=["gemini", "real_life", "comprehensive", "all"], default="all")
    parser.add_argument("--which", choices=["both", "no_rag", "rag"], default="both")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--from-id", default="")
    parser.add_argument("--to-id", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-output-tokens", type=int, default=1600)
    parser.add_argument("--sleep", type=float, default=6.5)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-base-sleep", type=float, default=20.0)
    parser.add_argument("--ignore-reference-policy", action="store_true")
    return parser.parse_args()


def common_args(args: argparse.Namespace, include_model: bool = True) -> list[str]:
    values = [
        "--suite", args.suite,
        "--sleep", str(args.sleep),
        "--retries", str(args.retries),
        "--retry-base-sleep", str(args.retry_base_sleep),
    ]
    if args.limit:
        values.extend(["--limit", str(args.limit)])
    if args.from_id:
        values.extend(["--from-id", args.from_id])
    if args.to_id:
        values.extend(["--to-id", args.to_id])
    if args.ignore_reference_policy:
        values.append("--ignore-reference-policy")
    if include_model:
        if args.model:
            values.extend(["--model", args.model])
        values.extend(["--temperature", str(args.temperature), "--max-output-tokens", str(args.max_output_tokens)])
    return values


def run_child(label: str, command: list[str], output_dir: Path, pattern: str) -> Path:
    before = latest_json(output_dir, pattern)
    print("\n" + "=" * 72)
    print(f"{label.upper()} calisiyor:")
    print(" ".join(command))
    print("=" * 72)
    subprocess.run(command, cwd=ROOT, check=True)
    after = latest_json(output_dir, pattern)
    if after is None or after == before:
        raise RuntimeError(f"{label} testi calisti ama yeni JSON sonucu bulunamadi.")
    return after


def latest_json(output_dir: Path, pattern: str) -> Path | None:
    if not output_dir.exists():
        return None
    files = sorted(output_dir.glob(pattern), key=lambda path: path.stat().st_mtime, reverse=True)
    return files[0] if files else None


def load_summary(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    summary = payload.get("summary", {})
    return {
        "path": str(path.relative_to(ROOT)),
        "summary": summary,
    }


def build_comparison(no_rag_json: Path | None, rag_json: Path | None, started_at: datetime, args: argparse.Namespace) -> dict[str, Any]:
    no_rag = load_summary(no_rag_json)
    rag = load_summary(rag_json)
    delta = None
    if no_rag and rag:
        delta = {
            "average_score": round(rag["summary"].get("average_score", 0) - no_rag["summary"].get("average_score", 0), 1),
            "passed_count": rag["summary"].get("passed_count", 0) - no_rag["summary"].get("passed_count", 0),
            "failed_count": rag["summary"].get("failed_count", 0) - no_rag["summary"].get("failed_count", 0),
        }
    return {
        "report_title": "RAG Ablation Comparison",
        "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "suite": args.suite,
        "which": args.which,
        "no_rag": no_rag,
        "rag": rag,
        "delta_rag_minus_no_rag": delta,
    }


def format_short_summary(comparison: dict[str, Any]) -> str:
    lines = []
    no_rag = comparison.get("no_rag")
    rag = comparison.get("rag")
    delta = comparison.get("delta_rag_minus_no_rag")
    if no_rag:
        s = no_rag["summary"]
        lines.append(f"No-RAG: %{s.get('average_score')} | {s.get('passed_count')}/{s.get('total_tests')} | {no_rag['path']}")
    if rag:
        s = rag["summary"]
        lines.append(f"RAG:    %{s.get('average_score')} | {s.get('passed_count')}/{s.get('total_tests')} | {rag['path']}")
    if delta:
        lines.append(f"Fark:   %{delta['average_score']} ortalama | {delta['passed_count']} basarili test")
    return "\n".join(lines)


def format_comparison_text(comparison: dict[str, Any]) -> str:
    lines = [
        "=" * 72,
        "RAG ABLATION KARŞILAŞTIRMA RAPORU",
        "=" * 72,
        f"Tarih: {comparison['started_at']}",
        f"Suite: {comparison['suite']}",
        "",
        format_short_summary(comparison),
        "",
        "Not: No-RAG koşulunda Gemini API'ye web search/grounding aracı verilmez; RAG koşulunda mevcut rag_api akışı ölçülür.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
