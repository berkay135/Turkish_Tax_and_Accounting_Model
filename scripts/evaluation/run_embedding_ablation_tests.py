import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "embedding_ablation_config.json"
VENV_PYTHON = ROOT / "venv" / "Scripts" / "python.exe"
OUT_DIR = ROOT / "test_outputs" / "embedding_ablation"
GEMINI_RAG_TEST = ROOT / "scripts" / "evaluation" / "gemini_rag_test.py"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    models = select_models(config["models"], args.models)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now()

    print("Embedding ablation testi başlıyor.")
    print(f"Suite: {args.suite}")
    print(f"Rate limit bekleme: {args.sleep} sn")
    print(f"Modeller: {', '.join(model['slug'] for model in models)}")

    results = []
    for model in models:
        results.append(run_model_test(model, config, args))

    comparison = build_comparison(results, started_at, args)
    suffix = started_at.strftime("%Y%m%d_%H%M%S")
    json_path = OUT_DIR / f"Embedding_Ablation_Karsilastirma_{args.suite}_{suffix}.json"
    txt_path = OUT_DIR / f"Embedding_Ablation_Karsilastirma_{args.suite}_{suffix}.txt"
    json_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    txt_path.write_text(format_text_report(comparison), encoding="utf-8")

    print("\nEmbedding ablation karşılaştırması tamamlandı.")
    print(format_short_summary(comparison))
    print(f"Rapor: {txt_path.relative_to(ROOT)}")
    print(f"JSON: {json_path.relative_to(ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aynı 63 soruluk RAG Gemini testini farklı embedding DB'leri ile çalıştırır."
    )
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--models", default="all", help="Virgülle ayrılmış model slug listesi veya all.")
    parser.add_argument("--suite", choices=["gemini", "real_life", "comprehensive", "all"], default="all")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--from-id", default="")
    parser.add_argument("--to-id", default="")
    parser.add_argument("--sleep", type=float, default=6.5, help="Gemini 15 RPM limitinin altında kalmak için varsayılan 6.5 sn.")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Sorgu embedding cihazı. Varsayılan auto: CUDA varsa GPU, yoksa CPU.",
    )
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-base-sleep", type=float, default=20.0)
    parser.add_argument("--ignore-reference-policy", action="store_true")
    return parser.parse_args()


def run_model_test(model: dict[str, Any], config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    slug = model["slug"]
    db_slug = model.get("reuse_from_slug") or slug
    model_root = ROOT / config.get("vector_db_root", "vector_dbs") / db_slug
    ensure_dbs_ready(slug, model_root, allow_legacy=bool(model.get("reuse_from_slug")))
    device = resolve_device(args.device)

    output_dir = OUT_DIR / slug
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(
        {
            "PYTHONIOENCODING": "utf-8",
            "EMBEDDING_MODEL": model["model"],
            "EMBEDDING_DEVICE": device,
            "EMBEDDING_DB_SLUG": slug,
            "CHROMA_DB_DIR": str(model_root / "chroma_db"),
            "LAW_CHROMA_DB_DIR": str(model_root / "chroma_laws"),
            "SOURCE_CHROMA_DB_DIR": str(model_root / "chroma_sources"),
            "RAG_GEMINI_REPORT_DIR": str(output_dir),
        }
    )

    before = latest_json(output_dir)
    command = [
        str(VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable)),
        str(GEMINI_RAG_TEST),
        "--suite",
        args.suite,
        "--sleep",
        str(args.sleep),
        "--retries",
        str(args.retries),
        "--retry-base-sleep",
        str(args.retry_base_sleep),
    ]
    if args.limit:
        command.extend(["--limit", str(args.limit)])
    if args.from_id:
        command.extend(["--from-id", args.from_id])
    if args.to_id:
        command.extend(["--to-id", args.to_id])
    if args.ignore_reference_policy:
        command.append("--ignore-reference-policy")

    print("\n" + "=" * 72)
    print(f"[{slug}] {model.get('label', model['model'])}")
    print(f"Cihaz: {device}")
    print(f"Komut: {' '.join(command)}")
    print("=" * 72)
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    after = latest_json(output_dir)
    if after is None or after == before:
        raise RuntimeError(f"{slug} için yeni test JSON çıktısı bulunamadı.")

    payload = json.loads(after.read_text(encoding="utf-8"))
    return {
        "slug": slug,
        "label": model.get("label", ""),
        "model": model["model"],
        "db_slug": db_slug,
        "result_path": str(after.relative_to(ROOT)),
        "summary": payload.get("summary", {}),
    }


def ensure_dbs_ready(slug: str, model_root: Path, allow_legacy: bool = False) -> None:
    missing = []
    for relative in ("chroma_db", "chroma_laws", "chroma_sources"):
        stage_dir = model_root / relative
        sqlite_ready = (stage_dir / "chroma.sqlite3").exists()
        marker_ready = (stage_dir / "_BUILD_COMPLETE.json").exists()
        if not sqlite_ready or (not allow_legacy and not marker_ready):
            missing.append(str((model_root / relative).relative_to(ROOT)))
    if missing:
        raise RuntimeError(
            f"{slug} için vektör DB eksik: {', '.join(missing)}. "
            "Önce build_embedding_dbs.py çalıştırılmalı."
        )


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def latest_json(output_dir: Path) -> Path | None:
    files = sorted(output_dir.glob("RAG_Gemini_*_Sonuclari_*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    return files[0] if files else None


def build_comparison(results: list[dict[str, Any]], started_at: datetime, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "report_title": "Embedding Ablation Comparison",
        "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "suite": args.suite,
        "method": "Aynı RAG Gemini akışı, aynı 63 soruluk birleşik test; yalnız embedding modeli ve ona ait ChromaDB değiştirilmiştir.",
        "results": results,
    }


def format_short_summary(comparison: dict[str, Any]) -> str:
    lines = []
    for result in comparison["results"]:
        summary = result["summary"]
        lines.append(
            f"{result['slug']}: %{summary.get('average_score')} | "
            f"{summary.get('passed_count')}/{summary.get('total_tests')} | {result['result_path']}"
        )
    return "\n".join(lines)


def format_text_report(comparison: dict[str, Any]) -> str:
    return "\n".join(
        [
            "=" * 72,
            "EMBEDDING ABLATION KARŞILAŞTIRMA RAPORU",
            "=" * 72,
            f"Tarih: {comparison['started_at']}",
            f"Suite: {comparison['suite']}",
            f"Yöntem: {comparison['method']}",
            "",
            format_short_summary(comparison),
            "",
        ]
    )


def select_models(models: list[dict[str, Any]], raw: str) -> list[dict[str, Any]]:
    if raw.strip().lower() == "all":
        return models
    wanted = {part.strip() for part in raw.split(",") if part.strip()}
    selected = [model for model in models if model["slug"] in wanted]
    missing = wanted - {model["slug"] for model in selected}
    if missing:
        raise ValueError(f"Config içinde bulunmayan model slug: {', '.join(sorted(missing))}")
    return selected


def load_config(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
