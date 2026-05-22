import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "embedding_ablation_config.json"
VENV_PYTHON = ROOT / "venv" / "Scripts" / "python.exe"
OUT_DIR = ROOT / "test_outputs" / "embedding_ablation"
STAGES = ("specialge", "laws", "sources")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    models = select_models(config["models"], args.models)
    stages = parse_stages(args.only)
    started_at = datetime.now()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Embedding DB üretimi başlıyor.")
    print(f"Modeller: {', '.join(model['slug'] for model in models)}")
    print(f"Aşamalar: {', '.join(stages)}")

    results = []
    for model in models:
        result = build_model_dbs(model, config, stages, args)
        results.append(result)

    summary = {
        "report_title": "Embedding DB Build Report",
        "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "stages": list(stages),
        "models": results,
    }
    suffix = started_at.strftime("%Y%m%d_%H%M%S")
    json_path = OUT_DIR / f"Embedding_DB_Build_{suffix}.json"
    txt_path = OUT_DIR / f"Embedding_DB_Build_{suffix}.txt"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    txt_path.write_text(format_text_report(summary), encoding="utf-8")
    print("\nEmbedding DB hazırlığı tamamlandı.")
    print(f"Rapor: {txt_path.relative_to(ROOT)}")
    print(f"JSON: {json_path.relative_to(ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embedding ablation için her model adına ChromaDB klasörlerini üretir."
    )
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument(
        "--models",
        default="all",
        help="Virgülle ayrılmış model slug listesi veya all. Örnek: turkish_legal_bert,turkish_bert",
    )
    parser.add_argument(
        "--only",
        default="specialge,laws,sources",
        help="Virgülle ayrılmış aşamalar: specialge,laws,sources",
    )
    parser.add_argument("--reset", action="store_true", help="Seçilen model klasörünü baştan oluşturur.")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Embedding üretim cihazı. Varsayılan auto: CUDA varsa GPU, yoksa CPU.",
    )
    parser.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="chroma.sqlite3 varsa o aşamayı atlar. Varsayılan: açık.",
    )
    return parser.parse_args()


def build_model_dbs(model: dict[str, Any], config: dict[str, Any], stages: tuple[str, ...], args: argparse.Namespace) -> dict[str, Any]:
    slug = model["slug"]
    db_slug = model.get("reuse_from_slug") or slug
    model_root = ROOT / config.get("vector_db_root", "vector_dbs") / db_slug
    device = resolve_device(args.device)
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
        }
    )

    if args.reset and model_root.exists() and not model.get("reuse_from_slug"):
        print(f"\n[{slug}] reset: {model_root} siliniyor.")
        shutil.rmtree(model_root)

    stage_results = {}
    print("\n" + "=" * 72)
    print(f"[{slug}] {model.get('label', model['model'])}")
    print(f"Model: {model['model']}")
    print(f"DB klasörü: {model_root.relative_to(ROOT)}")
    print(f"Cihaz: {device}")
    print("=" * 72)

    for stage in stages:
        stage_dir = stage_directory(stage, model_root)
        if args.skip_existing and is_chroma_ready(stage_dir, allow_legacy=bool(model.get("reuse_from_slug"))):
            print(f"[{slug}] {stage}: mevcut, atlandı -> {stage_dir.relative_to(ROOT)}")
            stage_results[stage] = {"status": "skipped_existing", "path": str(stage_dir.relative_to(ROOT))}
            continue
        if model.get("reuse_from_slug"):
            raise RuntimeError(
                f"{slug} modeli {db_slug} klasörünü yeniden kullanıyor ancak {stage_dir} hazır değil. "
                "Önce mevcut MiniLM DB'sinin yerinde olduğundan emin olun."
            )
        run_stage(stage, env)
        write_stage_marker(stage_dir, slug, model["model"], stage, device)
        stage_results[stage] = {"status": "built", "path": str(stage_dir.relative_to(ROOT))}

    return {
        "slug": slug,
        "label": model.get("label", ""),
        "model": model["model"],
        "db_slug": db_slug,
        "stages": stage_results,
    }


def run_stage(stage: str, env: dict[str, str]) -> None:
    python = str(VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable))
    script_dir = ROOT / "scripts" / "vector_db"
    commands = {
        "specialge": [python, str(script_dir / "vector_db_builder.py")],
        "laws": [python, str(script_dir / "law_vector_db_builder.py")],
        "sources": [python, str(script_dir / "source_vector_db_builder.py")],
    }
    command = commands[stage]
    print(f"Çalışıyor: {' '.join(command)}")
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def stage_directory(stage: str, model_root: Path) -> Path:
    return {
        "specialge": model_root / "chroma_db",
        "laws": model_root / "chroma_laws",
        "sources": model_root / "chroma_sources",
    }[stage]


def marker_path(path: Path) -> Path:
    return path / "_BUILD_COMPLETE.json"


def is_chroma_ready(path: Path, allow_legacy: bool = False) -> bool:
    if not (path / "chroma.sqlite3").exists():
        return False
    if allow_legacy:
        return True
    return marker_path(path).exists()


def write_stage_marker(path: Path, slug: str, model_name: str, stage: str, device: str) -> None:
    marker = {
        "slug": slug,
        "model": model_name,
        "stage": stage,
        "device": device,
        "completed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    marker_path(path).write_text(json.dumps(marker, ensure_ascii=False, indent=2), encoding="utf-8")


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def parse_stages(raw: str) -> tuple[str, ...]:
    stages = tuple(part.strip() for part in raw.split(",") if part.strip())
    invalid = [stage for stage in stages if stage not in STAGES]
    if invalid:
        raise ValueError(f"Geçersiz aşama: {', '.join(invalid)}")
    return stages or STAGES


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


def format_text_report(summary: dict[str, Any]) -> str:
    lines = [
        "=" * 72,
        "EMBEDDING DB BUILD RAPORU",
        "=" * 72,
        f"Tarih: {summary['started_at']}",
        f"Aşamalar: {', '.join(summary['stages'])}",
        "",
    ]
    for model in summary["models"]:
        lines.append(f"- {model['slug']} | {model['model']} | db={model['db_slug']}")
        for stage, result in model["stages"].items():
            lines.append(f"  {stage}: {result['status']} -> {result['path']}")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
