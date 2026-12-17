#!/usr/bin/env python3
"""Assistant guidé pour les pipelines locaux de préparation des données."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RESULTS_DIR = PROJECT_ROOT / "results"

ML_CHOICES = (
    "none",
    "evaluate",
    "train-convnext",
    "train-dinov2",
    "train-dinov2-phaseb",
    "train-dinov2-4blocks",
    "ensemble",
)

ML_SCRIPTS = {
    "evaluate": "src/evaluate.py",
    "train-convnext": "src/train.py",
    "train-dinov2": "src/train_dinov2.py",
    "train-dinov2-phaseb": "src/train_dinov2_phaseb.py",
    "train-dinov2-4blocks": "src/train_dinov2_4blocks.py",
}

PLOT_FILES = (
    "genres_distribution.png",
    "genres_per_cover.png",
    "genres_cooccurrence_pct.png",
)

ML_DEPENDENCIES = ("torch", "torchvision", "transformers")
OPTIONAL_ML_DEPENDENCIES = ("iterstrat.ml_stratifiers",)

PipelineStep = Tuple[List[str], Optional[str]]


def command_for(script: str, *arguments: str) -> List[str]:
    """Construit argv sans shell, avec l'interpréteur Python courant."""
    return [sys.executable, script, *arguments]


def module_is_available(module_name: str) -> bool:
    """Teste la disponibilité d'un module sans importer les dépendances ML."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def count_jpg_files(covers_dir: Path) -> int:
    if not covers_dir.is_dir():
        return 0
    return sum(
        1
        for path in covers_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".jpg"
    )


def print_diagnostics() -> Dict[str, bool]:
    """Affiche l'état des entrées, sorties existantes et dépendances optionnelles."""
    covers_dir = DATA_DIR / "covers"
    covers_present = covers_dir.is_dir()
    jpg_count = count_jpg_files(covers_dir)
    bands_raw_present = (DATA_DIR / "bands_genres.json").is_file()
    discogs_raw_present = (DATA_DIR / "discogs_raw.json").is_file()

    print("=== Diagnostic des prérequis locaux ===")
    if covers_present:
        print(f"[OK] data/covers/ présent — {jpg_count} fichier(s) .jpg détecté(s).")
    else:
        print("[MANQUANT] data/covers/ — placer les pochettes dans ce dossier.")

    if bands_raw_present:
        print("[OK] data/bands_genres.json présent.")
    else:
        print(
            "[MANQUANT] data/bands_genres.json — le placer manuellement dans "
            "data/bands_genres.json."
        )

    if discogs_raw_present:
        print("[OK] data/discogs_raw.json présent.")
    else:
        print("[MANQUANT] data/discogs_raw.json — requis uniquement pour les modes discogs et hybrid.")
        print(
            "  Le placer manuellement, ou lancer séparément le scraper réseau :\n"
            "  python3 data_collection/discogs_scraper.py --cache data/discogs_raw.json\n"
            "  après avoir configuré DISCOGS_TOKEN dans .env à partir de .env.example."
        )
        print("  run_pipeline.py ne lance jamais ce scraper.")

    generated_paths = (
        "data/bands_genres_cleaned.json",
        "data/dataset_ml.json",
        "data/dataset_discogs_cleaned.json",
        "data/dataset_hybrid.json",
        "outputs/genres",
        "outputs/discogs",
        "outputs/hybrid",
    )
    print("\n=== Fichiers générés déjà présents ===")
    for relative_path in generated_paths:
        path = PROJECT_ROOT / relative_path
        state = "présent" if path.exists() else "absent"
        print(f"[{state.upper()}] {relative_path}")

    print("\n=== Dépendances ML (détection sans import lourd) ===")
    dependency_status: Dict[str, bool] = {}
    for module_name in ML_DEPENDENCIES + OPTIONAL_ML_DEPENDENCIES:
        available = module_is_available(module_name)
        dependency_status[module_name] = available
        label = "présent" if available else "absent"
        print(f"[{label.upper()}] {module_name}")

    results_present = RESULTS_DIR.is_dir()
    print(f"\n[{'PRÉSENT' if results_present else 'ABSENT'}] results/")
    checkpoints = sorted(RESULTS_DIR.rglob("*.pth")) if results_present else []
    if checkpoints:
        print("Checkpoints .pth présents :")
        for checkpoint in checkpoints:
            print(f"  - {checkpoint.relative_to(PROJECT_ROOT)}")
    else:
        print("Aucun fichier *.pth dans results/.")

    return {
        "covers": covers_present,
        "covers_have_jpg": jpg_count > 0,
        "bands_raw": bands_raw_present,
        "discogs_raw": discogs_raw_present,
        "results": results_present,
        **dependency_status,
    }


def required_inputs(mode: str, status: Dict[str, bool]) -> List[str]:
    missing: List[str] = []
    if not status["covers"] or not status["covers_have_jpg"]:
        missing.append("data/covers/ (dossier présent avec au moins un fichier .jpg)")
    if mode in ("ma", "hybrid") and not status["bands_raw"]:
        missing.append("data/bands_genres.json")
    if mode in ("discogs", "hybrid") and not status["discogs_raw"]:
        missing.append("data/discogs_raw.json")
    return missing


def print_missing_inputs(missing: Sequence[str]) -> None:
    print("\n[ARRÊT] Prérequis manquants pour ce mode :")
    for path in missing:
        print(f"  - {path}")
    if "data/bands_genres.json" in missing:
        print("Ajoutez le fichier brut Metal Archives manuellement dans data/.")
    if "data/discogs_raw.json" in missing:
        print(
            "Ajoutez le fichier brut Discogs manuellement dans data/, ou récupérez-le "
            "séparément avec le scraper réseau et DISCOGS_TOKEN."
        )
    if any(item.startswith("data/covers/") for item in missing):
        print("Ajoutez les pochettes .jpg dans data/covers/.")


def data_plan(mode: str, skip_plots: bool, skip_compare: bool) -> List[PipelineStep]:
    steps: List[PipelineStep] = []

    def add(script: str, output_json: Optional[str] = None, *arguments: str) -> None:
        steps.append((command_for(script, *arguments), output_json))

    if mode in ("ma", "hybrid"):
        add("scripts/clean_genres.py")
        add("data_collection/dataset_ml.py", "data/dataset_ml.json")

    if mode in ("discogs", "hybrid"):
        add("data_collection/discogs_dataset.py", "data/dataset_discogs_cleaned.json")

    if mode == "hybrid":
        add("data_collection/hybrid_dataset.py", "data/dataset_hybrid.json")
        if not skip_compare:
            add("scripts/compare_discogs_ma.py")

    if not skip_plots:
        if mode in ("ma", "hybrid"):
            add(
                "scripts/genres_distribution.py",
                None,
                "-i",
                "data/dataset_ml.json",
                "-o",
                "outputs/genres",
            )
        if mode in ("discogs", "hybrid"):
            add(
                "scripts/genres_distribution.py",
                None,
                "-i",
                "data/dataset_discogs_cleaned.json",
                "-o",
                "outputs/discogs",
            )
        if mode == "hybrid":
            add(
                "scripts/genres_distribution.py",
                None,
                "-i",
                "data/dataset_hybrid.json",
                "-o",
                "outputs/hybrid",
            )

    return steps


def overwrite_targets(mode: str, skip_plots: bool, skip_compare: bool) -> List[Path]:
    targets: List[Path] = []
    if mode in ("ma", "hybrid"):
        targets.extend(
            [DATA_DIR / "bands_genres_cleaned.json", DATA_DIR / "dataset_ml.json"]
        )
    if mode in ("discogs", "hybrid"):
        targets.append(DATA_DIR / "dataset_discogs_cleaned.json")
    if mode == "hybrid":
        targets.append(DATA_DIR / "dataset_hybrid.json")

    if not skip_plots:
        plot_directories: List[str] = []
        if mode in ("ma", "hybrid"):
            plot_directories.append("genres")
        if mode in ("discogs", "hybrid"):
            plot_directories.append("discogs")
        if mode == "hybrid":
            plot_directories.append("hybrid")
        for directory in plot_directories:
            targets.extend(OUTPUTS_DIR / directory / filename for filename in PLOT_FILES)

    return targets


def report_overwrites(targets: Sequence[Path]) -> List[Path]:
    existing = [path for path in targets if path.exists()]
    print("\n=== Sorties du mode sélectionné ===")
    for path in targets:
        state = "SERA ÉCRASÉ" if path.exists() else "sera créé"
        print(f"[{state}] {path.relative_to(PROJECT_ROOT)}")
    if not existing:
        print("Aucune sortie existante ne sera écrasée.")
    return existing


def print_command(command: Sequence[str], label: str = "Commande") -> None:
    print(f"{label} : {list(command)!r}")


def summarize_dataset(relative_path: str) -> bool:
    path = PROJECT_ROOT / relative_path
    try:
        with path.open("r", encoding="utf-8") as json_file:
            dataset = json.load(json_file)
    except (OSError, json.JSONDecodeError) as error:
        print(f"[ERREUR] Résumé impossible pour {relative_path} : {error}")
        return False

    if not isinstance(dataset, list):
        print(f"[ERREUR] {relative_path} ne contient pas une liste JSON.")
        return False

    genres = set()
    missing_covers = 0
    for item in dataset:
        if not isinstance(item, dict):
            continue
        raw_genres = item.get("genres") or []
        if isinstance(raw_genres, str):
            raw_genres = [raw_genres]
        if isinstance(raw_genres, list):
            genres.update(genre for genre in raw_genres if isinstance(genre, str))

        cover_path = item.get("cover_path")
        if not isinstance(cover_path, str) or not cover_path:
            missing_covers += 1
            continue
        normalized_path = Path(cover_path.replace("\\", "/"))
        if not normalized_path.is_absolute():
            normalized_path = PROJECT_ROOT / normalized_path
        if not normalized_path.is_file():
            missing_covers += 1

    print(
        f"Résumé {relative_path} : {len(dataset)} entrée(s), "
        f"{len(genres)} genre(s) distinct(s), {missing_covers} cover_path absent(s) du disque."
    )
    return True


def execute_data_plan(steps: Sequence[PipelineStep], dry_run: bool) -> int:
    if dry_run:
        print("\n=== Simulation : aucune commande ne sera exécutée ===")
        if not steps:
            print("Aucune étape data/stat n'est prévue avec ces options.")
        for command, _output_json in steps:
            print_command(command, "Commande prévue")
        return 0

    for command, output_json in steps:
        print_command(command, "Exécution")
        try:
            result = subprocess_run(command)
        except OSError as error:
            print(f"[ERREUR] Impossible de lancer le sous-script : {error}")
            return 1
        if result != 0:
            print(f"[ERREUR] Le sous-script s'est arrêté avec le code {result}.")
            return result if result > 0 else 1
        if output_json is not None and not summarize_dataset(output_json):
            return 1
    return 0


def subprocess_run(command: Sequence[str]) -> int:
    """Lance un sous-script depuis la racine, sans shell."""
    import subprocess

    completed = subprocess.run(list(command), cwd=PROJECT_ROOT, check=False)
    return completed.returncode


def ml_command(mode: str) -> Optional[List[str]]:
    script = ML_SCRIPTS.get(mode)
    return command_for(script) if script else None


def print_ml_preview(
    mode: str,
    data_mode: str,
    status: Dict[str, bool],
    dry_run: bool,
) -> bool:
    """Affiche les prérequis ML. Ne charge aucun framework ni checkpoint."""
    if mode == "none":
        return True

    if mode == "ensemble":
        print("\n=== Contrôles de l'étape ML optionnelle ===")
        print(
            "L'ensemble dépend de checkpoints et seuils archivés précis. "
            "La commande reste indicative et ne sera jamais lancée automatiquement."
        )
        print_command(command_for("src/ensemble_dinov2.py"), "Commande indicative non exécutée")
        print("Checkpoints attendus dans archives/2026_12_14_results_dinov2_phaseb_hybrid/")
        print("et archives/2026_12_14_results_dinov2_4blocks_hybrid/.")
        return True

    print("\n=== Contrôles de l'étape ML optionnelle ===")
    required_missing = [name for name in ML_DEPENDENCIES if not status.get(name, False)]
    if required_missing:
        print(
            "[BLOQUANT POUR L'EXÉCUTION ML] Dépendance(s) absente(s) de "
            f"requirements.txt : {', '.join(required_missing)}."
        )
    if not status.get("iterstrat.ml_stratifiers", False):
        print(
            "[OPTIONNEL] iterstrat.ml_stratifiers absent; src/dataset.py utilisera "
            "son fallback de stratification."
        )

    if data_mode in ("ma", "discogs"):
        print(
            "\n!!! AVERTISSEMENT ML : le script ML sélectionné lit "
            "data/dataset_hybrid.json par défaut, pas le dataset du mode "
            f"{data_mode}. !!!"
        )
        if not (DATA_DIR / "dataset_hybrid.json").is_file() and data_mode != "hybrid":
            print(
                "[BLOQUANT POUR L'EXÉCUTION ML] data/dataset_hybrid.json n'existe pas; "
                "choisissez le mode hybrid pour le générer avant cette étape."
            )
            required_missing.append("data/dataset_hybrid.json")

    if mode == "evaluate":
        checkpoint = RESULTS_DIR / "best_model.pth"
        if checkpoint.is_file():
            print("[OK] Checkpoint par défaut présent : results/best_model.pth.")
        else:
            print(
                "[BLOQUANT POUR L'ÉVALUATION] Checkpoint par défaut absent : "
                "results/best_model.pth."
            )
            required_missing.append("results/best_model.pth")
        print(
            "src/evaluate.py utilise results/best_model.pth et convnext-base par "
            "défaut, sans option CLI pour les remplacer; il ne convient pas "
            "directement à un checkpoint DINOv2."
        )

    if mode.startswith("train-"):
        print(
            "AVERTISSEMENT : l'entraînement peut durer plusieurs dizaines de minutes. "
            "Un GPU/CUDA est recommandé; les scripts sélectionnent aussi le CPU "
            "si CUDA n'est pas disponible."
        )

    command = ml_command(mode)
    if command is not None:
        print_command(command, "Commande ML prévue" if dry_run else "Commande ML")

    if required_missing:
        if dry_run:
            print("Simulation seulement : les blocages ci-dessus n'empêchent pas l'affichage du plan.")
            return True
        return False
    return True


def ml_needs_training(mode: str) -> bool:
    return mode.startswith("train-")


def run_ml_step(
    mode: str,
    data_mode: str,
    status: Dict[str, bool],
    dry_run: bool,
    yes_ml: bool,
    show_preview: bool = True,
) -> int:
    if mode == "none":
        return 0
    if mode == "ensemble":
        if show_preview:
            print_ml_preview(mode, data_mode, status, dry_run)
        return 0

    checks_passed = (
        print_ml_preview(mode, data_mode, status, dry_run) if show_preview else True
    )
    command = ml_command(mode)
    if command is None:
        print(f"[ERREUR] Mode ML non pris en charge : {mode}")
        return 2
    if dry_run:
        return 0
    if not checks_passed:
        print("Étape ML annulée; corrigez les prérequis indiqués avant de relancer.")
        return 1

    if not sys.stdin.isatty() and not yes_ml:
        print(
            "[ARRÊT] En mode non interactif, --yes-ml est requis pour lancer "
            "une évaluation ou un entraînement réel."
        )
        return 1
    if not yes_ml and not ask_yes_no(
        "Confirmez-vous explicitement le lancement de cette étape ML ?", default=False
    ):
        print("Étape ML annulée.")
        return 0

    if ml_needs_training(mode):
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        print("Dossier results/ prêt pour les checkpoints d'entraînement.")

    print_command(command, "Exécution ML")
    try:
        result = subprocess_run(command)
    except OSError as error:
        print(f"[ERREUR] Impossible de lancer le script ML : {error}")
        return 1
    if result != 0:
        print(f"[ERREUR] Le script ML s'est arrêté avec le code {result}.")
        return result if result > 0 else 1
    return 0


def ask_yes_no(question: str, default: bool) -> bool:
    suffix = "[O/n]" if default else "[o/N]"
    try:
        answer = input(f"{question} {suffix} ").strip().lower()
    except EOFError:
        return default
    if not answer:
        return default
    if answer in ("o", "oui", "y", "yes"):
        return True
    if answer in ("n", "non", "no"):
        return False
    return default


def choose_mode(status: Dict[str, bool]) -> Optional[str]:
    ready = {
        "ma": not required_inputs("ma", status),
        "discogs": not required_inputs("discogs", status),
        "hybrid": not required_inputs("hybrid", status),
    }
    print("\n=== Choix du mode ===")
    for mode in ("ma", "discogs", "hybrid"):
        label = "prêt" if ready[mode] else "prérequis manquants"
        print(f"  {mode:<8} — {label}")
    try:
        choice = input("Mode [ma/discogs/hybrid] ou q pour quitter : ").strip().lower()
    except EOFError:
        return None
    return choice if choice in ready else None


def choose_ml_mode(default_mode: str = "none") -> str:
    print("\n=== Étape ML optionnelle ===")
    print("  none, evaluate, train-convnext, train-dinov2,")
    print("  train-dinov2-phaseb, train-dinov2-4blocks, ensemble (indicatif seulement)")
    try:
        choice = input(f"Mode ML [{default_mode}] : ").strip().lower()
    except EOFError:
        return "none"
    if not choice:
        return default_mode
    return choice if choice in ML_CHOICES else "none"


def show_hybrid_tracking_warning(mode: str) -> None:
    if mode == "hybrid":
        print(
            "\n[AVERTISSEMENT] data/dataset_hybrid.json est actuellement suivi dans Git; "
            "sa régénération apparaîtra dans git status."
        )


def confirm_overwrites(
    existing: Sequence[Path], yes: bool, interactive: bool
) -> bool:
    if not existing:
        return True
    print("\nLes sorties existantes ci-dessus seront remplacées.")
    if yes:
        print("Confirmation d'écrasement fournie par --yes.")
        return True
    if not interactive:
        print("[ARRÊT] Relancez avec --yes pour confirmer ces écrasements.")
        return False
    return ask_yes_no("Confirmez-vous l'écrasement des sorties data/stat ?", default=False)


def print_parser_help(parser: argparse.ArgumentParser) -> None:
    parser.print_help()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Assistant guidé pour générer les datasets locaux Metal Archives, Discogs et hybride.",
        add_help=False,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-h", "--help", action="help", help="Afficher cette aide puis quitter.")
    parser.add_argument(
        "--mode",
        choices=("ma", "discogs", "hybrid"),
        help="Pipeline data à exécuter; sans mode, un menu est proposé dans un terminal interactif.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Afficher le diagnostic et les commandes prévues sans rien exécuter ni demander de saisie.",
    )
    parser.add_argument("--skip-plots", action="store_true", help="Ne pas générer les graphiques.")
    parser.add_argument(
        "--skip-compare",
        action="store_true",
        help="Ne pas lancer compare_discogs_ma.py (mode hybrid).",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirmer les écrasements des sorties data/stat uniquement.",
    )
    parser.add_argument(
        "--ml",
        choices=ML_CHOICES,
        default="none",
        help="Étape ML optionnelle; ensemble affiche une commande indicative sans la lancer.",
    )
    parser.add_argument(
        "--yes-ml",
        action="store_true",
        help="Confirmer séparément une exécution réelle d'évaluation ou d'entraînement ML.",
    )
    return parser


def run_selected_mode(
    mode: str,
    skip_plots: bool,
    skip_compare: bool,
    dry_run: bool,
    yes: bool,
    interactive: bool,
    status: Dict[str, bool],
) -> Optional[int]:
    show_hybrid_tracking_warning(mode)
    missing = required_inputs(mode, status)
    if missing:
        print_missing_inputs(missing)
        if not dry_run:
            return 1
        print("Simulation seulement : les commandes seront affichées, mais ne seraient pas exécutables.")

    targets = overwrite_targets(mode, skip_plots, skip_compare)
    existing = report_overwrites(targets)
    if not dry_run and not confirm_overwrites(existing, yes, interactive):
        print("Pipeline data annulé.")
        return None if interactive else 1

    steps = data_plan(mode, skip_plots, skip_compare)
    return execute_data_plan(steps, dry_run)


def interactive_run(args: argparse.Namespace, status: Dict[str, bool]) -> int:
    mode = choose_mode(status)
    if mode is None:
        print("Aucun mode choisi; fin sans exécution.")
        return 0
    args.mode = mode

    if not args.skip_plots:
        args.skip_plots = not ask_yes_no("Générer les graphiques ?", default=True)
    if mode == "hybrid" and not args.skip_compare:
        args.skip_compare = not ask_yes_no("Comparer Discogs et Metal Archives ?", default=True)

    if not args.dry_run:
        try:
            launch_answer = input(
                "Tapez 'lancer' pour exécuter les étapes data; toute autre réponse simule [simulation] : "
            ).strip().lower()
        except EOFError:
            launch_answer = ""
        args.dry_run = launch_answer not in ("lancer", "l")

    if args.dry_run:
        data_result = run_selected_mode(
            mode,
            args.skip_plots,
            args.skip_compare,
            True,
            args.yes,
            True,
            status,
        )
        if data_result is None:
            return 0
        if data_result != 0:
            return data_result
        ml_mode = args.ml if args.ml != "none" else choose_ml_mode()
        if ml_mode not in ML_CHOICES:
            ml_mode = "none"
        print_ml_preview(ml_mode, mode, status, True)
        return 0

    data_result = run_selected_mode(
        mode,
        args.skip_plots,
        args.skip_compare,
        False,
        args.yes,
        True,
        status,
    )
    if data_result is None:
        return 0
    if data_result != 0:
        return data_result

    ml_mode = args.ml if args.ml != "none" else choose_ml_mode()
    if ml_mode not in ML_CHOICES:
        print("Choix ML inconnu; aucune étape ML ne sera lancée.")
        return 0
    return run_ml_step(ml_mode, mode, status, False, args.yes_ml)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    status = print_diagnostics()

    if args.mode is None:
        if not sys.stdin.isatty():
            print("\nAucun --mode fourni et l'entrée n'est pas interactive; arrêt sans exécution.")
            print_parser_help(parser)
            return 2
        return interactive_run(args, status)

    mode = args.mode
    if not args.dry_run:
        missing = required_inputs(mode, status)
        if missing:
            print_missing_inputs(missing)
            return 1

    if (
        args.ml not in ("none", "ensemble")
        and not args.dry_run
        and not sys.stdin.isatty()
        and not args.yes_ml
    ):
        print(
            "[ARRÊT] En mode non interactif, --yes-ml est requis pour lancer "
            "une évaluation ou un entraînement réel."
        )
        return 1

    data_result = run_selected_mode(
        mode,
        args.skip_plots,
        args.skip_compare,
        args.dry_run,
        args.yes,
        sys.stdin.isatty(),
        status,
    )
    if data_result is None:
        return 0
    if data_result != 0:
        return data_result

    if args.dry_run:
        print_ml_preview(args.ml, mode, status, True)
        return 0

    if args.ml == "none":
        return 0
    if args.ml == "ensemble":
        print_ml_preview(args.ml, mode, status, False)
        return 0

    if not print_ml_preview(args.ml, mode, status, False):
        return 1
    if not args.yes_ml and not ask_yes_no(
        "Confirmez-vous explicitement le lancement de cette étape ML ?", default=False
    ):
        print("Étape ML annulée.")
        return 0
    return run_ml_step(args.ml, mode, status, False, True, show_preview=False)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterruption clavier (Ctrl+C); arrêt avec le code 130.", file=sys.stderr)
        sys.exit(130)
