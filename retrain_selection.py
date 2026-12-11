"""
Réentraîne exactement les couples (jeu de données, architecture) marqués
"train": true dans spinnaker_selection.json, pour chaque (T, Vth) de leur grille
("grid" dans la sélection, sinon la grille complète de massive_sweep.py).

Pour chaque réglage (jeu, architecture, T, Vth) :
- un run terminé (dossier run_* contenant <dataset>_quantized.pth, que main.py
  écrit à la toute fin) et pas plus ancien que "valid_since" : rien à faire ;
- sinon un run interrompu (checkpoint_latest.pth sans <dataset>_quantized.pth) :
  il est repris avec --resume ;
- sinon : un nouvel entraînement, avec la règle de batch de massive_sweep.py
  (ou "physical_batch" / "effective_batch" de la sélection).

Usage :
    python retrain_selection.py --dry-run                 # ce qui serait fait
    python retrain_selection.py --archive-invalid         # range les runs trop anciens
    python retrain_selection.py                           # entraîne, par priorité
    python retrain_selection.py --only dvs_gesture_32 cifar10_dvs
    python retrain_selection.py --max-priority 1          # seulement la priorité 1

Un verrou (retrain_selection.lock) empêche de le lancer deux fois en même temps.
Chaque résultat est ajouté à retrain_selection.log.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from massive_sweep import EPOCHS, SAFE_PHYSICAL_BATCH, TARGET_BATCH_SIZE

sys.path.insert(0, str(Path(__file__).resolve().parent / "SpiNNaker"))
import selection as sel

SELECTION_FILE = sel.SELECTION_FILE
SAVED_MODELS_DIR = Path("saved_models")
INVALID_DIR = Path("saved_models_invalides")
LOCK_FILE = Path("retrain_selection.lock")
LOG_FILE = Path("retrain_selection.log")
LARGE_ARCHITECTURES = {
    "SpikingVGG4",
    "SpikingVGG5",
    "SpikingVGG8",
    "SpikingResNet18",
    "SpikingResNet34",
}


def load_selection(path=SELECTION_FILE):
    return sel.load(path)


def training_pairs(selection, only=None, max_priority=None):
    """Couples à entraîner, triés par priorité puis dans l'ordre du fichier."""
    pairs = []
    for order, (dataset, architecture, options) in enumerate(sel.pairs(selection)):
        if only and dataset not in only:
            continue
        if not options.get("train"):
            continue
        priority = int(options.get("priority", 9))
        if max_priority is not None and priority > max_priority:
            continue
        pairs.append((priority, order, dataset, architecture, options))
    pairs.sort(key=lambda item: (item[0], item[1]))
    return [(dataset, arch, options) for _, _, dataset, arch, options in pairs]


def run_prefix(architecture, time_steps, v_threshold):
    return f"run_{architecture}_T{time_steps}_Vth{v_threshold}_"


def run_stamp(run, prefix):
    """`run_<arch>_T<t>_Vth<v>_AAAAMMJJ_HHMMSS` -> `AAAAMMJJ_HHMMSS`."""
    return run.name[len(prefix) :]


def too_old_runs(dataset, architecture, valid_since, saved_dir):
    """Tous les runs du couple (tous T et Vth) plus anciens que valid_since."""
    folder = Path(saved_dir) / dataset
    if not valid_since or not folder.is_dir():
        return []
    prefix = f"run_{architecture}_T"
    return sorted(
        run
        for run in folder.iterdir()
        if run.is_dir()
        and run.name.startswith(prefix)
        and "_".join(run.name.split("_")[-2:])[:8] < valid_since
    )


def find_runs(dataset, architecture, time_steps, v_threshold, saved_dir):
    folder = Path(saved_dir) / dataset
    prefix = run_prefix(architecture, time_steps, v_threshold)
    if not folder.is_dir():
        return []
    return sorted(
        run for run in folder.iterdir() if run.is_dir() and run.name.startswith(prefix)
    )


def run_status(run, dataset):
    if (run / f"{dataset}_quantized.pth").is_file():
        return "done"
    if (run / "checkpoint_latest.pth").is_file():
        return "partial"
    return "empty"


def decide(dataset, architecture, time_steps, v_threshold, options, saved_dir):
    """('skip' | 'resume' | 'train', dossier ou None, runs trop anciens)."""
    prefix = run_prefix(architecture, time_steps, v_threshold)
    valid_since = options.get("valid_since")
    runs, too_old = [], []
    for run in find_runs(dataset, architecture, time_steps, v_threshold, saved_dir):
        if valid_since and run_stamp(run, prefix)[:8] < valid_since:
            too_old.append(run)
        else:
            runs.append(run)
    done = [run for run in runs if run_status(run, dataset) == "done"]
    if done:
        return "skip", done[-1], too_old
    partial = [run for run in runs if run_status(run, dataset) == "partial"]
    if partial:
        return "resume", partial[-1], too_old
    return "train", None, too_old


def batch_plan(dataset, architecture, time_steps, options):
    """Même règle que massive_sweep.py, sauf valeurs imposées par la sélection."""
    physical = int(options.get("physical_batch", SAFE_PHYSICAL_BATCH[dataset]))
    if architecture in LARGE_ARCHITECTURES:
        if time_steps == 16:
            physical = max(2, physical // 2)
        elif time_steps >= 32:
            physical = max(2, physical // 4)
    target = int(options.get("effective_batch", TARGET_BATCH_SIZE))
    return physical, max(1, target // physical)


def training_command(
    dataset, architecture, time_steps, v_threshold, options, resume, wandb
):
    physical, accumulation = batch_plan(dataset, architecture, time_steps, options)
    command = [
        sys.executable,
        "main.py",
        "--dataset",
        dataset,
        "--architecture",
        architecture,
        "--time",
        str(time_steps),
        "--v_threshold",
        str(v_threshold),
        "--epochs",
        str(EPOCHS),
        "--batch_size",
        str(physical),
        "--accumulation_steps",
        str(accumulation),
    ]
    if resume is not None:
        command += ["--resume", str(resume)]
    if wandb:
        command.append("--use_wandb")
    return command


def build_tasks(selection, saved_dir, only=None, max_priority=None):
    tasks = []
    for dataset, architecture, options in training_pairs(selection, only, max_priority):
        for time_steps, v_threshold in sel.grid(options):
            action, run, too_old = decide(
                dataset, architecture, time_steps, v_threshold, options, saved_dir
            )
            tasks.append(
                {
                    "dataset": dataset,
                    "architecture": architecture,
                    "T": time_steps,
                    "Vth": v_threshold,
                    "options": options,
                    "action": action,
                    "run": run,
                    "too_old": too_old,
                }
            )
    return tasks


def archive_invalid(selection, saved_dir, invalid_dir, only=None):
    """
    Déplace (sans rien effacer) tous les runs plus anciens que valid_since des
    couples sélectionnés, quel que soit leur T ou leur Vth : un modèle dont l'entrée
    ou la configuration a changé ne doit plus pouvoir être choisi par
    prepare_spinnaker_suite.py.
    """
    moved = 0
    for dataset, architecture, options in sel.pairs(selection):
        if only and dataset not in only:
            continue
        for run in too_old_runs(
            dataset, architecture, options.get("valid_since"), saved_dir
        ):
            target = Path(invalid_dir) / dataset / run.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(run), str(target))
            print(f"rangé : {run} -> {target}")
            moved += 1
    return moved


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire_lock(lock_file):
    if lock_file.exists():
        try:
            pid = int(lock_file.read_text().strip())
        except ValueError:
            pid = 0
        if pid and pid_alive(pid):
            sys.exit(
                f"Déjà en cours (processus {pid}). Suivre avec : tail -f {LOG_FILE} ; "
                f"arrêter avec : kill {pid}"
            )
    lock_file.write_text(str(os.getpid()))


def log(line):
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"{stamp} {line}\n")
    print(line, flush=True)


def describe(task):
    name = f"{task['dataset']} {task['architecture']} T{task['T']} Vth{task['Vth']}"
    physical, accumulation = batch_plan(
        task["dataset"], task["architecture"], task["T"], task["options"]
    )
    detail = {
        "skip": f"déjà fait ({task['run'].name if task['run'] else ''})",
        "resume": f"reprise de {task['run'].name if task['run'] else ''}",
        "train": f"nouvel entraînement (batch {physical} x {accumulation})",
    }[task["action"]]
    old = f", {len(task['too_old'])} run(s) trop ancien(s)" if task["too_old"] else ""
    return f"{name:<48} {detail}{old}"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--selection", type=Path, default=SELECTION_FILE)
    parser.add_argument("--saved-dir", type=Path, default=SAVED_MODELS_DIR)
    parser.add_argument("--only", nargs="+", help="Jeux de données à traiter")
    parser.add_argument("--max-priority", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Afficher sans lancer")
    parser.add_argument(
        "--archive-invalid",
        action="store_true",
        help="Ranger dans saved_models_invalides/ les runs plus anciens que valid_since",
    )
    parser.add_argument(
        "--wandb", action="store_true", help="Passer --use_wandb à main.py"
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    selection = load_selection(args.selection)
    unknown = sorted(set(args.only or []) - set(selection["datasets"]))
    if unknown:
        sys.exit(f"Jeux absents de {args.selection} : {', '.join(unknown)}")
    tasks = build_tasks(selection, args.saved_dir, args.only, args.max_priority)

    for task in tasks:
        print(describe(task))
    counts = {
        a: sum(t["action"] == a for t in tasks) for a in ("train", "resume", "skip")
    }
    print(
        f"\n{len(tasks)} réglages : {counts['train']} à entraîner, "
        f"{counts['resume']} à reprendre, {counts['skip']} déjà faits."
    )

    if args.archive_invalid:
        moved = archive_invalid(selection, args.saved_dir, INVALID_DIR, args.only)
        print(f"{moved} run(s) rangé(s) dans {INVALID_DIR}/")
        return
    if args.dry_run:
        return

    acquire_lock(LOCK_FILE)
    try:
        todo = [task for task in tasks if task["action"] != "skip"]
        for index, task in enumerate(todo, 1):
            command = training_command(
                task["dataset"],
                task["architecture"],
                task["T"],
                task["Vth"],
                task["options"],
                task["run"] if task["action"] == "resume" else None,
                args.wandb,
            )
            log(f"[{index}/{len(todo)}] DÉBUT {describe(task)}")
            start = time.time()
            result = subprocess.run(command, check=False)
            minutes = (time.time() - start) / 60
            status = "OK" if result.returncode == 0 else f"ÉCHEC ({result.returncode})"
            log(
                f"[{index}/{len(todo)}] {status} en {minutes:.1f} min : {describe(task)}"
            )
    finally:
        try:
            LOCK_FILE.unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()
