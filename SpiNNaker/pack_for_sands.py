"""
Prépare le transfert vers SANDS, limité aux couples et aux grilles de
spinnaker_selection.json.

À lancer sur le serveur, à la racine du dépôt, après prepare_spinnaker_suite.py
et theoretical_energy_eval.py.

Écrit dans sands_transfer/ :
- maj_plan.tar.gz : spinnaker_plan.json réduit à la sélection, spinnaker_selection.json,
  les configs/<dataset>.json des jeux sélectionnés (get_model en a besoin), les
  scripts SpiNNaker/*.py (pour que SANDS ait la même version) et les
  theoretical_energy_results*.csv réduits de même s'ils existent ;
- maj_<dataset>.tar.gz : pour chaque jeu, les poids allégés (state_dict seul,
  avec epoch et best_acc, sans l'état de l'optimiseur), metadata.json et les
  échantillons de chaque T, aux chemins que le plan attend.

Sur SANDS, dans work/ : déposer les archives, puis `tar xzf` chacune.

Usage :
    python SpiNNaker/pack_for_sands.py
    python SpiNNaker/pack_for_sands.py --only dvs_gesture_32 cifar10_dvs
    python SpiNNaker/pack_for_sands.py --full-checkpoints   # poids non allégés
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selection as sel

SCRIPTS_DIR = Path(__file__).resolve().parent
SELECTION_FILE = sel.SELECTION_FILE
PLAN_FILE = Path("spinnaker_plan.json")
THEORETICAL_FILES = (
    "theoretical_energy_results.csv",
    "theoretical_energy_results_details.csv",
    "theoretical_energy_results_per_layer.csv",
)
OUTPUT_DIR = Path("sands_transfer")


def filter_plan(plan, selection):
    return [e for e in plan if sel.selected_entry(selection, e)]


def missing_entries(plan, selection):
    """Réglages de la sélection absents du plan (pas entraînés ou pas d'échantillons)."""
    present = {(e["dataset"], e["architecture"], *sel.entry_point(e)) for e in plan}
    return [
        (dataset, architecture, t, vth)
        for dataset, architecture, options in sel.pairs(selection)
        for t, vth in sel.grid(options)
        if (dataset, architecture, t, vth) not in present
    ]


def filter_csv_text(text, selection):
    """Garde les lignes sélectionnées (couple et grille), si ces colonnes existent."""
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows or not {"dataset", "architecture", "T", "Vth"} <= set(rows[0]):
        return text
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0].keys()), lineterminator="\n")
    writer.writeheader()
    writer.writerows(r for r in rows if sel.selected_entry(selection, r))
    return out.getvalue()


def add_bytes(archive, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = int(os.path.getmtime(PLAN_FILE)) if PLAN_FILE.exists() else 0
    archive.addfile(info, io.BytesIO(data))


def slim_checkpoint(source, target):
    """state_dict seul (plus epoch et best_acc) : 3 à 4 fois plus léger."""
    import torch

    try:
        checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(source, map_location="cpu")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        slim = {"state_dict": checkpoint["state_dict"]}
        for key in ("epoch", "best_acc"):
            if key in checkpoint:
                value = checkpoint[key]
                slim[key] = value.item() if hasattr(value, "item") else value
    else:
        slim = {"state_dict": checkpoint}
    torch.save(slim, target)


def pack_dataset(dataset, entries, output_dir, full_checkpoints):
    path = output_dir / f"maj_{dataset}.tar.gz"
    added = set()
    with tarfile.open(path, "w:gz") as archive, tempfile.TemporaryDirectory() as tmp:
        for entry in entries:
            weights = entry["weights_path"]
            if weights not in added:
                if full_checkpoints:
                    archive.add(weights, arcname=weights)
                else:
                    slim = Path(tmp) / "slim.pth"
                    slim_checkpoint(weights, slim)
                    archive.add(str(slim), arcname=weights)
                added.add(weights)
            for name in [entry["metadata_path"], *entry["samples"]]:
                if name not in added:
                    archive.add(name, arcname=name)
                    added.add(name)
    return path


def pack_plan(plan, selection, output_dir):
    path = output_dir / "maj_plan.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        add_bytes(archive, str(PLAN_FILE), json.dumps(plan, indent=4).encode("utf-8"))
        if SELECTION_FILE.is_file():
            archive.add(str(SELECTION_FILE), arcname=SELECTION_FILE.as_posix())
        for dataset in selection["datasets"]:
            config = Path("configs") / f"{dataset}.json"
            if config.is_file():
                archive.add(str(config), arcname=config.as_posix())
        for script in sorted(SCRIPTS_DIR.glob("*.py")):
            archive.add(str(script), arcname=f"SpiNNaker/{script.name}")
        for name in THEORETICAL_FILES:
            if os.path.exists(name):
                with open(name, encoding="utf-8") as f:
                    text = filter_csv_text(f.read(), selection)
                add_bytes(archive, name, text.encode("utf-8"))
    return path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--selection", type=Path, default=SELECTION_FILE)
    parser.add_argument("--plan", type=Path, default=PLAN_FILE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--only", nargs="+", help="N'emballer que ces jeux (le plan reste complet)"
    )
    parser.add_argument("--full-checkpoints", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    selection = sel.load(args.selection)
    with open(args.plan, encoding="utf-8") as f:
        plan = filter_plan(json.load(f), selection)

    missing = missing_entries(plan, selection)
    if missing:
        print(f"[!] {len(missing)} réglage(s) de la sélection absent(s) du plan :")
        for dataset, architecture, t, vth in missing:
            print(f"    {dataset} {architecture} T{t} Vth{vth}")

    datasets = [
        d for d in selection["datasets"] if any(e["dataset"] == d for e in plan)
    ]
    if args.only:
        unknown = sorted(set(args.only) - set(selection["datasets"]))
        if unknown:
            sys.exit(f"Jeux absents de {args.selection} : {', '.join(unknown)}")
        datasets = [d for d in datasets if d in args.only]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    written = [pack_plan(plan, selection, args.output_dir)]
    for dataset in datasets:
        entries = [e for e in plan if e["dataset"] == dataset]
        written.append(
            pack_dataset(dataset, entries, args.output_dir, args.full_checkpoints)
        )
        print(f"{dataset:<18} {len(entries):>3} réglages")

    total = 0
    for path in written:
        size = path.stat().st_size
        total += size
        print(f"{path}  {size / 1e6:8.1f} Mo")
    print(f"Total : {total / 1e6:.1f} Mo, {len(plan)} réglages dans le plan.")


if __name__ == "__main__":
    main()
