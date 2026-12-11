"""
Campagne SpiNNaker pilotée par spinnaker_selection.json, sur le plan que
pack_for_sands.py a réduit à la sélection.

Dans le notebook run_on_sands.ipynb, après les sections 1 et 2, une étape par
cellule (le noyau ne fait qu'une chose à la fois) :

    %run SpiNNaker/campagne_sands.py liste         # ce qui serait lancé
    %run SpiNNaker/campagne_sands.py une_carte     # couples "une_carte" : toute la grille
    %run SpiNNaker/campagne_sands.py multicartes   # couples "multicartes" : grille réduite
    %run SpiNNaker/campagne_sands.py emulation     # couples "emulation" : émulation seule

Options : --only <jeu> ... ; --results-dir (défaut results_decembre) ;
--earlier-results (défaut results_spinnaker_v5 ; pas results_multicartes, dont
les runs du 10/12 ont des échantillons binarisés et des tampons trop petits).
Un run déjà réussi (SUCCESS fiable sur la carte, EMULATED en émulation) avec le modèle
du plan, dans l'un de ces dossiers (--results-dir seul pour l'émulation), est sauté :
une étape interrompue se relance telle quelle. Une ligne plus ancienne que la colonne
model_run ne compte que pour un couple ni réentraîné ("train") ni daté ("valid_since").
Les multicartes passent du plus petit au plus gros nombre de cartes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selection as sel

FACTOR = "30"
THEORETICAL_CSV = Path("theoretical_energy_results.csv")
STEPS = ("liste", "une_carte", "multicartes", "emulation")


def done_runs(results_dir, emulation):
    """{identifiant: ligne de résumé} des runs déjà réussis dans le dossier."""
    name = "summary_emulation.csv" if emulation else "summary_benchmark.csv"
    path = Path(results_dir) / name
    if not path.is_file():
        return {}
    done = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            succeeded = row["status"] == "SUCCESS" and row["reliable"] == "True"
            if (emulation and row["status"] == "EMULATED") or (
                not emulation and succeeded
            ):
                done[row["run_id"]] = row
    return done


def theoretical_accuracies(path=THEORETICAL_CSV):
    """{identifiant: précision PyTorch sur les 30 échantillons} du CSV théorique."""
    if not Path(path).is_file():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {run_id(r): r["accuracy"] for r in csv.DictReader(f)}


def same_number(a, b):
    try:
        return abs(float(a) - float(b)) <= 0.01
    except (TypeError, ValueError):
        return True


def is_done(identifier, done, models, keeps_old=True, accuracy=None):
    """
    Réussi avec le modèle du plan. Une ligne sans modèle (écrite avant la colonne
    model_run) ne compte que si `keeps_old` (couple dont le modèle n'a pas changé) et si
    sa précision PyTorch est celle du CSV théorique actuel.
    """
    row = done.get(identifier)
    if row is None:
        return False
    model = row.get("model_run") or ""
    if model:
        return model == (models.get(identifier) or model)
    return keeps_old and same_number(row.get("accuracy_pytorch_pct"), accuracy)


def keeps_old_results(options):
    return not options.get("train") and not options.get("valid_since")


def run_id(entry):
    return f"{entry['dataset']}_{entry['architecture']}_T{entry['T']}_Vth{entry['Vth']}"


def jobs(plan, selection, mode, only=None):
    """[(couple, cartes, [identifiants])] pour un mode, dans l'ordre de lancement."""
    found = []
    for order, (dataset, architecture, options) in enumerate(sel.pairs(selection)):
        if options.get("spinnaker", "une_carte") != mode:
            continue
        if only and dataset not in only:
            continue
        points = set(sel.deployment_grid(options, selection))
        ids = [
            run_id(e)
            for e in plan
            if e["dataset"] == dataset
            and e["architecture"] == architecture
            and sel.entry_point(e) in points
        ]
        boards = int(options.get("boards", 1))
        found.append((boards, order, (dataset, architecture), ids))
    found.sort(key=lambda job: (job[0], job[1]))
    return [(pair, boards, ids) for boards, _, pair, ids in found]


def arguments(mode, boards, results_dir, ids):
    if mode == "emulation":
        head = ["--emulate", "--time-scale-factor", FACTOR, "--n-boards", str(boards)]
    elif mode == "multicartes":
        head = ["--time-scale-factor", FACTOR, "--n-boards", str(boards)]
    else:
        head = ["--time-scale-factor", FACTOR]
    return [*head, "--results-dir", str(results_dir), "--run-id", *ids]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("--only", nargs="+", help="Jeux de données à traiter")
    parser.add_argument("--results-dir", type=Path, default=Path("results_decembre"))
    parser.add_argument(
        "--earlier-results",
        nargs="*",
        type=Path,
        default=[Path("results_spinnaker_v5")],
        help="Dossiers de résultats plus anciens dont les runs valides comptent",
    )
    parser.add_argument("--plan", type=Path, default=Path("spinnaker_plan.json"))
    parser.add_argument("--selection", type=Path, default=sel.SELECTION_FILE)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    selection = sel.load(args.selection)
    with open(args.plan, encoding="utf-8") as f:
        plan = json.load(f)

    modes = (
        ["une_carte", "multicartes", "emulation"]
        if args.step == "liste"
        else [args.step]
    )
    models = {run_id(e): e.get("run_folder", "") for e in plan}
    accuracies = theoretical_accuracies()
    launches = []
    for mode in modes:
        earlier = [] if mode == "emulation" else args.earlier_results
        done = {}
        for folder in [*earlier, args.results_dir]:
            done.update(done_runs(folder, mode == "emulation"))
        for (dataset, architecture), boards, ids in jobs(
            plan, selection, mode, args.only
        ):
            keeps_old = keeps_old_results(
                sel.options_of(selection, dataset, architecture)
            )
            todo = [
                i
                for i in ids
                if not is_done(i, done, models, keeps_old, accuracies.get(i))
            ]
            print(
                f"{mode:<12} {dataset:<18} {architecture:<18} {boards:>2} carte(s) : "
                f"{len(todo)} à lancer, {len(ids) - len(todo)} déjà faits"
            )
            if todo:
                launches.append(arguments(mode, boards, args.results_dir, todo))
    if args.step == "liste" or not launches:
        return

    import spinnaker_faithful_eval as faithful

    for launch in launches:
        faithful.main(launch)


if __name__ == "__main__":
    main()
