"""
Tableau final de l'étude : une ligne par réglage sélectionné (jeu, architecture,
T, Vth), avec précision, énergie théorique et énergie SpiNNaker.

Sources, toutes lues dans le dossier courant (la racine du dépôt sur SANDS) :
- spinnaker_plan.json : réglages, run d'entraînement, précision de test (best_acc) ;
- spinnaker_selection.json : couples retenus, catégorie (1 carte, plusieurs cartes,
  ambition) ;
- theoretical_energy_results.csv : neurones, synapses, SOP et énergie théorique ;
- <dossier>/summary_benchmark.csv, <dossier>/summary_emulation.csv et les rapports
  d'énergie de <dossier>/hardware_reports/, pour chaque dossier de --results-dirs
  (un dossier plus loin dans la liste l'emporte sur les précédents).

Énergie SpiNNaker par inférence = énergie d'exécution des puces et cœurs actifs / nombre
d'échantillons, séparée en repos (0,35 W par puce active) et dynamique (le reste).
Pour les réseaux seulement émulés (trop gros pour la carte), elle est ESTIMÉE à partir
des cœurs, du temps simulé et des SOP, avec des rapports tirés des runs fiables mesurés
sur la carte (cœurs par puce, énergie dynamique = a × SOP + b × cœurs actifs × temps) :
la colonne energie_spinnaker_type le dit, et la feuille Légende donne le calibrage.

Usage :
    python3 SpiNNaker/build_results_table.py
    python3 SpiNNaker/build_results_table.py --results-dirs results_spinnaker_v5 results_decembre

Écrit resultats_finaux.csv, et resultats_finaux.xlsx (feuilles Résultats, Synthèse,
Légende) si openpyxl est installé.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selection as sel
import spinnaker_energy as energy

IDLE_WATTS_PER_CHIP = 0.35
CORES_PER_BOARD = 700
SYNAPSES_PER_BOARD = 30_000_000
DEFAULT_FACTOR = 30
DEFAULT_CALIBRATION = {
    "coeurs_par_puce": 12.0,
    "coeurs_actifs_par_coeur": 1.09,
    "rapport_temps": 1.0,
    "joules_par_sop": 1.8e-8,
    "watts_par_coeur_actif": 6.6e-4,
}
MIN_AGREEMENT = 90.0
# results_multicartes (10/12) n'y est pas : ses runs ont été faits avec des
# échantillons binarisés et l'ancien dimensionnement des tampons.
DEFAULT_RESULTS_DIRS = (
    "results_spinnaker_v5",
    "results_decembre",
    "results_ambition",
)

COLUMNS = [
    ("jeu", "Jeu de données"),
    ("architecture", "Architecture"),
    ("T", "Pas de temps"),
    ("Vth", "Seuil des neurones"),
    ("categorie", "1 carte, plusieurs cartes, ou ambition (émulation seule)"),
    ("statut", "Où en est ce réglage"),
    ("neurones_modele", "Neurones du modèle (couches cachées et sortie)"),
    ("neurones_spinnaker", "Neurones sur SpiNNaker (avec pooling et entrée)"),
    ("synapses", "Synapses déployées"),
    ("cartes", "Cartes utilisées (mesuré) ou nécessaires (estimé)"),
    ("coeurs", "Cœurs applicatifs"),
    ("puces_actives", "Puces actives (mesuré) ou estimées"),
    ("facteur", "Ralentissement utilisé (time_scale_factor)"),
    ("facteur_necessaire", "Ralentissement minimal pour ne perdre aucun spike"),
    ("precision_test_pct", "Précision sur tout le jeu de test (entraînement)"),
    ("precision_30_pytorch_pct", "Précision PyTorch sur les 30 échantillons"),
    ("precision_carte_pct", "Précision sur la carte (30 échantillons)"),
    ("accord_pct", "Réponses identiques carte / émulation en virgule fixe"),
    ("fiable", "Aucune perte sur la carte"),
    ("pertes_entree", "Paquets d'entrée perdus"),
    ("spikes_tardifs", "Spikes arrivés trop tard"),
    ("sops_par_inference", "Opérations synaptiques par inférence"),
    ("energie_theorique_j", "Énergie théorique par inférence (SOP × 0,9 pJ)"),
    ("energie_spinnaker_j", "Énergie SpiNNaker par inférence (puces et cœurs actifs)"),
    ("energie_spinnaker_type", "mesurée, ou estimée (émulation)"),
    ("energie_repos_j", "Part au repos de l'énergie SpiNNaker"),
    ("energie_dynamique_j", "Part dynamique de l'énergie SpiNNaker"),
    ("temps_par_inference_s", "Durée d'une inférence sur la carte (ralentie)"),
    ("ratio_spinnaker_theorique", "Énergie SpiNNaker / énergie théorique"),
    ("temps_deploiement_s", "Placement, chargement et exécution (s)"),
    ("memoire_go", "Mémoire maximale côté JupyterLab (Go)"),
    ("run_entrainement", "Dossier du run d'entraînement utilisé"),
    ("source", "Dossier de résultats d'où vient la ligne"),
]
FIELDS = [name for name, _ in COLUMNS]


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(result) else result


def key_of(row):
    return row["dataset"], row["architecture"], int(row["T"]), float(row["Vth"])


def read_csv(path):
    path = Path(path)
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_runs(results_dirs):
    """{run_id: (dossier, ligne)} pour la carte et pour l'émulation."""
    board, emulation = {}, {}
    for folder in results_dirs:
        for row in read_csv(Path(folder) / "summary_benchmark.csv"):
            previous = board.get(row["run_id"])
            if (
                row["status"] == "SUCCESS"
                or previous is None
                or (previous[1]["status"] != "SUCCESS")
            ):
                board[row["run_id"]] = (folder, row)
        for row in read_csv(Path(folder) / "summary_emulation.csv"):
            previous = emulation.get(row["run_id"])
            if (
                row["status"] == "EMULATED"
                or previous is None
                or (previous[1]["status"] != "EMULATED")
            ):
                emulation[row["run_id"]] = (folder, row)
    return board, emulation


def stale(row, entry, options, theory):
    """
    Vrai si la ligne de résultats vient d'un autre modèle que celui du plan : autre run
    d'entraînement noté dans model_run, ou, pour une ligne plus ancienne que cette
    colonne, couple (ré)entraîné depuis ("train", "valid_since") ou précision PyTorch
    différente sur les mêmes 30 échantillons.
    """
    model = row.get("model_run") or ""
    if model:
        return bool(entry.get("run_folder")) and model != entry["run_folder"]
    if options.get("valid_since") or options.get("train"):
        return True
    old, new = number(row.get("accuracy_pytorch_pct")), number(theory.get("accuracy"))
    return old is not None and new is not None and abs(old - new) > 0.01


def report_values(folder, row):
    report = energy.find_report(
        Path(folder) / "hardware_reports" / row["dataset"] / row["run_id"]
    )
    return energy.parse_report(report) if report else None


def needed_cores(row):
    """Cœurs de l'émulation, ou ceux qu'annonce un TOO_LARGE."""
    cores = number(row.get("n_cores"))
    if cores:
        return int(cores)
    match = re.search(r"(\d+) cœurs", row.get("error_msg", ""))
    return int(match.group(1)) if match else None


def measured_row(out, folder, row, values, theory_sops):
    n = int(row["total_samples"])
    exec_s = values["exec_time_s"]
    idle = IDLE_WATTS_PER_CHIP * values["n_active_chips"] * exec_s
    total = values["exec_energy_cores_j"]
    reliable = row.get("reliable") == "True"
    agreement = number(row.get("agreement_fixed_point_pct"))
    good = reliable and agreement is not None and agreement >= MIN_AGREEMENT
    out.update(
        statut="carte, fiable" if good else "carte, à vérifier",
        cartes=values["n_boards"],
        puces_actives=values["n_active_chips"],
        precision_carte_pct=row.get("accuracy_pct", ""),
        accord_pct=row.get("agreement_fixed_point_pct", ""),
        fiable=row.get("reliable", ""),
        pertes_entree=row.get("lost_input_packets", ""),
        spikes_tardifs=row.get("late_spikes", ""),
        energie_spinnaker_j=total / n,
        energie_spinnaker_type="mesurée",
        energie_repos_j=idle / n,
        energie_dynamique_j=(total - idle) / n,
        temps_par_inference_s=exec_s / n,
        temps_deploiement_s=row.get("deploy_s", ""),
        source=str(folder),
    )
    cores = number(row.get("n_cores"))
    sim_ms = number(row.get("sim_time_ms"))
    factor = number(row.get("time_scale_factor"))
    measure = {
        "coeurs_par_puce": cores / values["n_active_chips"] if cores else None,
        "coeurs_actifs_par_coeur": values["n_active_cores"] / cores if cores else None,
        "rapport_temps": exec_s / (sim_ms * factor / 1000)
        if sim_ms and factor
        else None,
        "fit": (total - idle, theory_sops * n, values["n_active_cores"] * exec_s)
        if theory_sops
        else None,
    }
    return good, measure


def fit_dynamic(points):
    """Moindres carrés sans constante : dyn = a × sop + b × cœurs·s (None si mal posé)."""
    if len(points) < 3:
        return None
    sxx = sum(x * x for _, x, _ in points)
    syy = sum(y * y for _, _, y in points)
    sxy = sum(x * y for _, x, y in points)
    sdx = sum(d * x for d, x, _ in points)
    sdy = sum(d * y for d, _, y in points)
    det = sxx * syy - sxy * sxy
    if det <= 0:
        return None
    a = (sdx * syy - sdy * sxy) / det
    b = (sdy * sxx - sdx * sxy) / det
    return (a, b) if a >= 0 and b >= 0 else None


def calibrate(measures):
    """Rapports médians des runs fiables mesurés, valeurs de repli sinon."""
    calibration = dict(DEFAULT_CALIBRATION)
    for name in ("coeurs_par_puce", "coeurs_actifs_par_coeur", "rapport_temps"):
        values = [m[name] for m in measures if m[name]]
        if values:
            calibration[name] = statistics.median(values)
    fitted = fit_dynamic([m["fit"] for m in measures if m["fit"]])
    if fitted:
        calibration["joules_par_sop"], calibration["watts_par_coeur_actif"] = fitted
    calibration["runs_de_calibrage"] = len(measures)
    return calibration


def estimate(out, row, theory_sops, calibration):
    """Énergie SpiNNaker estimée pour un réseau seulement émulé."""
    n = int(row["total_samples"])
    cores = needed_cores(row)
    synapses = number(row.get("total_synapses")) or number(out.get("synapses"))
    sim_ms = number(row.get("sim_time_ms"))
    factor = max(DEFAULT_FACTOR, int(number(row.get("needed_time_scale_factor")) or 0))
    if not cores or not sim_ms:
        return
    chips = math.ceil(cores / calibration["coeurs_par_puce"])
    exec_s = sim_ms * factor / 1000 * calibration["rapport_temps"]
    idle = IDLE_WATTS_PER_CHIP * chips * exec_s
    active_cores = cores * calibration["coeurs_actifs_par_coeur"]
    dynamic = calibration["watts_par_coeur_actif"] * active_cores * exec_s
    dynamic += calibration["joules_par_sop"] * (theory_sops or 0.0) * n
    boards = max(
        math.ceil(cores / CORES_PER_BOARD),
        math.ceil((synapses or 0) / SYNAPSES_PER_BOARD),
    )
    out.update(
        cartes=boards,
        puces_actives=chips,
        facteur=factor,
        energie_spinnaker_j=(idle + dynamic) / n,
        energie_spinnaker_type="estimée (émulation)",
        energie_repos_j=idle / n,
        energie_dynamique_j=dynamic / n,
        temps_par_inference_s=exec_s / n,
    )


def build_rows(plan, selection, theoretical, board, emulation):
    theory = {key_of(r): r for r in theoretical}
    rows, pending, calibrations = [], [], []
    for entry in plan:
        if not sel.selected_entry(selection, entry):
            continue
        options = sel.options_of(selection, entry["dataset"], entry["architecture"])
        mode = options.get("spinnaker", "une_carte")
        deployed = sel.entry_point(entry) in sel.deployment_grid(options, selection)
        run = f"{entry['dataset']}_{entry['architecture']}_T{entry['T']}_Vth{entry['Vth']}"
        t = theory.get(key_of(entry), {})
        sops = number(t.get("energie_theorique_sops"))
        out = dict.fromkeys(FIELDS, "")
        out.update(
            jeu=entry["dataset"],
            architecture=entry["architecture"],
            T=int(entry["T"]),
            Vth=float(entry["Vth"]),
            categorie=sel.CATEGORIES[mode],
            statut="pas encore lancé" if deployed else "théorique seulement",
            neurones_modele=t.get("nombre_neurones", ""),
            synapses=t.get("total_synapses", ""),
            precision_test_pct=entry.get("best_acc", ""),
            precision_30_pytorch_pct=t.get("accuracy", ""),
            sops_par_inference=t.get("energie_theorique_sops", ""),
            energie_theorique_j=t.get("energie_theorique_joules", ""),
            run_entrainement=entry.get("run_folder", ""),
        )
        on_board = board.get(run)
        emulated = emulation.get(run)
        outdated = [
            found
            for found in (on_board, emulated)
            if found and stale(found[1], entry, options, t)
        ]
        on_board = None if on_board in outdated else on_board
        emulated = None if emulated in outdated else emulated
        if outdated:
            out["statut"] = "à refaire (résultat d'un ancien modèle)"
        source_row = (on_board or emulated or (None, None))[1]
        if source_row:
            out.update(
                neurones_spinnaker=source_row.get("total_neurons", ""),
                synapses=source_row.get("total_synapses") or out["synapses"],
                coeurs=needed_cores(source_row) or "",
                facteur=source_row.get("time_scale_factor", ""),
                facteur_necessaire=source_row.get("needed_time_scale_factor", ""),
                memoire_go=source_row.get("peak_ram_gb", ""),
            )
        values = None
        if on_board and on_board[1]["status"] == "SUCCESS":
            values = report_values(*on_board)
        if values:
            good, calibration = measured_row(
                out, on_board[0], on_board[1], values, sops
            )
            if good:
                calibrations.append(calibration)
        elif emulated and emulated[1]["status"] in ("EMULATED", "TOO_LARGE"):
            out.update(
                statut="émulation"
                if emulated[1]["status"] == "EMULATED"
                else "trop grand pour le budget",
                source=str(emulated[0]),
            )
            pending.append((out, emulated[1], sops))
        elif on_board:
            out.update(
                statut=f"carte : {on_board[1]['status']}", source=str(on_board[0])
            )
        rows.append(out)

    calibration = calibrate(calibrations)
    for out, row, sops in pending:
        estimate(out, row, sops, calibration)
    for out in rows:
        theoretical_j = number(out["energie_theorique_j"])
        spinnaker_j = number(out["energie_spinnaker_j"])
        if theoretical_j and spinnaker_j:
            out["ratio_spinnaker_theorique"] = spinnaker_j / theoretical_j
    rows.sort(key=lambda r: (r["jeu"], r["architecture"], r["T"], r["Vth"]))
    return rows, calibration


def summary_rows(rows):
    """Une ligne par couple (jeu, architecture)."""
    groups = {}
    for row in rows:
        groups.setdefault((row["jeu"], row["architecture"]), []).append(row)
    summary = []
    for (dataset, architecture), group in sorted(groups.items()):
        best = max(group, key=lambda r: number(r["precision_test_pct"]) or -1)
        spinnaker = [number(r["energie_spinnaker_j"]) for r in group]
        spinnaker = [v for v in spinnaker if v]
        theory = [number(r["energie_theorique_j"]) for r in group]
        theory = [v for v in theory if v]
        summary.append(
            {
                "jeu": dataset,
                "architecture": architecture,
                "categorie": group[0]["categorie"],
                "reglages": len(group),
                "sur_carte_fiables": sum(r["statut"] == "carte, fiable" for r in group),
                "emules": sum(r["statut"] == "émulation" for r in group),
                "neurones_modele": group[0]["neurones_modele"],
                "cartes_max": max((number(r["cartes"]) or 0 for r in group), default=0)
                or "",
                "meilleure_precision_test_pct": best["precision_test_pct"],
                "reglage_meilleure_precision": f"T{best['T']} Vth{best['Vth']}",
                "energie_theorique_min_j": min(theory) if theory else "",
                "energie_theorique_max_j": max(theory) if theory else "",
                "energie_spinnaker_min_j": min(spinnaker) if spinnaker else "",
                "energie_spinnaker_max_j": max(spinnaker) if spinnaker else "",
            }
        )
    return summary


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def cell_value(value):
    """Nombre quand la valeur en est un (les CSV donnent du texte), texte sinon."""
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            result = number(value)
            return value if result is None else result
    return value


def write_xlsx(path, rows, summary, calibration):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font
    except ImportError:
        return False
    book = Workbook()
    sheets = [
        ("Résultats", FIELDS, rows),
        ("Synthèse", list(summary[0]) if summary else [], summary),
    ]
    for index, (title, fields, data) in enumerate(sheets):
        sheet = book.active if index == 0 else book.create_sheet()
        sheet.title = title
        sheet.append(fields)
        for cell in sheet[1]:
            cell.font = Font(name="Arial", bold=True)
        for row in data:
            sheet.append([cell_value(row.get(field, "")) for field in fields])
        sheet.freeze_panes = "C2"
        for column, field in zip(sheet.columns, fields):
            for cell in column[1:]:
                cell.font = Font(name="Arial")
                if "energie" in field and isinstance(cell.value, float):
                    cell.number_format = "0.000E+00"
            sheet.column_dimensions[column[0].column_letter].width = max(
                12, min(40, len(field) + 2)
            )
    legend = book.create_sheet("Légende")
    legend.append(["Colonne", "Signification"])
    for name, meaning in COLUMNS:
        legend.append([name, meaning])
    legend.append([])
    legend.append(["Calibrage des estimations", ""])
    for name, value in calibration.items():
        legend.append([name, value])
    for row in legend.iter_rows():
        for cell in row:
            cell.font = Font(name="Arial", bold=cell.row == 1)
    legend.column_dimensions["A"].width = 32
    legend.column_dimensions["B"].width = 70
    book.save(path)
    return True


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plan", type=Path, default=Path("spinnaker_plan.json"))
    parser.add_argument("--selection", type=Path, default=sel.SELECTION_FILE)
    parser.add_argument(
        "--theoretical", type=Path, default=Path("theoretical_energy_results.csv")
    )
    parser.add_argument(
        "--results-dirs",
        nargs="+",
        type=Path,
        default=[Path(d) for d in DEFAULT_RESULTS_DIRS],
    )
    parser.add_argument("--output", type=Path, default=Path("resultats_finaux"))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    selection = sel.load(args.selection)
    with open(args.plan, encoding="utf-8") as f:
        plan = json.load(f)
    board, emulation = load_runs([d for d in args.results_dirs if d.is_dir()])
    rows, calibration = build_rows(
        plan, selection, read_csv(args.theoretical), board, emulation
    )
    summary = summary_rows(rows)

    csv_path = args.output.with_suffix(".csv")
    write_csv(csv_path, FIELDS, rows)
    write_csv(
        args.output.with_name(args.output.name + "_synthese.csv"),
        list(summary[0]) if summary else [],
        summary,
    )
    counts = {}
    for row in rows:
        counts[row["statut"]] = counts.get(row["statut"], 0) + 1
    print(f"{len(rows)} réglages -> {csv_path}")
    for status, count in sorted(counts.items()):
        print(f"  {status:<28} {count}")
    print(
        "Calibrage des estimations :",
        {k: float(f"{v:.4g}") for k, v in calibration.items()},
    )
    xlsx_path = args.output.with_suffix(".xlsx")
    if write_xlsx(xlsx_path, rows, summary, calibration):
        print(f"Tableur : {xlsx_path}")
    else:
        print(
            "[*] openpyxl absent : pas de .xlsx (pip install openpyxl), le CSV suffit."
        )


if __name__ == "__main__":
    main()
