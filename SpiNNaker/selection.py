"""
Lecture de spinnaker_selection.json, partagée par retrain_selection.py,
pack_for_sands.py, campagne_sands.py et build_results_table.py.

Pour chaque couple (jeu, architecture) :
- `grid` : les (T, Vth) entraînés et évalués (par défaut, la grille complète) ;
- `spinnaker` : "une_carte" (grille complète sur 1 carte), "multicartes" (grille
  réduite sur `boards` cartes) ou "emulation" (grille réduite, émulation seule) ;
- `train`, `priority`, `valid_since`, `physical_batch`, `effective_batch` : voir
  retrain_selection.py.
"""

from __future__ import annotations

import json
from pathlib import Path

SELECTION_FILE = Path("spinnaker_selection.json")
FULL_GRID = {"T": [4, 8, 16, 32], "Vth": [0.5, 1.0, 1.5]}
DEFAULT_REDUCED_GRID = {"T": [4, 16], "Vth": [1.0]}
MODES = ("une_carte", "multicartes", "emulation")
CATEGORIES = {
    "une_carte": "1 carte",
    "multicartes": "plusieurs cartes",
    "emulation": "ambition (émulation)",
}


def load(path=SELECTION_FILE):
    """Le fichier entier : `datasets` et `reduced_grid`."""
    with open(path, encoding="utf-8") as f:
        selection = json.load(f)
    for dataset, architectures in selection["datasets"].items():
        for architecture, options in architectures.items():
            mode = options.get("spinnaker", "une_carte")
            if mode not in MODES:
                raise ValueError(f"{dataset} {architecture} : mode inconnu « {mode} »")
    return selection


def pairs(selection):
    """(jeu, architecture, options), dans l'ordre du fichier."""
    return [
        (dataset, architecture, options)
        for dataset, architectures in selection["datasets"].items()
        for architecture, options in architectures.items()
    ]


def options_of(selection, dataset, architecture):
    """Options du couple, ou None s'il n'est pas sélectionné."""
    return selection["datasets"].get(dataset, {}).get(architecture)


def _points(grid):
    return [(int(t), float(v)) for t in grid["T"] for v in grid["Vth"]]


def grid(options):
    """(T, Vth) entraînés et évalués pour ce couple."""
    return _points(options.get("grid", FULL_GRID))


def deployment_grid(options, selection):
    """(T, Vth) envoyés sur la carte (ou émulés) pour ce couple."""
    points = grid(options)
    if options.get("spinnaker", "une_carte") == "une_carte":
        return points
    reduced = set(_points(selection.get("reduced_grid", DEFAULT_REDUCED_GRID)))
    return [p for p in points if p in reduced]


def entry_point(entry):
    return int(entry["T"]), float(entry["Vth"])


def selected_entry(selection, entry):
    """Vrai si l'entrée du plan appartient à un couple sélectionné et à sa grille."""
    options = options_of(selection, entry["dataset"], entry["architecture"])
    return options is not None and entry_point(entry) in grid(options)
