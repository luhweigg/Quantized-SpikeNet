"""
Diagnostic des poids et des échantillons de Ceolini et CIFAR10-DVS sur SANDS.

Pour chaque run du plan : date des poids, époque et meilleure précision enregistrées
pendant l'entraînement, date et forme des échantillons, précision PyTorch sur les
30 échantillons, précision du calcul théorique, répartition des labels et des
prédictions. Attendu : precision_pytorch = precision_theorique partout.

Résultats écrits dans diagnostic_sands.csv, à la racine du dépôt, après chaque run.
Lancer depuis le notebook, dans une cellule :
    %run SpiNNaker/diagnostic_sands.py                              # tous les jeux du plan
    %run SpiNNaker/diagnostic_sands.py ceolini_gestures cifar10_dvs # seulement ceux-là
"""

import collections
import csv
import datetime
import json
import os
import sys
from pathlib import Path

if not os.path.exists("spinnaker_plan.json") and os.path.exists(
    "../spinnaker_plan.json"
):
    os.chdir("..")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import theoretical_energy_eval as tee
import torch
from spikingjelly.activation_based import functional

OUTPUT = "diagnostic_sands.csv"
COLUMNS = [
    "run_id",
    "date_poids",
    "epoque",
    "best_acc_entrainement",
    "date_echantillons",
    "forme_entree",
    "evenements_par_echantillon",
    "precision_pytorch",
    "precision_theorique",
    "labels",
    "predits",
    "erreur",
]


def date_of(path):
    stamp = datetime.datetime.fromtimestamp(
        os.path.getmtime(path), tz=datetime.timezone.utc
    )
    return stamp.strftime("%Y-%m-%d %H:%M UTC")


def counts(values):
    return " ".join(f"{k}:{v}" for k, v in sorted(collections.Counter(values).items()))


def load_checkpoint(path):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    return checkpoint if isinstance(checkpoint, dict) else {}


def theoretical_accuracies():
    if not os.path.exists("theoretical_energy_results.csv"):
        return {}
    with open("theoretical_energy_results.csv", newline="", encoding="utf-8") as f:
        return {
            (r["dataset"], r["architecture"], int(r["T"]), float(r["Vth"])): r[
                "accuracy"
            ]
            for r in csv.DictReader(f)
        }


def diagnose(entry, get_model, theoretical):
    row = {"run_id": tee.run_id_of(entry)}
    here = Path(".")

    weights = tee.resolve_path(entry["weights_path"], here)
    checkpoint = load_checkpoint(weights)
    best = checkpoint.get("best_acc", "")
    row.update(
        date_poids=date_of(weights),
        epoque=checkpoint.get("epoch", ""),
        best_acc_entrainement=round(best, 2) if isinstance(best, float) else best,
    )

    with open(tee.resolve_path(entry["metadata_path"], here), encoding="utf-8") as f:
        metadata = json.load(f)
    shape = [int(s) for s in metadata["spatial_shape"]]
    samples = [tee.resolve_path(p, here) for p in entry["samples"]]
    x, labels = tee.load_batch(
        samples, int(entry["T"]), shape, float(metadata.get("time_step_ms", 1.0))
    )
    row.update(
        date_echantillons=date_of(samples[0]),
        forme_entree="x".join(str(s) for s in shape),
        evenements_par_echantillon=round(x.sum().item() / len(samples)),
    )

    model = get_model(
        entry["architecture"], entry["dataset"], v_threshold=float(entry["Vth"])
    )
    model.load_state_dict(tee.load_state_dict(weights), strict=True)
    model.eval()
    predicted = []
    with torch.no_grad():
        for first in range(0, x.shape[1], 10):
            predicted.append(model(x[:, first : first + 10]).argmax(dim=1))
            functional.reset_net(model)
    predicted = torch.cat(predicted)

    key = (
        entry["dataset"],
        entry["architecture"],
        int(entry["T"]),
        float(entry["Vth"]),
    )
    row.update(
        precision_pytorch=round(100.0 * (predicted == labels).float().mean().item(), 2),
        precision_theorique=theoretical.get(key, ""),
        labels=counts(labels.tolist()),
        predits=counts(predicted.tolist()),
    )
    return row


def main():
    with open("spinnaker_plan.json", encoding="utf-8") as f:
        plan = json.load(f)
    wanted = set(sys.argv[1:])
    entries = [e for e in plan if not wanted or e["dataset"] in wanted]
    if not entries:
        sys.exit(f"Aucun run du plan pour : {', '.join(sorted(wanted))}")

    get_model = tee.resolve_model_factory()
    theoretical = theoretical_accuracies()
    rows = []
    for index, entry in enumerate(entries, 1):
        try:
            row = diagnose(entry, get_model, theoretical)
        except Exception as exc:  # noqa: BLE001
            row = {
                "run_id": tee.run_id_of(entry),
                "erreur": f"{type(exc).__name__}: {exc}",
            }
        rows.append(row)
        with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        print(
            f"[{index}/{len(entries)}] {row['run_id']} : "
            f"pytorch={row.get('precision_pytorch', '-')} "
            f"{row.get('erreur', '')}",
            flush=True,
        )
    print(f"\nRésultats dans {os.path.abspath(OUTPUT)}")


main()
