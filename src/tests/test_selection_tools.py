import csv
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

import retrain_selection as rs

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "SpiNNaker"))

import build_results_table as table
import campagne_sands as campaign
import pack_for_sands as pack
import selection as sel


def make_run(root, dataset, name, finished=False, checkpoint=True):
    run = root / dataset / name
    run.mkdir(parents=True)
    if checkpoint:
        (run / "checkpoint_latest.pth").write_bytes(b"x")
    if finished:
        (run / f"{dataset}_quantized.pth").write_bytes(b"x")
    return run


def selection_of(datasets, reduced=None):
    return {
        "datasets": datasets,
        "reduced_grid": reduced or {"T": [4, 16], "Vth": [1.0]},
    }


def entry(dataset="d", architecture="A", t=4, vth=1.0, **extra):
    return {
        "dataset": dataset,
        "architecture": architecture,
        "T": t,
        "Vth": vth,
        **extra,
    }


# --- spinnaker_selection.json ------------------------------------------------


def test_selection_file_is_consistent_with_configs():
    selection = sel.load(PROJECT_ROOT / "spinnaker_selection.json")
    per_dataset = {}
    for dataset, architecture, options in sel.pairs(selection):
        config = json.loads((PROJECT_ROOT / "configs" / f"{dataset}.json").read_text())
        assert architecture in config["architectures"], (dataset, architecture)
        assert dataset in rs.SAFE_PHYSICAL_BATCH
        assert not architecture.startswith("SpikingResNet")
        if options.get("spinnaker") in ("multicartes", "emulation"):
            assert int(options["boards"]) >= 1
        per_dataset[dataset] = per_dataset.get(dataset, 0) + 1
    assert set(per_dataset.values()) == {2}, per_dataset


def test_grids_and_deployment_grids():
    selection = selection_of(
        {
            "d": {
                "A": {"spinnaker": "une_carte"},
                "B": {"spinnaker": "multicartes", "boards": 4},
                "C": {
                    "grid": {"T": [4, 8], "Vth": [1.0, 1.5]},
                    "spinnaker": "emulation",
                },
            }
        }
    )
    a, b, c = (sel.options_of(selection, "d", x) for x in "ABC")
    assert len(sel.grid(a)) == 12 and sel.deployment_grid(a, selection) == sel.grid(a)
    assert sel.deployment_grid(b, selection) == [(4, 1.0), (16, 1.0)]
    assert sel.grid(c) == [(4, 1.0), (4, 1.5), (8, 1.0), (8, 1.5)]
    assert sel.deployment_grid(c, selection) == [(4, 1.0)]
    assert sel.selected_entry(selection, entry(architecture="C", t=8, vth=1.5))
    assert not sel.selected_entry(selection, entry(architecture="C", t=16))
    assert not sel.selected_entry(selection, entry(architecture="Z"))


def test_unknown_mode_is_refused(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps(selection_of({"d": {"A": {"spinnaker": "carte"}}})))
    with pytest.raises(ValueError):
        sel.load(path)


# --- retrain_selection.py ------------------------------------------------------


def test_training_pairs_follow_priority_and_filters():
    selection = selection_of(
        {
            "a": {"X": {"train": True, "priority": 2}, "Y": {}},
            "b": {"Z": {"train": True, "priority": 1}},
        }
    )
    assert [(d, a) for d, a, _ in rs.training_pairs(selection)] == [
        ("b", "Z"),
        ("a", "X"),
    ]
    assert [(d, a) for d, a, _ in rs.training_pairs(selection, only=["a"])] == [
        ("a", "X")
    ]
    assert [(d, a) for d, a, _ in rs.training_pairs(selection, max_priority=1)] == [
        ("b", "Z")
    ]


def test_decide_skips_resumes_trains_and_ignores_old_runs(tmp_path):
    prefix = "run_CompactSpikingCNN_T4_Vth1.0_"
    make_run(tmp_path, "edat24", prefix + "20261201_100000", finished=True)
    options = {"valid_since": "20261210"}
    action, run, too_old = rs.decide(
        "edat24", "CompactSpikingCNN", 4, 1.0, options, tmp_path
    )
    assert action == "train" and run is None and len(too_old) == 1

    partial = make_run(tmp_path, "edat24", prefix + "20261211_090000")
    action, run, _ = rs.decide("edat24", "CompactSpikingCNN", 4, 1.0, options, tmp_path)
    assert (action, run) == ("resume", partial)

    done = make_run(tmp_path, "edat24", prefix + "20261211_120000", finished=True)
    action, run, _ = rs.decide("edat24", "CompactSpikingCNN", 4, 1.0, options, tmp_path)
    assert (action, run) == ("skip", done)

    make_run(
        tmp_path, "edat24", "run_CompactSpikingCNN_T16_Vth0.5_20261211_120000", True
    )
    action, _, _ = rs.decide("edat24", "CompactSpikingCNN", 4, 0.5, {}, tmp_path)
    assert action == "train"


def test_tasks_follow_the_pair_grid(tmp_path):
    selection = selection_of(
        {"d": {"A": {"train": True, "grid": {"T": [4, 16], "Vth": [1.0]}}}}
    )
    tasks = rs.build_tasks(selection, tmp_path)
    assert [(t["T"], t["Vth"]) for t in tasks] == [(4, 1.0), (16, 1.0)]


def test_batch_plan_matches_massive_sweep_and_overrides():
    assert rs.batch_plan("cifar10_dvs", "SpikingVGG8", 16, {}) == (16, 4)
    assert rs.batch_plan("cifar10_dvs", "CompactSpikingCNN", 32, {}) == (32, 2)
    edat = {"physical_batch": 16, "effective_batch": 16}
    assert rs.batch_plan("edat24", "SpikingVGG4", 16, edat) == (8, 2)
    assert rs.batch_plan("edat24", "CompactSpikingCNN", 4, edat) == (16, 1)


def test_training_command_resume_and_wandb(tmp_path):
    command = rs.training_command(
        "dvs_gesture_32", "CompactSpikingCNN", 8, 1.5, {}, tmp_path, wandb=True
    )
    assert command[1] == "main.py"
    assert command[command.index("--dataset") + 1] == "dvs_gesture_32"
    assert command[command.index("--v_threshold") + 1] == "1.5"
    assert command[command.index("--resume") + 1] == str(tmp_path)
    assert command[-1] == "--use_wandb"


def test_archive_invalid_moves_every_old_run_of_the_pair(tmp_path):
    saved, invalid = tmp_path / "saved", tmp_path / "invalid"
    old_in_grid = make_run(
        saved, "n", "run_SpikingVGG8_T4_Vth1.0_20261101_000000", True
    )
    old_out_of_grid = make_run(
        saved, "n", "run_SpikingVGG8_T8_Vth0.5_20261101_000000", True
    )
    recent = make_run(saved, "n", "run_SpikingVGG8_T4_Vth1.0_20261211_200000", True)
    other_arch = make_run(saved, "n", "run_SpikingVGG5_T4_Vth1.0_20261101_000000", True)
    selection = selection_of(
        {
            "n": {
                "SpikingVGG8": {
                    "train": True,
                    "valid_since": "20261211",
                    "grid": {"T": [4], "Vth": [1.0]},
                }
            }
        }
    )
    assert rs.archive_invalid(selection, saved, invalid) == 2
    assert not old_in_grid.exists() and not old_out_of_grid.exists()
    assert recent.exists() and other_arch.exists()
    assert (invalid / "n" / old_out_of_grid.name).is_dir()


def test_unknown_dataset_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(PROJECT_ROOT)
    with pytest.raises(SystemExit):
        rs.main(["--only", "pas_un_jeu", "--dry-run", "--saved-dir", str(tmp_path)])


# --- pack_for_sands.py -----------------------------------------------------------


def test_filter_plan_missing_entries_and_csv():
    selection = selection_of({"d": {"A": {"grid": {"T": [4, 16], "Vth": [1.0]}}}})
    plan = [entry(), entry(architecture="B"), entry(t=8)]
    kept = pack.filter_plan(plan, selection)
    assert kept == plan[:1]
    assert pack.missing_entries(kept, selection) == [("d", "A", 16, 1.0)]

    text = (
        "dataset,architecture,T,Vth,accuracy\nd,A,4,1.0,90\nd,B,4,1.0,50\nd,A,8,1.0,1\n"
    )
    rows = list(csv.DictReader(io.StringIO(pack.filter_csv_text(text, selection))))
    assert [(r["architecture"], r["T"]) for r in rows] == [("A", "4")]
    assert pack.filter_csv_text("x,y\n1,2\n", selection) == "x,y\n1,2\n"


def test_pack_dataset_and_plan_contents(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in (
        "spinnaker_models/d/A_T4_Vth1.0.pth",
        "spinnaker_data/d/T_4/metadata.json",
    ):
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        Path(name).write_text("x")
    Path("spinnaker_data/d/T_4/sample_00.json").write_text("{}")
    item = entry(
        weights_path="spinnaker_models/d/A_T4_Vth1.0.pth",
        metadata_path="spinnaker_data/d/T_4/metadata.json",
        samples=["spinnaker_data/d/T_4/sample_00.json"],
    )
    out = tmp_path / "out"
    out.mkdir()
    archive = pack.pack_dataset(
        "d", [item, dict(item, Vth=0.5)], out, full_checkpoints=True
    )
    with tarfile.open(archive) as t:
        assert sorted(t.getnames()) == sorted(
            [item["weights_path"], item["metadata_path"], *item["samples"]]
        )
    Path("configs").mkdir()
    Path("configs/d.json").write_text("{}")
    Path("spinnaker_selection.json").write_text("{}")
    plan_archive = pack.pack_plan([item], selection_of({"d": {"A": {}}}), out)
    with tarfile.open(plan_archive) as t:
        names = t.getnames()
        assert json.load(t.extractfile("spinnaker_plan.json")) == [item]
    assert "configs/d.json" in names and "spinnaker_selection.json" in names
    assert "SpiNNaker/campagne_sands.py" in names and "SpiNNaker/selection.py" in names


# --- campagne_sands.py ---------------------------------------------------------


def test_campaign_jobs_order_and_skip(tmp_path):
    selection = selection_of(
        {
            "d": {
                "A": {"spinnaker": "une_carte"},
                "B": {"spinnaker": "multicartes", "boards": 8},
            },
            "e": {"C": {"spinnaker": "multicartes", "boards": 2}},
        }
    )
    plan = [
        entry(architecture=a, t=t, vth=v)
        for a in "AB"
        for t in (4, 8, 16, 32)
        for v in (0.5, 1.0, 1.5)
    ]
    plan += [entry(dataset="e", architecture="C", t=t) for t in (4, 16)]
    assert [len(ids) for _, _, ids in campaign.jobs(plan, selection, "une_carte")] == [
        12
    ]
    multi = campaign.jobs(plan, selection, "multicartes")
    assert [(pair, boards) for pair, boards, _ in multi] == [
        (("e", "C"), 2),
        (("d", "B"), 8),
    ]
    assert multi[1][2] == ["d_B_T4_Vth1.0", "d_B_T16_Vth1.0"]

    (tmp_path / "summary_benchmark.csv").write_text(
        "run_id,status,reliable,model_run,accuracy_pytorch_pct\n"
        "d_B_T4_Vth1.0,SUCCESS,True,run_new,50\n"
        "d_B_T16_Vth1.0,SUCCESS,False,run_new,50\n"
        "d_B_T8_Vth1.0,SUCCESS,True,run_old,50\n"
        "d_A_T4_Vth1.0,SUCCESS,True,,80.0\n"
    )
    done = campaign.done_runs(tmp_path, emulation=False)
    assert sorted(done) == ["d_A_T4_Vth1.0", "d_B_T4_Vth1.0", "d_B_T8_Vth1.0"]
    models = {
        "d_B_T4_Vth1.0": "run_new",
        "d_B_T8_Vth1.0": "run_new",
        "d_A_T4_Vth1.0": "r",
    }
    assert campaign.is_done("d_B_T4_Vth1.0", done, models)
    assert not campaign.is_done("d_B_T8_Vth1.0", done, models)  # ancien modèle
    assert campaign.is_done("d_A_T4_Vth1.0", done, models)  # ligne d'avant model_run
    assert not campaign.is_done("d_A_T4_Vth1.0", done, models, keeps_old=False)
    assert campaign.is_done("d_A_T4_Vth1.0", done, models, accuracy="80")
    assert not campaign.is_done("d_A_T4_Vth1.0", done, models, accuracy="76.67")
    assert campaign.keeps_old_results({})
    assert not campaign.keeps_old_results({"train": True})
    assert not campaign.keeps_old_results({"valid_since": "20261210"})
    assert not campaign.is_done("d_B_T16_Vth1.0", done, models)
    args = campaign.arguments("emulation", 32, tmp_path, ["x"])
    assert args[:6] == [
        "--emulate",
        "--time-scale-factor",
        "30",
        "--n-boards",
        "32",
        "--results-dir",
    ]


# --- build_results_table.py ----------------------------------------------------

REPORT = """Simulation used 4 boards, in 1 frames made up of 192 chips
Simulation cores used: 2000 in total, 1600 actively on 100 chips
Simulation execution time: 30.0 seconds
Simulation execution energy: 5000.0 Joules
Simulation execution energy (active chips and cores only): 1110.0 Joules
Simulation execution energy (ignoring frame power): 2000.0 Joules
Total energy: 900000.0 Joules
"""


def summary_line(**values):
    return dict(values)


def test_results_table_measured_and_estimated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    selection = selection_of(
        {
            "d": {
                "A": {"spinnaker": "multicartes", "boards": 4},
                "B": {"spinnaker": "emulation", "boards": 32},
            }
        }
    )
    plan = [
        entry(best_acc=88.5, run_folder="run_A"),
        entry(architecture="B", best_acc=40.0),
    ]
    theory = [
        {
            "dataset": "d",
            "architecture": "A",
            "T": "4",
            "Vth": "1.0",
            "nombre_neurones": "1000",
            "total_synapses": "5000000",
            "accuracy": "90",
            "energie_theorique_sops": "1000000",
            "energie_theorique_joules": "9e-07",
        },
        {
            "dataset": "d",
            "architecture": "B",
            "T": "4",
            "Vth": "1.0",
            "nombre_neurones": "9000",
            "total_synapses": "100000000",
            "accuracy": "40",
            "energie_theorique_sops": "2000000",
            "energie_theorique_joules": "1.8e-06",
        },
    ]
    results = tmp_path / "res"
    report_dir = results / "hardware_reports" / "d" / "d_A_T4_Vth1.0"
    report_dir.mkdir(parents=True)
    (report_dir / "energy_report_1.rpt").write_text(REPORT)
    board = {
        "d_A_T4_Vth1.0": (
            results,
            summary_line(
                run_id="d_A_T4_Vth1.0",
                dataset="d",
                architecture="A",
                T="4",
                Vth="1.0",
                status="SUCCESS",
                reliable="True",
                agreement_fixed_point_pct="100.0",
                accuracy_pct="90.0",
                total_samples="30",
                n_cores="1500",
                sim_time_ms="1000.0",
                time_scale_factor="30",
                lost_input_packets="0",
                late_spikes="0",
            ),
        )
    }
    emulation = {
        "d_B_T4_Vth1.0": (
            results,
            summary_line(
                run_id="d_B_T4_Vth1.0",
                dataset="d",
                architecture="B",
                T="4",
                Vth="1.0",
                status="EMULATED",
                total_samples="30",
                n_cores="3000",
                sim_time_ms="2000.0",
                total_synapses="100000000",
                needed_time_scale_factor="20",
            ),
        )
    }

    rows, calibration = table.build_rows(plan, selection, theory, board, emulation)
    measured, estimated = rows
    assert measured["statut"] == "carte, fiable"
    assert measured["energie_spinnaker_type"] == "mesurée"
    assert measured["energie_spinnaker_j"] == pytest.approx(1110.0 / 30)
    assert measured["energie_repos_j"] == pytest.approx(0.35 * 100 * 30 / 30)
    assert measured["energie_dynamique_j"] == pytest.approx((1110.0 - 1050.0) / 30)
    assert measured["precision_test_pct"] == 88.5
    # un seul run mesuré : rapports médians recalculés, ajustement dynamique par défaut
    assert calibration["coeurs_par_puce"] == pytest.approx(15.0)
    assert calibration["coeurs_actifs_par_coeur"] == pytest.approx(1600 / 1500)
    assert calibration["rapport_temps"] == pytest.approx(1.0)
    assert calibration["joules_par_sop"] == table.DEFAULT_CALIBRATION["joules_par_sop"]

    assert estimated["statut"] == "émulation"
    assert estimated["energie_spinnaker_type"] == "estimée (émulation)"
    assert estimated["cartes"] == 5  # max(3000 / 700, 100 M / 30 M) arrondis au-dessus
    assert estimated["puces_actives"] == 200
    seconds = 2000 * 30 / 1000
    idle = 0.35 * 200 * seconds
    dynamic = (
        table.DEFAULT_CALIBRATION["watts_par_coeur_actif"]
        * 3000
        * 1600
        / 1500
        * seconds
        + table.DEFAULT_CALIBRATION["joules_par_sop"] * 2_000_000 * 30
    )
    assert estimated["energie_spinnaker_j"] == pytest.approx((idle + dynamic) / 30)

    summary = table.summary_rows(rows)
    assert [s["architecture"] for s in summary] == ["A", "B"]
    assert summary[0]["sur_carte_fiables"] == 1 and summary[1]["emules"] == 1


def test_results_table_marks_pending_and_too_large():
    selection = selection_of({"d": {"A": {"spinnaker": "emulation", "boards": 32}}})
    rows, _ = table.build_rows([entry(t=8)], selection, [], {}, {})
    assert rows[0]["statut"] == "théorique seulement"  # hors de la grille réduite
    rows, _ = table.build_rows(
        [entry(), entry(t=16)],
        selection,
        [],
        {},
        {
            "d_A_T16_Vth1.0": (
                "res",
                summary_line(
                    run_id="d_A_T16_Vth1.0",
                    dataset="d",
                    architecture="A",
                    status="TOO_LARGE",
                    total_samples="30",
                    error_msg="TooLarge: 30000 cœurs nécessaires au facteur 30",
                ),
            )
        },
    )
    assert [r["statut"] for r in rows] == [
        "pas encore lancé",
        "trop grand pour le budget",
    ]
    assert rows[1]["coeurs"] == 30000


def test_nepic_voxels_become_two_count_channels():
    torch = pytest.importorskip("torch")
    from src.data_loaders.nepic_kitchens_loader import voxels_to_counts

    voxels = torch.tensor([[[1.4, -2.6], [0.0, 3.5]]])
    counts = voxels_to_counts(voxels)
    assert counts.shape == (1, 2, 2, 2)
    assert counts[0, 0].tolist() == [[1.0, 0.0], [0.0, 4.0]]
    assert counts[0, 1].tolist() == [[0.0, 3.0], [0.0, 0.0]]
    assert counts.min() >= 0


def test_results_of_an_older_model_are_not_used():
    selection = selection_of(
        {"d": {"A": {}, "B": {"valid_since": "20261210"}, "C": {}}}
    )
    plan = [
        entry(architecture="A", run_folder="run_new"),
        entry(architecture="B", run_folder="run_new"),
        entry(architecture="C", run_folder="run_new"),
    ]
    theory = [
        {
            "dataset": "d",
            "architecture": "C",
            "T": "4",
            "Vth": "1.0",
            "accuracy": "80.0",
        }
    ]
    board = {
        "d_A_T4_Vth1.0": ("res", summary_line(status="SUCCESS", model_run="run_old")),
        "d_B_T4_Vth1.0": ("res", summary_line(status="SUCCESS")),
        "d_C_T4_Vth1.0": (
            "res",
            summary_line(status="SUCCESS", accuracy_pytorch_pct="70.0"),
        ),
    }
    rows, _ = table.build_rows(plan, selection, theory, board, {})
    assert {r["statut"] for r in rows} == {"à refaire (résultat d'un ancien modèle)"}


def test_dynamic_energy_fit_recovers_known_coefficients():
    points = [
        (2e-8 * x + 7e-4 * y, x, y) for x, y in [(1e9, 3e4), (5e8, 2e4), (2e9, 1e4)]
    ]
    a, b = table.fit_dynamic(points)
    assert a == pytest.approx(2e-8) and b == pytest.approx(7e-4)
    assert table.fit_dynamic(points[:2]) is None
