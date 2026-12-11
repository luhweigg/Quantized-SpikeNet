import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("spikingjelly")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "SpiNNaker"))

import spinnaker_faithful_eval as faithful


def test_a_core_receives_every_spike_of_a_connected_source_core():
    # 4 entrées sur un seul cœur source ; la couche 1 a 2 neurones par cœur.
    # Le cœur 0 de la couche 1 n'est relié qu'à l'entrée 0, le cœur 1 qu'à l'entrée 3,
    # mais chacun reçoit les 4 spikes du cœur d'entrée (plus le spike de biais).
    spec = {
        "populations": [{"size": 4}, {"size": 4}, {"size": 4}],
        "projections": [
            {"pre": 0, "post": 1, "conns": np.array([[0, 0, 1.0], [3, 2, 1.0]])},
            {"pre": 1, "post": 2, "conns": np.array([[0, 0, 1.0]])},
        ],
    }
    spikes = {
        0: torch.ones(1, 1, 4, dtype=torch.float64),
        1: torch.tensor([[[1.0, 1.0, 0.0, 1.0]]], dtype=torch.float64),
    }
    routed = faithful.routed_packets(spec, spikes, {1: 2, 2: 2})
    assert routed == {1: 5.0, 2: 3.0}


def test_buffers_follow_routed_packets():
    sizes, too_small = faithful.spike_buffer_sizes({1: 1000.0, 2: 3.0})
    assert sizes == {1: 2048, 2: 256} and too_small == []
