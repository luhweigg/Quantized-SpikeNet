import h5py
import numpy as np

from src.data_loaders.edat24_loader import EDAT24
from src.data_loaders.stemnist_loader import STEMNIST


def test_edat24_reads_events_stored_as_rows(tmp_path):
    n_events = 500
    events = np.stack(
        [
            np.arange(n_events) % 240,
            (np.arange(n_events) * 7) % 180,
            np.arange(n_events) * 100,
            np.arange(n_events) % 2,
        ]
    ).astype(np.int32)
    (tmp_path / "pick").mkdir()
    np.save(tmp_path / "pick" / "pick_1_events.npy", events)

    frames, label = EDAT24(str(tmp_path), time_steps=8)[0]

    assert frames.shape == (8, 2, 64, 64)
    assert label == 1
    assert frames.sum().item() == n_events
    assert frames[:, 1].sum().item() == (events[3] > 0).sum()


def test_stemnist_reads_spike_table(tmp_path):
    spikes = np.zeros(
        6, dtype=[("timestamp", "<f4"), ("taxel_id", "<i4"), ("polarity", "<i2")]
    )
    spikes["timestamp"] = np.linspace(0.1, 0.6, 6)
    spikes["taxel_id"] = [0, 17, 34, 51, 68, 300]
    spikes["polarity"] = [1, -1, 1, -1, 1, 1]
    (tmp_path / "1").mkdir()
    with h5py.File(tmp_path / "1" / "AT_1_1_spikes.h5", "w") as f:
        f.create_dataset("spikes", data=spikes)

    frames, label = STEMNIST(str(tmp_path), time_steps=4)[0]

    assert frames.shape == (4, 2, 16, 16)
    assert label == 0
    assert frames.sum().item() == 5
    assert frames[:, 1].sum().item() == 3
