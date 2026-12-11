import tonic
import torch
from tonic import transforms
from torch.utils.data import DataLoader


def custom_collate_fn(batch):
    events, targets = torch.utils.data.default_collate(batch)
    events = events.transpose(0, 1)
    return events, targets


def get_dvs_gesture_loaders(
    batch_size=64, time_steps=10, num_workers=4, resolution=128
):
    """
    Get DVS Gesture data loaders with dynamic event-level data augmentation.

    `resolution` (128, 64 or 32) downsamples the 128x128 sensor before framing.
    The disk cache stores raw events, so every resolution shares it.
    """
    if resolution not in (32, 64, 128):
        raise ValueError(f"resolution must be 32, 64 or 128, got {resolution}")
    tonic.datasets.DVSGesture.train_url = (
        "https://ndownloader.figshare.com/files/38022171"
    )
    tonic.datasets.DVSGesture.test_url = (
        "https://ndownloader.figshare.com/files/38020584"
    )
    sensor_size = (resolution, resolution, 2)
    downsample = (
        [transforms.Downsample(spatial_factor=resolution / 128)]
        if resolution != 128
        else []
    )

    train_set = tonic.datasets.DVSGesture(save_to="./data", train=True)
    test_set = tonic.datasets.DVSGesture(save_to="./data", train=False)

    train_transform = transforms.Compose(
        [
            *downsample,
            transforms.DropEvent(p=0.2),
            transforms.ToFrame(sensor_size=sensor_size, n_time_bins=time_steps),
        ]
    )

    test_transform = transforms.Compose(
        [
            *downsample,
            transforms.ToFrame(sensor_size=sensor_size, n_time_bins=time_steps),
        ]
    )

    cached_train = tonic.DiskCachedDataset(
        train_set,
        cache_path="./data/cache/dvs_gesture/raw_train",
        transform=train_transform,
    )

    cached_test = tonic.DiskCachedDataset(
        test_set,
        cache_path="./data/cache/dvs_gesture/raw_test",
        transform=test_transform,
    )

    train_loader = DataLoader(
        cached_train,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=custom_collate_fn,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        cached_test,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=custom_collate_fn,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader


def get_dvs_gesture_32_loaders(batch_size=64, time_steps=10, num_workers=4):
    """DVS Gesture downsampled to 32x32 (scaling study, fits one SpiNNaker board)."""
    return get_dvs_gesture_loaders(batch_size, time_steps, num_workers, resolution=32)


def get_dvs_gesture_64_loaders(batch_size=64, time_steps=10, num_workers=4):
    """DVS Gesture downsampled to 64x64 (scaling study, several SpiNNaker boards)."""
    return get_dvs_gesture_loaders(batch_size, time_steps, num_workers, resolution=64)
