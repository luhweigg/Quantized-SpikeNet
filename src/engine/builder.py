import torch
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.data_loaders import (
    get_ceolini_gestures_loaders,
    get_cifar10_dvs_loaders,
    get_dvs_gesture_32_loaders,
    get_dvs_gesture_64_loaders,
    get_dvs_gesture_loaders,
    get_dvs_lip_loaders,
    get_edat24_loaders,
    get_ncaltech101_loaders,
    get_nepic_kitchens_loaders,
    get_nmnist_loaders,
    get_shd_loaders,
    get_smnist_loaders,
    get_ssc_loaders,
    get_stemnist_loaders,
)
from src.models import (
    CompactSpikingCNN,
    Spiking1DCNN,
    SpikingMLP,
    SpikingResNet18,
    SpikingResNet34,
    SpikingVGG3,
    SpikingVGG4,
    SpikingVGG5,
    SpikingVGG8,
)

ARCHITECTURES = {
    "SpikingMLP": SpikingMLP,
    "CompactSpikingCNN": CompactSpikingCNN,
    "Spiking1DCNN": Spiking1DCNN,
    "SpikingVGG3": SpikingVGG3,
    "SpikingVGG4": SpikingVGG4,
    "SpikingVGG5": SpikingVGG5,
    "SpikingVGG8": SpikingVGG8,
    "SpikingResNet18": SpikingResNet18,
    "SpikingResNet34": SpikingResNet34,
}

DATA_LOADERS = {
    "ceolini_gestures": get_ceolini_gestures_loaders,
    "cifar10_dvs": get_cifar10_dvs_loaders,
    "dvs_gesture": get_dvs_gesture_loaders,
    "dvs_gesture_32": get_dvs_gesture_32_loaders,
    "dvs_gesture_64": get_dvs_gesture_64_loaders,
    "dvs_lip": get_dvs_lip_loaders,
    "edat24": get_edat24_loaders,
    "ncaltech101": get_ncaltech101_loaders,
    "nepic_kitchens": get_nepic_kitchens_loaders,
    "nmnist": get_nmnist_loaders,
    "shd": get_shd_loaders,
    "smnist": get_smnist_loaders,
    "ssc": get_ssc_loaders,
    "stemnist": get_stemnist_loaders,
}


def build_components(
    dataset,
    arch_name,
    arch_params,
    batch_size,
    time_steps,
    lr,
    epochs,
    device,
    accumulation_steps,
):
    if dataset not in DATA_LOADERS:
        raise ValueError(f"Dataset {dataset} non supporté.")

    train_loader, test_loader = DATA_LOADERS[dataset](batch_size, time_steps)

    arch_class = ARCHITECTURES[arch_name]
    model = arch_class(**arch_params).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs * 2)
    criterion = nn.CrossEntropyLoss()
    scaler = None

    return (
        model,
        train_loader,
        test_loader,
        optimizer,
        scheduler,
        criterion,
        scaler,
        accumulation_steps,
    )
