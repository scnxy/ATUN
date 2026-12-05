from .atun import (
    AttU_Net,
    Attention_block,
    DemographicMLPClassifier,
    FrozenFeatureMLPClassifier,
    MultiScaleClassifier,
    UNetWithTransformerEncoder,
    freeze_except_first_two_conv_layers,
    upsample_and_sum_attention,
)
from .ablations import (
    ATUNConfigurable,
    ATUN_AGOnly,
    ATUN_APBOnly,
    ATUN_NoAPB,
    BaselineUNet,
)
from .maxvit3d import MaxViT3DTiny

_DATASET_EXPORTS = {
    "downsample_4x_3d",
    "ClinicalMRIDataset",
    "dataGeneratorADNI",
    "dataGeneratorClinal",
    "dataGeneratorClinalHighTrainDistill",
    "MyDataseT1w",
    "MyDataseT1w_4to1",
    "MyDataseGM",
    "MyDataseWM",
    "MyDataseCSF",
    "MyDataseGmWmCsf",
    "MyDataseGmWm",
    "MyDataseT1wRBA",
    "MyDataseT1w_iD",
    "DanRBADataset",
}


def __getattr__(name: str):
    if name in _DATASET_EXPORTS:
        from . import datasets
        return getattr(datasets, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AttU_Net",
    "Attention_block",
    "UNetWithTransformerEncoder",
    "FrozenFeatureMLPClassifier",
    "DemographicMLPClassifier",
    "MultiScaleClassifier",
    "freeze_except_first_two_conv_layers",
    "upsample_and_sum_attention",
    "ATUNConfigurable",
    "BaselineUNet",
    "ATUN_NoAPB",
    "ATUN_AGOnly",
    "ATUN_APBOnly",
    "MaxViT3DTiny",
    *sorted(_DATASET_EXPORTS),
]
