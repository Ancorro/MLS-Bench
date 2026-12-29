"""Score spec for dl-regularization (auto-generated, review before use)."""
from mlsbench.scoring.dsl import *

# Rerun orthogonal_reg with seed 42 for ResNet-56 and VGG-16-BN. The
# old name filter missed both shortcut convolutions in ResNet (73.16)
# and every VGG convolution (74.03). Exclude those historical cells.
# The same filter covered every MobileNetV2 convolution, so keep that cell.

term("test_acc_resnet56_cifar100",
    col("test_acc_resnet56-cifar100").higher().id()
    .bounded_power(bound=100.0))

term("test_acc_vgg16bn_cifar100",
    col("test_acc_vgg16bn-cifar100").higher().id()
    .bounded_power(bound=100.0))

term("test_acc_mobilenetv2_fmnist",
    col("test_acc_mobilenetv2-fmnist").higher().id()
    .bounded_power(bound=100.0))

setting("resnet56-cifar100", weighted_mean(("test_acc_resnet56_cifar100", 1.0)))
setting("vgg16bn-cifar100", weighted_mean(("test_acc_vgg16bn_cifar100", 1.0)))
setting("mobilenetv2-fmnist", weighted_mean(("test_acc_mobilenetv2_fmnist", 1.0)))

task(gmean("resnet56-cifar100", "vgg16bn-cifar100", "mobilenetv2-fmnist"))
