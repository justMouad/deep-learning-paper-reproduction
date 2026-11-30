# Gradient Clipping vs. Label Noise: A PyTorch Reproduction

[![Python 3.8](https://img.shields.io/badge/python-3.8-blue.svg)](https://www.python.org/downloads/release/python-380//)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

**Report:** [ReScience C](http://rescience.github.io/bibliography/Mizrahi_2021.html) · [OpenReview](https://openreview.net/forum?id=TM_SgwWJA23)

An unofficial PyTorch re-implementation of *[Can gradient clipping mitigate label noise?](https://openreview.net/pdf?id=rklB76EKPr)* (Menon et al., ICLR 2020). The paper asks how well gradient clipping holds up under symmetric label noise, and introduces partially Huberised (PHuber) variants of standard losses that stay accurate when training labels are corrupted.

We built this as part of the [ML Reproducibility Challenge 2020](https://paperswithcode.com/rc2020) and reproduce **every experiment** from the original paper. To compare against the paper's methods, we also implement two baseline losses:

- [Unhinged loss](https://arxiv.org/abs/1505.07634v1) (van Rooyen et al., NeurIPS 2015)
- [Generalized Cross Entropy loss](https://arxiv.org/abs/1805.07836v4) (Zhang & Sabuncu, NeurIPS 2018)

## Contents

- [Setup](#setup)
- [Running experiments](#running-experiments)
- [Evaluating a model](#evaluating-a-model)
- [Our results](#our-results)
- [Pretrained checkpoints](#pretrained-checkpoints)
- [Synthetic experiments](#synthetic-experiments)
- [Repository layout](#repository-layout)
- [References](#references)
- [Citing this work](#citing-this-work)

## Setup

Python 3.8 or newer is required. Install the dependencies with:

```
pip install -r requirements.txt
```

## Running experiments

Experiments are configured with [Hydra](https://hydra.cc/). You can edit the config files in `conf/` or override any option on the command line. See the [Hydra docs](https://hydra.cc/docs/intro/) for background, and run the following to list every available option:

```
python3 train.py --help
```

Reproducing the real-world dataset experiments from the paper (72 configurations in total) only needs five arguments:

| Argument | Choices | Example |
|:--|:--|:--|
| Dataset | `mnist`, `cifar10`, `cifar100` | `dataset=cifar100` |
| Model | `lenet`, `resnet50` | `model=resnet50` |
| Loss | `ce`, `gce`, `linear`, `phuber_ce`, `phuber_gce` | `loss=phuber_ce` |
| Label corruption probability ρ (training set) | a value between 0 and 1 | `dataset.train.corrupt_prob=0.2` |
| Gradient clipping max norm (off by default) | a positive number | `hparams.grad_clip_max_norm=0.1` |

> **Note:** Picking a dataset and model automatically loads the hyper-parameters the original authors used (epochs, batch size, optimizer, learning rate scheduler, and so on). Any of them can still be overridden from the command line.

### Example commands

**LeNet on MNIST**, cross-entropy loss, clean labels:
```
python3 train.py dataset=mnist model=lenet loss=ce dataset.train.corrupt_prob=0.0
```

**ResNet-50 on CIFAR-10**, partially Huberised cross-entropy (PHuber-CE) with τ=2, ρ=0.2:
```
python3 train.py dataset=cifar10 model=resnet50 loss=phuber_ce loss.tau=2 dataset.train.corrupt_prob=0.2
```

**ResNet-50 on CIFAR-100**, Generalized Cross Entropy (GCE), ρ=0.6, with [mixed precision](https://pytorch.org/blog/accelerating-training-on-nvidia-gpus-with-pytorch-automatic-mixed-precision/):
```
python3 train.py dataset=cifar100 model=resnet50 loss=gce dataset.train.corrupt_prob=0.6 mixed_precision=true
```

**Parameter sweep**: LeNet on MNIST with cross-entropy across ρ = 0.0, 0.2, 0.4, 0.6, using [Hydra's multi-run flag](https://hydra.cc/docs/tutorials/basic/running_your_app/multi-run):
```
python3 train.py --multirun dataset=mnist model=lenet loss=ce dataset.train.corrupt_prob=0.0,0.2,0.4,0.6
```

### Outputs

Metrics are logged to [TensorBoard](https://www.tensorflow.org/tensorboard) by default. Each run also writes its saved models, training parameters, and training log to its own folder under `outputs/`.

## Evaluating a model

`eval.py` needs three arguments:

| Argument | Choices | Example |
|:--|:--|:--|
| Dataset | `mnist`, `cifar10`, `cifar100` | `dataset=cifar100` |
| Model | `lenet`, `resnet50` | `model=resnet50` |
| Weights path | path to a trained checkpoint | `checkpoint=path/to/model.pt` |

For instance, to evaluate a LeNet trained on MNIST and stored at `models/lenet.pt`:
```
python3 eval.py dataset=mnist model=lenet checkpoint=models/lenet.pt
```

Only the test set is evaluated unless you override `dataset.train.use`, `dataset.val.use`, or `dataset.test.use`. Run with `--help` to see all evaluation options.

## Our results

Test accuracy (%) with the best result per column in **bold**. ρ is the fraction of training labels that were corrupted.

### MNIST with LeNet-5

| Loss function   | ρ = 0.0   | ρ = 0.2   | ρ = 0.4   | ρ = 0.6   |
|:----------------|:----------|:----------|:----------|:----------|
| CE              | **99.1±0.1** | **98.8±0.0** | **98.6±0.0** | 98.0±0.1  |
| CE + clipping   | 97.0±0.0  | 96.5±0.0  | 95.7±0.1  | 94.7±0.1  |
| Linear          | 95.0±3.5  | 98.5±0.1  | 98.2±0.0  | 97.6±0.0  |
| GCE             | 98.8±0.0  | 98.7±0.0  | 98.5±0.0  | **98.1±0.0** |
| PHuber-CE τ=10  | 99.0±0.0  | 98.8±0.1  | 98.5±0.1  | 97.6±0.0  |
| PHuber-GCE τ=10 | 98.9±0.0  | 98.7±0.0  | 98.4±0.0  | 98.0±0.0  |

![mnist_results](docs/mnist.png)

### CIFAR-10 with ResNet-50

| Loss function   | ρ = 0.0   | ρ = 0.2   | ρ = 0.4   | ρ = 0.6   |
|:----------------|:----------|:----------|:----------|:----------|
| CE              | **95.8±0.1**  | 84.0±0.3  | 67.8±0.3  | 44.0±0.2  |
| CE + clipping   | 89.3±0.0  | 82.6±1.6  | 78.7±0.2  | 67.6±0.1  |
| Linear          | 94.1±0.1  | 91.4±0.5  | 86.0±2.4  | 58.6±5.2  |
| GCE             | 95.3±0.0  | 92.5±0.1  | 82.4±0.1  | 53.3±0.3  |
| PHuber-CE τ=2   | 94.8±0.0  | **92.8±0.2**  | **87.8±0.2**  | **73.2±0.2**  |
| PHuber-GCE τ=10 | 95.4±0.1  | 92.2±0.2  | 81.5±0.2  | 54.3±0.5  |

![cifar10_results](docs/cifar10.png)

### CIFAR-100 with ResNet-50

| Loss function   | ρ = 0.0   | ρ = 0.2   | ρ = 0.4   | ρ = 0.6   |
|:----------------|:----------|:----------|:----------|:----------|
| CE              | 75.4±0.3  | 62.2±0.4  | 45.8±0.9  | 26.7±0.1  |
| CE + clipping   | 23.5±0.2  | 20.4±0.4  | 16.2±0.5  | 12.9±0.1  |
| Linear          | 13.7±0.7  | 8.2±0.3   | 5.9±0.7   | 3.9±0.3   |
| GCE             | 73.3±0.2  | **68.5±0.3**  | 59.5±0.5  | 40.3±0.4  |
| PHuber-CE τ=10  | 60.6±1.1  | 54.8±1.2  | 43.1±1.1  | 24.3±0.8  |
| PHuber-GCE τ=10 | 72.7±0.1  | 68.4±0.1  | **60.2±0.2**  | **42.2±0.4**  |
| PHuber-CE τ=50  | **75.4±0.2**  | 65.9±0.2  | 49.1±0.2  | 26.9±0.0  |

![cifar100_results](docs/cifar100.png)

## Pretrained checkpoints

Models from the first trial of every configuration are hosted on Google Drive:

- [LeNet on MNIST](https://drive.google.com/drive/folders/1FmIQ_ghut66NaQZlADbEk8GYqP7kGeCL?usp=sharing)
- [ResNet-50 on CIFAR-10](https://drive.google.com/drive/folders/1BRlggiJh9ezLMSqnVT1SHMtaaZiCautv?usp=sharing)
- [ResNet-50 on CIFAR-100](https://drive.google.com/drive/folders/1Q_flbou_X2-COO9Bx8Nc20DW2iiDub2a?usp=sharing)

## Synthetic experiments

The paper's synthetic-data experiments are reproduced too. They use simple linear models written with NumPy and SciPy.

Figure 2a of the paper:
```
python3 synthetic_1.py
```

Figure 2b of the paper:
```
python3 synthetic_2.py
```

## Repository layout

The code is split into three parts.

**`phuber/`**: the PyTorch code for the MNIST, CIFAR-10, and CIFAR-100 experiments.
- `phuber/dataset.py`: noisy MNIST, CIFAR-10, and CIFAR-100 datasets (symmetric label noise)
- `phuber/loss.py`: CE, Unhinged, GCE, PHuber-CE, and PHuber-GCE losses
- `phuber/network.py`: LeNet-5 and ResNet models

**`synthetic/`**: the NumPy/SciPy code for the linear-model experiments on synthetic data.

**`conf/`**: all Hydra configuration files.
- `conf/hydra`: Hydra settings such as the output folder and logger
- `conf/synthetic`: configs used only by the synthetic experiments
- everything else: configs for the deep learning experiments

url={https://openreview.net/forum?id=TM_SgwWJA23}
}
```
