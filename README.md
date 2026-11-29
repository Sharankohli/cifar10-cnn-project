# CIFAR-10 Image Classification — CNN & Transfer Learning

ESILV DIA — Neural Networks & Deep Learning short project.

**Team:** Sharan Raj JANAKIRAMAN · Haoyu SONG · Xinyu ZHU

## Goal
Classify CIFAR-10 images (10 balanced classes, 32×32 RGB) with a CNN trained from scratch and with
transfer learning, compare at most 5 trainings, and analyse the best model.

## Trainings

| # | Run name | Description | Owner |
|---|---|---|---|
| 1 | `01_baseline_cnn` | Plain CNN, no regularization (shows overfitting) | Sharan |
| 2 | `02_regularized_cnn` | Same CNN + BatchNorm, Dropout, L2, data augmentation | Sharan |
| 3 | `03_transfer_frozen` | MobileNetV2 (ImageNet) frozen + new classifier head | Xinyu |
| 4 | `04_transfer_finetune` | Run 3 with top layers unfrozen, small learning rate | Xinyu |
| 5 | `05_optimizer_sgd` | Run 2 trained with SGD + momentum instead of Adam | Haoyu |

## Repository structure

```
cifar10-cnn-project/
├── common.py               shared code: data split, callbacks, save/load, plots  (do not edit without telling Sharan)
├── final_notebook.ipynb    merged final notebook (built once all runs are pushed)
├── drafts/                 one or more draft notebooks per member
├── outputs/
│   ├── results/<run>/      history.json + config.json   (committed to git)
│   ├── models/<run>.keras  best model weights           (committed to git, ~10 MB each)
│   └── figures/            plots used in the slides
└── slides/
```

## Rules every training follows (from the project brief)
1. Train for many epochs (`MAX_EPOCHS = 200`) with **early stopping** on validation loss.
2. The **best model** (lowest validation loss) is saved to `outputs/models/<run>.keras`.
3. The **training history** (train/val loss and accuracy per epoch) is saved to `outputs/results/<run>/history.json`.
4. The **model configuration** (layers, optimizer, learning rate, parameter count…) is saved to `outputs/results/<run>/config.json`.

All of this is done by `common.get_callbacks()` and `common.save_run()` — use them, don't reinvent them.
Everyone uses `common.load_cifar10()` so the train / validation / test split is **identical** for all runs (fixed seed).

## How to work on your part
```bash
git clone https://github.com/Sharankohli/cifar10-cnn-project.git
cd cifar10-cnn-project
pip install -r requirements.txt
```
1. Copy `drafts/TEMPLATE_run.ipynb` to `drafts/<yourname>_<topic>.ipynb`.
2. Build your model, train it, call `save_run(...)`.
3. Commit your notebook + `outputs/results/<run>/` + `outputs/models/<run>.keras` (`git pull` first, then `git push`).

**On Google Colab** (recommended for transfer learning — free GPU): Runtime → Change runtime type → GPU, then in the first cell:
```python
TOKEN = "ghp_..."   # personal GitHub token with 'repo' scope (the repo is private) — never commit it
!git clone https://{TOKEN}@github.com/Sharankohli/cifar10-cnn-project.git
%cd cifar10-cnn-project
```
Before the Colab session ends, download your notebook, `outputs/results/<run>/` and `outputs/models/<run>.keras`, then commit them from your laptop (or push from Colab with a GitHub token).

## Status

| Run | Owner | Status | Test accuracy |
|---|---|---|---|
| 01_baseline_cnn | Sharan | done | 71.1 % |
| 02_regularized_cnn | Sharan | done | 84.0 % |
| 03_transfer_frozen | Xinyu | to do | |
| 04_transfer_finetune | Xinyu | to do | |
| 05_optimizer_sgd | Haoyu | to do | |

Run 1 took ~70 s per epoch on a laptop CPU (15 min in total); Run 2 took ~2 min per epoch (98 min, 43 epochs);
transfer learning should run on Colab GPU.
