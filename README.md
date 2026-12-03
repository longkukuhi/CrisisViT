# CrisisViT

CrisisViT adapts a vision transformer to classify social-media images during disasters. The paper evaluates four downstream tasks: disaster type, informativeness, humanitarian category and damage severity. This repository includes PyTorch training scripts and four encoder checkpoints pretrained on Incidents1M. [Read the paper](https://arxiv.org/abs/2401.02838).

## Contact

I completed my PhD at the University of Glasgow and have since left the university. I no longer receive email at the Glasgow address listed for me in the paper. If you have questions about this work, please email me at <longkukuhi@gmail.com>.

— Zijun Long

## Choose a pretrained checkpoint

| Pretraining signal on Incidents1M | Weights |
| --- | --- |
| Incident and place labels jointly | [Download checkpoint](https://drive.google.com/file/d/1UX3jZhoxuMzLX818f_XehepaT_1eCnpL/view?usp=drive_web) |
| Incident labels | [Download checkpoint](https://drive.google.com/file/d/1uoH-Xv77ilA3SqDioQaLRA66bv3S2N1N/view?usp=drive_web) |
| Place labels | [Download checkpoint](https://drive.google.com/file/d/1ZjifKh3mqhIACJrwk7Ax3F8uLFmlHtS5/view?usp=drive_web) |
| Unsupervised pretraining | [Download checkpoint](https://drive.google.com/file/d/12JQDh56bxN0-nCNw7EgrPZWsFb0b7ETk/view?usp=drive_web) |

## Fine-tune on a crisis classification task

1. Prepare the images and the train, development and test TSV files for all four downstream tasks. Set the image directory under `image_root` and the split paths in [configs/downstream.yaml](configs/downstream.yaml). The configuration groups the split files by task.
2. Use matching PyTorch and torchvision builds. The CPU regression tests were run with Python 3.10, PyTorch 1.13.1, torchvision 0.14.1, timm 0.3.2, NumPy 1.23.5, pandas and ruamel.yaml. In this timm release, apply the [upstream compatibility fix](https://github.com/huggingface/pytorch-image-models/issues/420#issuecomment-776459842) for the removed `torch._six.container_abcs` import. The separate 224-pixel `ViT` backbone needs a timm release that includes `vit_base_patch16_224_in21k`, such as 0.4.12. Install TensorBoard for masked-autoencoder pretraining and wandb if using `--wandb_enable`.
3. Set the downloaded encoder checkpoint path and launch from the repository root. The downstream script uses a 224-pixel input by default.

```bash
python finetune.py --config configs/downstream.yaml \
  --checkpoint /path/to/pretrained-encoder.pth \
  --output_dir output/downstream
```

Each task saves its validation-selected weights under `checkpoint_best_<task>.pth`. Add `--task dt`, `info`, `human` or `damage` to train one task. To evaluate a saved model, use `--evaluate --checkpoint output/downstream/checkpoint_best_info.pth` with the same configuration and encoder. Older downstream checkpoints need an explicit `--task`. Evaluation reads only the validation and test splits. To inspect the model and loading logic, see [modeling/crisis_vit.py](modeling/crisis_vit.py) and [finetune.py](finetune.py).

## Pretraining and release history

The repository also includes [supervised incident and place classification](main_pretrain.py) with [its configuration](configs/mae.yaml), [masked-autoencoder pretraining](crisis_pretrain.py) on an ImageFolder supplied via `--data_path`, and [binary pretraining](binary_pretrain.py). The binary pretraining script reads Incidents1M split paths from [configs/pretrain.yaml](configs/pretrain.yaml). Code was released in March 2023 and pretrained weights in August 2024.

**Reference** — Zijun Long, Richard McCreadie and Muhammad Imran. *CrisisViT: A Robust Vision Transformer for Crisis Image Classification*. [Paper](https://arxiv.org/abs/2401.02838).
