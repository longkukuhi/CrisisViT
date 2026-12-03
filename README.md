# CrisisViT

CrisisViT adapts a vision transformer to classify social-media images during disasters. The paper evaluates four downstream tasks: disaster type, informativeness, humanitarian category and damage severity. This repository includes PyTorch training scripts and four encoder checkpoints pretrained on Incidents1M. [Read the paper](https://arxiv.org/abs/2401.02838).

## Contact

I completed my PhD at the University of Glasgow and have since left the university. I no longer receive email at the Glasgow address listed for me in the paper. If you have questions about this work, please email me at <longkukuhi@gmail.com>.

— Zijun Long

## Choose a pretrained checkpoint

The four original Glasgow SharePoint links below returned HTTP 404 when accessed without signing in. For questions about a checkpoint, email [Zijun Long](#contact) and include the pretraining signal shown in the table.

| Pretraining signal on Incidents1M | Weights |
| --- | --- |
| Incident and place labels jointly | [Download checkpoint](https://gla-my.sharepoint.com/:u:/g/personal/z_long_2_research_gla_ac_uk/EcZ0GDd28xFAkpSHNgal588BGM_aj_U_ujF_FxCCHufv5A?e=B5Wql1) |
| Incident labels | [Download checkpoint](https://gla-my.sharepoint.com/:u:/g/personal/z_long_2_research_gla_ac_uk/EX3LWhOpmLFNniLH08dzI6sBpJJs3s2Wp0XYQ1r4VWPNNg?e=bVCRoT) |
| Place labels | [Download checkpoint](https://gla-my.sharepoint.com/:u:/g/personal/z_long_2_research_gla_ac_uk/ETrtXvO_dWpHpLb3-VuC1-0B7ZNrs1uikQq-2jSyjgrkrw?e=XRYSOq) |
| Unsupervised pretraining | [Download checkpoint](https://gla-my.sharepoint.com/:u:/g/personal/z_long_2_research_gla_ac_uk/EZln7ue-u2ZHsyYrc8uVzNABB5xXECYJkdZXOhgM-q3gaQ?e=QeIzjs) |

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
