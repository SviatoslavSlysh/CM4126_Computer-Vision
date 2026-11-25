# Breast Ultrasound Classification (Curated BUSI)

*CM4126 Computer Vision coursework, Robert Gordon University, 2026/2027*

In this coursework I classify breast ultrasound images into three classes: benign, malignant and normal. I use the Curated BUSI dataset. Everything (paper review, data exploration, baseline, improvements, discussion and references) is in the notebook [`CM4126_Coursework_BreastUS.ipynb`](CM4126_Coursework_BreastUS.ipynb). The notebook is saved with all outputs, so it can be read without running it. Only the Streamlit app is in a separate file (`app/app.py`).

The final model is a DINOv2 ViT-S/14 fine-tuned with layer-wise learning rate decay and test-time augmentation. It gets 0.856 accuracy, 0.841 macro-F1 and 0.960 AUC. The baseline CNN trained from scratch gets 0.693 accuracy.

## Main results

All numbers are from 4-fold cross-validation, out-of-fold predictions for all 450 images. The full table is in `results/master_results.csv` and in Table 14 of the notebook.

| Model | Accuracy | Macro-F1 | AUC |
|---|---|---|---|
| Baseline CNN (from scratch) | 0.693 | 0.657 | 0.869 |
| ResNet-50 supervised, fine-tuned | 0.840 | 0.823 | 0.957 |
| DenseNet-121, fine-tuned | 0.820 | 0.795 | 0.935 |
| DINOv2 ViT-S/14, normal fine-tuning | 0.587 | 0.552 | 0.757 |
| DINOv2 ViT-S/14 with LLRD + TTA (final model) | 0.856 | 0.841 | 0.960 |
| Ensemble of the 3 best models + TTA | 0.864 | 0.851 | 0.968 |
| Best result in the benchmark paper (Aumente-Maestro et al., 2025) | 0.802 | - | - |

## Files

| Path | What is inside |
|---|---|
| `CM4126_Coursework_BreastUS.ipynb` | the notebook with all outputs |
| `app/app.py`, `app/model.pt` | Streamlit app and the model it uses (final ViT, fold 0) |
| `checkpoints/gan_fold*.pt` | the GAN generators, one for each fold |
| `results/` | saved fold split (`folds.csv`), predictions and training history of every experiment, results table |
| `figures/` | all figures from the notebook as PNG files |
| `requirements.txt` | package versions I used |

The weights of the classifiers from every fold (about 850 MB) are too big, so they are not in the repository. The notebook does not need them, because it uses the saved predictions in `results/`.

## Installation

I tested everything on macOS with an Apple M2 (8 GB), Python 3.11 and PyTorch with the MPS backend. The notebook also works on Google Colab (CUDA) and on CPU, but on CPU it is very slow.

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (cmd):

```shell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Running the notebook

```bash
jupyter notebook CM4126_Coursework_BreastUS.ipynb
```

Dataset: the notebook first looks for the `Curated BUSI` folder (with `images/` and `masks/`) in `data/`, `../` or `../../`, or in the folder given by the `BUSI_DIR` environment variable. If the folder is not found, the notebook downloads it from Zenodo ([doi:10.5281/zenodo.19047974](https://doi.org/10.5281/zenodo.19047974), 57 MB, CC BY 4.0) and checks the MD5 checksum of the file.

Pre-trained weights (ResNet-50, EfficientNet-B0, DenseNet-121, DINO ResNet-50 and DINOv2 ViT-S/14) are downloaded automatically by torchvision, timm and the official DINO links.

Quick test: `CM4126_QUICK=1` runs every cell with only 1 fold and 1 epoch, just to check that the code works.

## Settings and reproducibility

- All settings are in one dictionary `CFG` in the first code cell after section 2.2 of the notebook.
- Random seeds for Python, NumPy and PyTorch are fixed, and each fold has its own seed.
- Which image belongs to which fold is saved in `results/folds.csv`, so every model is tested on the same split.
- Predictions and training history of every experiment are saved in `results/`. When the notebook is run again, it loads these files and does not train the models again, so "Run All" takes only a few minutes and gives the same tables and figures.
- To train everything from the start, set `FORCE_RETRAIN = True` in the same cell or delete the `results/` folder. On my M2 this takes about 4-5 hours, on a CUDA GPU it is faster.
- GPU calculations (CUDA and MPS) are not always exactly the same on different computers. So if the models are trained again on other hardware, some numbers can be a little different (usually less than 1 percentage point), but the conclusions stay the same.
- The notebook prints the versions of the main packages, and the exact versions are also in `requirements.txt`.

## Streamlit app

```bash
streamlit run app/app.py
```

The app loads `app/model.pt`, so it works right after downloading the repository, without running the notebook. You can upload any image from `Curated BUSI/images/`. The app shows the predicted class, the calibrated probabilities and a Grad-CAM heatmap. It is only a demo for the coursework and not a medical tool.

## Dataset

Aumente-Maestro, C., Díez, J. and Remeseiro, B. (2026) *Curated BUSI dataset*. Zenodo. doi:10.5281/zenodo.19047974 (CC BY 4.0). It is made from Al-Dhabyani, W. *et al.* (2020) 'Dataset of breast ultrasound images', *Data in Brief*, 28, 104863.

## Use of generative AI

I used Claude Code (Anthropic) and CHATGPT as an AI assistant while doing this coursework. I used it to find exactly idea for my coursework and understand papers, to help write and debug code and to make my English text simpler and clearer. This is allowed by the coursework brief. I checked all the code, results and conclusions myself, and I am responsible for the submitted work
