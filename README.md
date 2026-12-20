# PrivaScrub - Image Scrubber for Privacy Issues

**Team name** - Blur for Sure
* Suzan Alsayek (University of Sarajevo)
* Kanita Tafro (University of Sarajevo)

## 📌 Project Overview

PrivaScrub investigates whether location information remains recognisable after window views are blurred and then attacked with super-resolution enhancement. The core AI component is a **window segmentation model** trained on indoor room scenes, and the main experiment is an **enhancement attack** (Real-ESRGAN) evaluated via a human study. Metadata scrubbing is a small, non-AI add-on.

---

## 📂 Repository Structure

```
PrivaScrub/
├── data/                           # Dataset instructions and split file
│ ├── raw/                          # Downloaded datasets (git-ignored)
│ ├── split.json                    # Locked data split file (for SUN RGB-D)
│ └── readme.md                     # Data card and download instructions
│
├── docs/                           # Weekly deliverables and reports (listed in table below)
│
├── figs/                           # Figures and visualisations
│
├── notebooks/                      # Data inspection and baseline notebooks
│ ├── ade20k_baseline_check.ipynb
│ ├── ade20k_data_check.ipynb
│ ├── baseline_check.ipynb          # empty
│ ├── cimwv_data_check.ipynb
│ ├── composite_pipeline.ipynb
│ ├── structscan3d_data_check.ipynb
│ ├── sunrgbd_baseline_check.ipynb
│ └── sunrgbd_data_check.ipynb
│
├── scripts/                        # Reproducible scripts
│ ├── download_sunrgbd.py           # Script to download the HF version of the dataset
│ └── create_split.py               # Generates data/split.json with fixed seed
│
├── utils/                          # Helper utilities
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## 🚀 First Steps

### 1. Requirements

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Data Download
The primary dataset is SUN RGB-D. Full dataset details and licenses are in [data/README.md](../data/readme.md).

Pre-processed version (used in this project):

```bash
python -m utils.download_sunrgbd
```

Run this from the project root. It downloads the Hugging Face copy into `data/raw/SUNRGBD_local/` with `train/` and `test/` splits (RGB, mask, and depth).

### 3. Generate the Locked Split
After downloading the data, generate `data/split.json` by running

```bash
python -m scripts.create_split
```

* ***Note: We provided the data/split.json so it's easier to run.*** However, to *create* the `data/split.json`, you need to first download `SUNRGBDtoolbox.zip` and unzip it into `data/raw/`. Download the toolbox from Princeton by running:

    ```bash
    curl -O https://rgbd.cs.princeton.edu/data/SUNRGBDtoolbox.zip
    ```

---
### 4. Shared Preprocessing

The Bright-Region Threshold baseline and the proposed U-Net
model will use the same data preparation and evaluation protocol:

- SUN RGB-D as the primary dataset.
- The predefined split in `data/split.json`.
- 7457 training, 828 validation and 2050 test images.
- RGB images and their corresponding segmentation masks.
- Binary window masks derived from the original Hugging Face
  window class (ID 8), where 0 represents background and 1
  represents window.
- No data augmentation during validation.
- IoU evaluation at the original image resolution.

Grayscale conversion and brightness thresholding are specific
to the baseline. Any resizing and normalization required by
U-Net will be model-specific. Predictions will be restored to
the original image resolution before evaluation.

Both methods will be compared using the same validation images
and ground truth masks.

## 📄 Docs (`docs/`) – Deliverables by Week

| File | Week | Purpose |
| :--- | :--- | :--- |
| `Applied_AI_Week_06_PrivaScrub.pdf` | Week 6 | Original literature matrix, data cards, and evaluation plan. |
| `week07_fix.md` | Week 7 | Fixes for the Week 7 feedback: updated data cards (SUN RGB-D as primary, CIM-WV as evaluation), the 5-step pipeline chain, and the four-answer sheet. |
| `Applied_AI_Week_06_PrivaScrub_FIXED.pdf` | Week 7 | Corrected version of the Week 6 handout, aligned with the repository. |
| `Applied_AI_Week_08_PrivaScrub.pdf` | Week 8 | Four answers: baseline (bright-region threshold), scene-based split, primary metric (Location Recognizability Rate), and open risk (the "broken chain"). |
| `Applied_AI_Week_08_PrivaScrub_FIXED.pdf` | Week 9 | Corrected version of the Week 8 handout, aligned with the repository. |
| `week09_fix.md` | Week 9 | Fixes for the Week 9 feedback: reviewed the data split from last week updated ADE20k licence, fixed 4-AFC in week 6 handout. |
| `Applied_AI_Week_10_Baseline_Check_PrivaScrub.pdf` | Week 9 | Bright-Region Threshold baseline check verdict. |
| `Applied_AI_Week_11_PrivaScrub.pdf` | Week 11 | Required comparison file |
| `week11_fix.md` | Week 11 | Fixes for the Week 11: fixed the data leak, image-to-sequence correspondence verified |

---

## 📓 Notebooks (`notebooks/`)

| Notebook | Description |
| :--- | :--- |
| `ade20k_data_check.ipynb` | Loads the backup dataset ADE20K, inspects labels and class distribution. |
| `sunrgbd_data_check.ipynb` | Loads SUN RGB-D, visualises RGB/mask pairs, checks class distribution, and records data-quality observations. |
| `cimwv_data_check.ipynb` | Inspects CIM-WV window-view images and reverse-engineers the palette-indexed class IDs (Sky = 225, Building = 29, etc.). |
| `structscan3d_data_check.ipynb` | Documents the discarded StructScan3D dataset (label inconsistency across scenes). |
| `sunrgbd_baseline_check.ipynb` | Implements the Bright-Region Threshold baseline on the validation split of SUN RGB-D and reports IoU. |
| `ade20k_baseline_check.ipynb` | Implements the Bright-Region Threshold baseline on the validation split of ADE20K and reports IoU. |
| `baseline_check.ipynb` | Empty placeholder. |
| `composite_pipeline.ipynb` | Checks the "broken chain" from 2 weeks ago using SUN RGB-D and CIM-WV. Produces `figs/composite_chain_proof.png`. |

---

## 🛠️ Scripts (`scripts/`)

| Script | Description |
| :--- | :--- |
| `create_split.py` | Groups images by scene/room ID (contiguous chunks) and outputs `data/split.json` with a fixed seed. |
| `download_sunrgbd.py` | Downloads the Hugging Face SUN RGB-D copy into `data/raw/SUNRGBD_local/` with `train/` and `test/` folders. |

---

## 📜 License

See the [`LICENSE`](LICENSE) file in the repository root.
