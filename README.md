[isro.md](https://github.com/user-attachments/files/35666821/isro.md)
# Martian Rootless Cone Detection & Hyperspectral Classification

Research notebooks from my ML internship at **ISRO (Dehradun)**, covering two remote-sensing problems:

1. **Rootless cone detection on Mars**: find volcanic rootless cones (VRCs) in HiRISE imagery and validate each one against elevation data.
2. **Hyperspectral classification**: classify volcanic terrain in AVIRIS imagery from reference spectra.

All code is in Jupyter notebooks designed to run on **Google Colab** with a GPU.

---

## 1. Rootless cone detection

Rootless cones look a lot like small impact craters in orbital images. A detector alone gives many false positives, so this pipeline uses the detector only to propose candidates and uses **elevation data (DTM)** to decide what is actually a cone.

### Pipeline (`HiRISE_VRC_Pipeline_v2.ipynb`)

| Stage | What happens |
|---|---|
| 1 | Export a downsampled browse image (about 4.9 m/px) from the full HiRISE orthoimage |
| 2 | **YOLOv8s + SAHI** sliced inference (1260 px tiles, 20% overlap) proposes candidates at a loose confidence of 0.30 |
| 3 | Reproject detections: browse px, ortho px, map coordinates, DTM px |
| 4 | Pre-filter: confidence >= 0.50 and bounding-box width >= 150 m |
| 5 | **Crater-floor snapping**: move each centre to the local DTM minimum |
| 6 | Sample **16 radial elevation profiles** per candidate (every 11.25 degrees) |
| 7 | **Structural validation** (primary gate): double peak with a centred dip |
| 8 | **Cosine similarity** against 14 manually verified reference cone profiles (secondary ranking) |
| 9 | Morphometrics (height, crater depth, width, H/W ratio), plots and a results CSV |

**Why structure comes first:** in testing, cosine similarity alone at a 0.99 threshold kept 165 of 180 candidates that later failed the structural check. A single crater rim can match the cone template, so the double-peak test is the real filter.

**v2 fixes over v1:**
- Snap to the DTM *minimum* instead of the rim peak. v1 gave a crater depth of about 0 for every candidate.
- 16 radial profiles instead of fixed E-W and N-S, so elongated cones that are not aligned to the cardinal axes are still measured through their true diameter.

### Notebooks

| Notebook | Purpose |
|---|---|
| `rootless.ipynb` | Train the YOLOv8s detector (Iceland + Mars tiles, 1280 px, 100 epochs) |
| `HiRISE_VRC_Pipeline_v2.ipynb` | **Main pipeline, start here** |
| `ElevationNew.ipynb`, `ElevationNewpipe.ipynb`, `ElevationNewpipe_patched.ipynb` | Earlier iterations of the DEM profiling pipeline |
| `3DElevation.ipynb` | 3D elevation visualisation |

---

## 2. Hyperspectral classification

Classifies pixels in AVIRIS imagery of volcanic terrain (Iceland) using reference spectra.

- Load the ENVI image (`.hdr` + image file) with the `spectral` library
- Build one **mean reference spectrum per class** from ENVI ASCII plot exports
- Remove noisy atmospheric absorption bands (677-754, 1348-1463 and 1799-1974 nm)
- Normalise each pixel and classify by **cosine distance** to the class spectra
- Compare against **K-Means (6 clusters)** as an unsupervised baseline
- Crop and visualise regions of interest

| Notebook | Purpose |
|---|---|
| `IcelandHyperspectral.ipynb` | Full workflow on the first scene |
| `Supervised824.ipynb` | Supervised workflow on the second scene (`quack 824`) |
| `Hyperspectral.ipynb` | Earlier hyperspectral experiments |

---

## Setup

### What you need

The data and trained weights are **not stored in this repo** (size and licensing). You provide them:

| Item | Used by | Where to get it |
|---|---|---|
| HiRISE orthoimage (`PSP_007882_2065_RED_A_01_ORTHO.JP2`) | Cone pipeline | Public, from the HiRISE / PDS archive |
| HiRISE DTM (`DTEEC_007671_2065_007882_2065_U01.IMG`) | Cone pipeline | Public, from the HiRISE / PDS archive |
| Trained YOLO weights (`best.pt`) | Cone pipeline | Train with `rootless.ipynb` or download from: *(add link)* |
| 14 reference cone profile CSVs | Cone pipeline | *(add link)* |
| AVIRIS scenes + ASCII class spectra | Hyperspectral notebooks | *(add link)* |

### Run on Colab

1. Open [Google Colab](https://colab.research.google.com), then **File > Upload notebook**, and pick a notebook from this repo.
2. Set **Runtime > Change runtime type > GPU**.
3. Put your data in Google Drive and update the path variables at the top of the notebook (for example `ORTHO_PATH`, `DTM_PATH`, `YOLO_WEIGHTS`, `REFERENCE_DIR`).
4. Run all cells. The first cell installs dependencies:
   - Cone pipeline: `rasterio sahi ultralytics scipy`
   - Hyperspectral: `spectral numpy scipy matplotlib scikit-learn`

### Run locally

```bash
git clone https://github.com/gparth26/isro.git
cd isro
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install jupyter rasterio sahi ultralytics scipy pandas matplotlib opencv-python spectral scikit-learn
jupyter notebook
```

The notebooks mount Google Drive (`/content/drive/...`). Locally, replace the mount cell and paths with your own folders. A CUDA GPU is strongly recommended for detection.

---

## Results

<!-- Uncomment once screenshots are added
![Detection map](docs/detection_map.png)
![Elevation profile](docs/cone_profile.png)
![Hyperspectral classification](docs/hyperspectral_map.png)
-->

Outputs of the cone pipeline: a validated-cone CSV, per-cone DTM chips with the winning profile direction, profile plots against the best-matching reference, and a detection map on the browse image.

---

## Tech

Python, YOLOv8 (Ultralytics), SAHI, rasterio, SciPy, NumPy, pandas, scikit-learn, spectral, Matplotlib, Google Colab.

## Author

Parth Gupta, [@gparth26](https://github.com/gparth26)
