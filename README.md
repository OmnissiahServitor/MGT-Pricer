# MTG Pricer

Real-time **Magic: The Gathering (MTG)** card detection and market price estimation system using **YOLO11**, **EasyOCR**, and **MTGJSON**.

Developed as a final project for the **Artificial Intelligence** course (Aug – Dec 2026) at **Tecnológico Nacional de México – Campus La Laguna**.

## Authors

* **Daniela Sayuri Espinoza Valdetano** (22130536)
* **Kevin Alonso Del Rio Rodríguez** (21130924)
* **Ivan Centeno Garcia** (23130478)
* **Luis Daniel Tovar Moreno** (22130530)

**Advisor:** Ing. Gibran López Burrola

---

## Overview

Identifying a Magic: The Gathering card and checking its secondary market value manually can be time-consuming, especially when multiple printings exist across different sets and rarities. **MTG Pricer** automates this workflow through a multi-stage computer vision pipeline:

1. **Object Detection (`YOLO11s`):** Locates the card and its key components (`Carta`, `Arte`, `Nombre`, `Foliado`, and rarity symbols) in real time or from static images.
2. **Optical Character Recognition (`EasyOCR`):** Crops the card's title region (`Nombre`), applies five image preprocessing variants (grayscale, adaptive contrast, Otsu binarization, inverse Otsu, and edge enhancement), and extracts the text.
3. **Fuzzy String Matching (`RapidFuzz`):** Compares OCR outputs against official card names in MTGJSON, requiring at least **80% similarity** and a **5-point lead** over the second closest match to prevent false price assignments.
4. **Price Lookup (`MTGJSON` / `Scryfall`):** Queries a local SQLite database built from MTGJSON (featuring TCGplayer retail prices in USD with optional MXN conversion), falling back to the Scryfall API if the local database is unavailable.

---

## Model & Dataset Summary

* **Architecture:** `yolo11s.pt` (pretrained on COCO; 9.4M parameters, 21.4 GFLOPs, 640×640 resolution).
* **Dataset:** Custom dataset of ~287 smartphone photographs captured under varied lighting and angles, audited and cleaned to ensure label consistency across 7 final classes:
  * `Carta` (Full card)
  * `Arte` (Artwork frame)
  * `Nombre` (Card title bar)
  * `Foliado` (Collector number)
  * `Rareza común` (Common rarity symbol)
  * `Rareza infrecuente` (Uncommon rarity symbol)
  * `Rareza rara o mítica` (Merged Rare/Mythic rarity symbol; exact rarity is resolved via MTGJSON)
* **Validation Performance (`aug_wd` preset, 7 classes):**
  * **Precision:** `0.811`
  * **Recall:** `0.833`
  * **mAP50:** `0.852` (`0.969` excluding `Foliado`)
  * **mAP50-95:** `0.716` (`0.822` excluding `Foliado`)

---

## Requirements & Installation

* **OS:** Windows (tested)
* **Python:** 3.12+
* **Hardware:** NVIDIA GPU with CUDA support recommended (trained on an NVIDIA GeForce RTX 3060 Laptop 6 GB)

### 1. Clone the repository
```bash
git clone https://github.com
cd MGT-Pricer
```

### 2. Install dependencies
```bash
pip install torch torchvision --index-url https://pytorch.org
pip install ultralytics opencv-python easyocr rapidfuzz
```

### 3. Download MTGJSON Database (Required for Local Price Lookup)
Because `AllPrintings.sqlite` (~693 MB) and `AllPricesToday.json` (~52 MB) exceed GitHub's file size limits, they are excluded from this repository. Run the built-in `preparar` command to automatically download them and generate the local database inside `datos_mtgjson/`:

```bash
python mtg_pricer.py preparar
```

---

## Usage (`mtg_pricer.py`)

All project workflows—from dataset auditing and model training to live inference—are unified in `mtg_pricer.py`:

| Mode | Description |
| :--- | :--- |
| `preparar` | Downloads `AllPrintings.sqlite` and `AllPricesToday.json` from MTGJSON and builds the local lookup database. |
| `capturar` | Captures new card images using a connected camera to expand the dataset. |
| `auditar` | Verifies whether bounding box geometry matches assigned class names and checks for duplicate images across splits. |
| `limpiar` | Filters out mislabeled annotations and copies only valid class-schema images to a clean directory. |
| `remapear` | Merges or removes classes in a copy of the dataset (used to merge Rare and Mythic classes). |
| `entrenar` | Trains YOLO11s using predefined regularization presets (`base`, `aug`, `aug_wd`, `aug_freeze`), fixed seed (`0`), and early stopping (`patience=25`). |
| `evaluar` | Computes Precision, Recall, mAP50, and mAP50-95 on validation or test splits. |
| `comparar` | Summarizes training runs (best epoch, mAP metrics, train/val box loss, and generalization gap). |
| `imagen` | Runs card detection, OCR title extraction, and price lookup on a static image. |
| `camara` | Runs real-time card detection and price lookup using a live webcam feed. |

### Quick Inference Examples

**Detect and price a card from an image:**
```bash
python mtg_pricer.py imagen --ruta path/to/card.jpg
```

**Run live webcam detection:**
```bash
python mtg_pricer.py camara
```

---

## References

* Jocher, G., & Qiu, J. (2024). *Ultralytics YOLO11*. https://github.com
* JaidedAI. *EasyOCR*. https://github.com
* Bachmann, M. *RapidFuzz*. https://github.com
* MTGJSON. *Magic: The Gathering card data in JSON format*. https://mtgjson.com
* Scryfall. *Scryfall API Documentation*. https://scryfall.com
