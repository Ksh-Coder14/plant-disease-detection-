# AI-Based Plant Leaf Disease Detection Using Deep Learning

A student project implementing plant-leaf image classification with **MobileNetV2 transfer learning**, TensorFlow/Keras, and Streamlit.

> This repository includes the trained field-adapted model and evaluation evidence, but not the datasets. The reported results cover an internal PlantVillage test set and a small 20-image PlantDoc grape test set; see `outputs/metrics.json` and the limitations below before interpreting them. Never present these results as a guarantee of field reliability.

## 1. Method

1. Read labelled images from class-specific folders.
2. Split images into training (70%), validation (15%), and test (15%) partitions using stratification.
3. Resize images to 224 × 224 RGB.
4. Apply training-only augmentation (flip, rotation, zoom, contrast).
5. Use ImageNet-pretrained MobileNetV2 as the feature extractor.
6. Train a new classification head, then fine-tune selected upper layers.
7. Evaluate on the held-out internal test set.
8. Optionally evaluate externally on PlantDoc after mapping its folder names to training class names.
9. Display predictions and available evaluation outputs in Streamlit.

## 2. Dataset layout

Use image-folder format:

```text
data/
  plantvillage/
    class_one/
      image001.jpg
    class_two/
      image002.jpg
  plantdoc/
    plantdoc_folder_one/
    plantdoc_folder_two/
```

The actual PlantVillage class folders are discovered automatically. The model class list is saved to `models/class_names.json`.

PlantDoc labels often differ from PlantVillage labels. `plantdoc_class_map.json` contains only the two grape labels used for field adaptation: generic grape leaves are treated as healthy, and grape black rot maps to the matching PlantVillage class. Do not force a mapping if the disease categories are not genuinely equivalent.

For a fair external evaluation, use a PlantDoc image set that has not been used for training or tuning. PlantVillage and PlantDoc can differ in image conditions and class taxonomy.

## 3. Install (Windows PowerShell)

Python 3.10 or 3.11 is recommended for broad TensorFlow compatibility.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-train.txt
```

If `py -3.11` is unavailable, install a supported Python version and create the environment with `python -m venv .venv`.

## 4. Train

Place PlantVillage training images under `data/plantvillage/`, then run:

```powershell
python train.py
```

Optional custom dataset path and epoch counts:

```powershell
python train.py --data "D:\datasets\PlantVillage" --epochs-head 12 --epochs-fine 8
```

To build the model without downloading ImageNet weights (not recommended for the main experiment):

```powershell
python train.py --no-pretrained
```

The first normal run may download ImageNet weights and requires an internet connection. Training time depends on dataset size and hardware.

Generated files:
- `models/plant_disease_mobilenetv2.keras`
- `models/class_names.json`
- `outputs/data_split.csv`
- `outputs/training_curves.png`

## 5. Evaluate

```powershell
python evaluate.py
```

For the downloaded PlantDoc archive, evaluate only its untouched test split:

```powershell
python evaluate.py --plantdoc "data\plantdoc-source\PlantDoc-Dataset-master\test"
```

Skip external PlantDoc evaluation:

```powershell
python evaluate.py --skip-plantdoc
```

Or specify its directory:

```powershell
python evaluate.py --plantdoc "D:\datasets\PlantDoc"
```

Generated files:
- `outputs/metrics.json`
- `outputs/classification_report.txt`
- `outputs/confusion_matrix.png`

The evaluation script reports internal test metrics separately from PlantDoc external metrics. PlantDoc is evaluated only for classes that have been explicitly mapped in `plantdoc_class_map.json`.

## 5. Adapt to grape field photos

The PlantDoc archive should be extracted to `data/plantdoc-source/PlantDoc-Dataset-master/`, preserving its official `train/` and `test/` folders. Adapt the classifier using only PlantDoc's training split and balanced PlantVillage replay:

```powershell
python adapt_plantdoc.py
```

The script holds out part of PlantDoc's training split for validation, leaves the official test split untouched, and writes a candidate model to `models/plant_disease_mobilenetv2_field_candidate.keras` with results in `outputs/plantdoc_adaptation.json`. Review the held-out results before replacing the production model. This small external test set is useful for detecting the original domain error but is not a guarantee of field reliability.

The current app uses the field-adapted checkpoint at `models/plant_disease_mobilenetv2.keras`; the original PlantVillage-only checkpoint is preserved as `models/plant_disease_mobilenetv2_plantvillage.keras`.

## 6. Run the application

```powershell
streamlit run app.py
```

The browser opens the local Streamlit interface. Upload a clear JPG or PNG leaf photograph and click **Analyse image**.

## 7. Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI and image prediction |
| `train.py` | Dataset split, transfer learning, fine-tuning |
| `model.py` | MobileNetV2 architecture |
| `evaluate.py` | Internal and optional external evaluation |
| `utils.py` | Dataset discovery, image loading, JSON helpers |
| `config.py` | Paths and hyperparameters |
| `plantdoc_class_map.json` | Explicit PlantDoc-to-training class mapping |
| `requirements.txt` | Runtime dependencies |
| `requirements-train.txt` | Training dependencies |

## 8. Notes and limitations

- The model predicts only the categories present in the training folders.
- A confidence score is not a calibrated probability or a guarantee of diagnosis.
- Image-only classification can be affected by lighting, background, camera quality, cultivar, growth stage, and disease similarity.
- External PlantDoc evaluation must use a defensible class mapping and report the number of evaluated images.
- Do not claim a metric until it has been produced by running evaluation on the actual held-out data.
- For research-quality evaluation, ensure near-duplicate images do not cross dataset splits. This starter project removes unreadable images but does not perform perceptual duplicate detection.
- Review dataset licenses and attribution requirements before redistributing data.

## 9. Troubleshooting

**Model not found:** Run `python train.py` first.

**Dataset folder not found:** Check that each class is a subfolder of `data/plantvillage`.

**Only one class detected:** Ensure at least two class subfolders contain supported image files.

**PlantDoc says no mapped classes:** Edit `plantdoc_class_map.json` using exact class names from `models/class_names.json`.

**TensorFlow installation issue:** Use Python 3.10 or 3.11 in a fresh virtual environment and install the pinned-compatible TensorFlow release available for your OS.
