# Plant Disease Detection

Image classification for plant species and disease using an EfficientNetB0 feature extractor followed by a MobileNetV2 classifier. The model accepts 224 × 224 RGB images and predicts the combined plant/disease class labels saved in `models/class_names.json`.

## Datasets and terms

The training pipeline uses both FieldPlant and PlantDoc:

- **PlantDoc**: the authors' image-classification repository is pinned in `dataset_sources.json` to commit `5467f6012d78d1c446145d5f582da6096f852ae8`. Its repository provides the official `train/` and `test/` folders and an explicit CC BY 4.0 license. Cite Singh et al., [PlantDoc: A Dataset for Visual Plant Disease Detection](https://doi.org/10.1145/3371158.3371196), and retain the source license and attribution.
- **FieldPlant**: `dataset_sources.json` identifies the Roboflow Universe project, its YOLOv8 export format, and the FieldPlant paper citation. A [public download guide](https://github.com/fabeklou/leaf-disease-detection-yolov8) reports CC BY 4.0, but the project's current terms must be checked on the source page before downloading. The downloader requires an explicit `--accept-license` confirmation and a user-provided `ROBOFLOW_API_KEY`; it does not embed credentials or bypass access controls. The source page was not readable in the current environment, so its live availability and current terms remain unverified here.

Download and prepare both datasets:

```powershell
python -m pip install -r requirements-datasets.txt
$env:ROBOFLOW_API_KEY = "your Roboflow API key"
python download_datasets.py plantdoc
python download_datasets.py fieldplant --accept-license
```

PlantDoc comes from its pinned public GitHub release. FieldPlant is exported through Roboflow's supported SDK; its annotated boxes are cropped into class folders, keeping the provided train/validation/test partitions. Review the current FieldPlant source license before accepting. Keep downloaded data local; `data/` is git-ignored.

## Class mapping and splits

`plantdoc_class_map.json` contains explicit PlantDoc-to-canonical aliases for two grape classes. Add mappings only when class meanings genuinely match; unmapped labels retain their original names. FieldPlant labels also retain their source names unless the file is extended with a `"fieldplant"` mapping object. This avoids silently equating distinct disease taxonomies.

`train.py` combines both sources and writes `outputs/data_split.csv` with path, canonical label, source, and split columns. Existing official source test splits are preserved; an absent validation split is created from source training data. A source without official splits is split per class into reproducible train/validation/test partitions using `SEED`. Augmentation is applied only during training. The run writes a best-validation checkpoint, class names, a training summary, and curves.

Install the training dependencies (Python 3.10 or 3.11 recommended):

```powershell
python -m pip install -r requirements-train.txt
python -m unittest discover -s tests
python train.py
python evaluate.py --skip-plantdoc
streamlit run app.py
```

The FieldPlant downloader dependency is optional and is installed by `requirements-datasets.txt`. The full training run needs both datasets, TensorFlow, and enough local disk/RAM/accelerator resources. Existing MobileNetV2-only checkpoints are legacy artifacts and are not compatible with the new architecture; training writes `models/plant_disease_efficientnetb0_mobilenetv2.keras`.

If FieldPlant access or terms cannot be confirmed, the same pipeline can train on the licensed PlantDoc source alone with `python train.py --sources plantdoc`. Such a checkpoint is a PlantDoc-only baseline, not the requested FieldPlant+PlantDoc combined model.

The default initialization downloads ImageNet weights for both backbones. If the weight host is unavailable, `python train.py --sources plantdoc --no-pretrained` trains both backbones from random initialization end-to-end; expect lower performance and longer convergence.

The included no-pretrained PlantDoc checkpoint scored 4.24% accuracy on its held-out test split (236 images, 28 classes). It is not reliable for diagnosis; the application warns against using its predictions for plant-health decisions. FieldPlant access and usable pretrained weights are still needed for a meaningful combined model.

## Model and project files

| File | Purpose |
|---|---|
| `model.py` | EfficientNetB0 feature extractor followed by MobileNetV2 classifier |
| `dataset_pipeline.py` | Source discovery, explicit class mapping, and deterministic splits |
| `download_datasets.py` | Pinned PlantDoc download and authenticated Roboflow FieldPlant export |
| `train.py` | Combined training, class balancing, fine-tuning, checkpoints, and test metrics |
| `evaluate.py` | Evaluation on the saved test split and optional mapped PlantDoc images |
| `adapt_plantdoc.py` | Optional PlantDoc fine-tuning candidate using FieldPlant replay |
| `app.py` | Streamlit image prediction and model information |
| `config.py` | Dataset, model, and training paths/settings |
| `dataset_sources.json` | Dataset URLs, version, license notes, and attribution |
| `plantdoc_class_map.json` | Explicit PlantDoc class aliases |
| `requirements-train.txt` | Model and training dependencies |
| `requirements-datasets.txt` | Training dependencies plus the optional Roboflow downloader |

Scores are dataset- and split-specific, are not calibrated probabilities, and do not guarantee diagnosis. Verify the class mapping and dataset terms before using or redistributing any data.
