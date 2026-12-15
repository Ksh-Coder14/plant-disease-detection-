# Plant Disease Detection

Image classification for plant species and disease using EfficientNetB0 and MobileNetV2. EfficientNetB0 extracts 224 × 224 image features; projected feature maps feed MobileNetV2, and both feature streams are fused. The experimental hierarchical model has separate plant-type and combined plant/disease outputs. If evaluation shows it is suitable and it is approved, inference can choose the disease class only from the plant predicted by the plant head. This consistency check does not guarantee the plant or disease is correct; uncertain outputs must be reviewed. Until then, the app continues using the existing flat classifier.

## Datasets and terms

The training pipeline uses both FieldPlant and PlantDoc:

- **PlantDoc**: the authors' image-classification repository is pinned in `dataset_sources.json` to commit `5467f6012d78d1c446145d5f582da6096f852ae8`. Its repository provides the official `train/` and `test/` folders and an explicit CC BY 4.0 license. Cite Singh et al., [PlantDoc: A Dataset for Visual Plant Disease Detection](https://doi.org/10.1145/3371158.3371196), and retain the source license and attribution.
- **FieldPlant**: the downloaded [Kaggle version 1](https://www.kaggle.com/datasets/manhhoangvan/fieldplant) contains 5,156 JPEG images, YOLO annotations, and 27 labels. The included `data.yaml` declares CC BY 4.0, while Kaggle's dataset metadata reports the license as **Unknown**; verify the terms before redistribution. The current local copy is on `D:\Dataset\FieldPlant` (raw export and derived class crops). Dataset source details and the paper citation are in `dataset_sources.json`.

Download and prepare both datasets:

```powershell
python -m pip install -r requirements-datasets.txt
python download_datasets.py plantdoc
```

PlantDoc comes from its pinned public GitHub release. The FieldPlant archive was downloadable from Kaggle without API authentication in this environment. If Kaggle requires authentication in a future download, use its official CLI and configure a local API token; never commit the token. The archive has one training partition rather than separate validation/test folders, so held-out splits are created locally. The older Roboflow export route remains available with its supported SDK and requires `ROBOFLOW_API_KEY` plus explicit license acceptance.

## Class mapping and splits

`plantdoc_class_map.json` contains explicit PlantDoc-to-canonical aliases for two grape classes. Add mappings only when class meanings genuinely match; unmapped labels retain their original names. FieldPlant labels also retain their source names unless the file is extended with a `"fieldplant"` mapping object. This avoids silently equating distinct disease taxonomies.

`train.py` combines both sources and writes `outputs/data_split.csv` with path, canonical label, source, and split columns. PlantDoc's official test set is preserved. The FieldPlant YOLO boxes are cropped into leaf images; all crops from a single source photo stay in the same reproducible train/validation/test split to prevent image leakage. Augmentation is applied only during training. The run writes a best-validation candidate checkpoint, class names, a training summary, and curves.

The verified FieldPlant archive contains 5,156 source images, 5,156 matching annotation files, and 27 labels; the annotations produce 8,580 leaf crops. The current combined split has 8,203 training, 1,471 validation, and 1,478 test images across 50 classes. Training samples classes uniformly with replacement to reduce the strong source-class imbalance; validation and test retain their natural class frequencies.

The current training coverage is still inadequate for many labels: Apple Scab Leaf has 71 training images, Potato leaf early blight 92, Potato leaf late blight 82, Cherry leaf 40, and Soyabean leaf 48. Corn Charcoal has 1 image and Tomato bacterial wilt has 2. See `outputs/data_split.csv` for the full split counts. Collect more distinct, correctly diagnosed field images for these classes before relying on fine-grained disease predictions.

## Current flat-model held-out evaluation

Training and inference now use the same TensorFlow image decoding and resize path. With this consistent preprocessing, the current EfficientNetB0 + MobileNetV2 fused checkpoint achieved **50.95% top-1 accuracy** across the combined 1,478-image held-out test set, **53.86%** on the 1,242 FieldPlant test crops, and **35.59%** on the 236 PlantDoc test images. Combined macro F1 was 37.20%. The earlier 53.92% figure used a different inference resize path and is superseded. These results do not meet a 95% accuracy target and are not reliable enough for diagnosis; the 50-class output is strongly imbalanced, including rare classes with very little held-out evidence.

A plant-head candidate was trained for 2 classifier-head and 4 fine-tuning epochs. On the same held-out set and preprocessing path, its raw class accuracy was **46.68%**, its plant accuracy was **62.18%**, and its plant-constrained class accuracy was **28.89%**. It was therefore rejected and is not used by the app. The existing flat model remains active; adding a hierarchy by itself did not improve accuracy.

Install the training dependencies (Python 3.10 or 3.11 recommended):

```powershell
python -m pip install -r requirements-train.txt
python -m unittest discover -s tests
python train.py --fieldplant "D:\Dataset\FieldPlant\classification" --plantdoc "data\plantdoc"
python evaluate.py --skip-plantdoc
streamlit run app.py
```

Training needs both datasets, TensorFlow, and sufficient compute resources. `python train.py` writes the hierarchical checkpoint and labels separately from the legacy checkpoint. It warm-starts matching layers from the existing combined classifier when available, adds an auxiliary plant-type output, retains uniform-by-class sampling for the disease head, and loss-weights plant supervision to compensate for plants represented by different numbers of classes. The app uses the plant-aware checkpoint only when a matching approval record exists; until it is approved, it clearly identifies and uses the legacy flat classifier. Use `python evaluate.py --candidate` to evaluate an experimental checkpoint without overwriting the active model's saved metrics.

The prior flat checkpoint's held-out accuracy was 53.92% on 1,478 images. The hierarchical model must be evaluated on the same held-out split after training; no target such as 95% is guaranteed by this data or architecture.

If FieldPlant is unavailable, the same pipeline can train on PlantDoc alone with `python train.py --sources plantdoc`; such a checkpoint is not the requested combined-source model.

The default initialization loads ImageNet weights for both backbones. If those weights cannot be downloaded, `--no-pretrained` trains both backbones from random initialization and will generally need substantially longer to converge.

## Model and project files

| File | Purpose |
|---|---|
| `model.py` | EfficientNetB0/MobileNetV2 feature fusion with plant and class heads |
| `dataset_pipeline.py` | Source discovery, explicit class mapping, and deterministic splits |
| `plant_taxonomy.py` | Plant label parsing and plant-constrained class decoding |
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

## Streamlit Community Cloud deployment

Deploy `app.py` from the `nishithgopal-efficientnet-mobilenet-training` branch with Python 3.12 selected in Advanced settings. The evaluated checkpoint and inference path use TensorFlow 2.18.1; keep this version fixed for reproducible predictions. The reported deployment failure used Python 3.14, which has no compatible TensorFlow 2.18.1 wheel. Community Cloud does not let an existing app change Python versions in place, so create a replacement app with Python 3.12 (or delete and redeploy the existing app after saving its URL/settings). Do not switch to a newer TensorFlow version as a workaround without re-evaluating the model.
