"""Download legally accessible dataset releases and prepare image-folder data."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from urllib.request import urlopen
import zipfile

from PIL import Image

from config import DATA_DIR

SOURCE_CONFIG = Path(__file__).resolve().parent / "dataset_sources.json"
PLANTDOC_URL = (
    "https://codeload.github.com/pratikkayal/PlantDoc-Dataset/zip/"
    "5467f6012d78d1c446145d5f582da6096f852ae8"
)


def _read_sources():
    with SOURCE_CONFIG.open(encoding="utf-8") as file:
        return json.load(file)


def _download(url, path):
    with urlopen(url, timeout=60) as response, path.open("wb") as target:
        shutil.copyfileobj(response, target)


def _safe_extract(archive, destination):
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe archive path: {member.filename}")
            target = (destination / Path(*path.parts)).resolve()
            if target != destination and destination not in target.parents:
                raise ValueError(f"Unsafe archive path: {member.filename}")
        bundle.extractall(destination)


def download_plantdoc(destination):
    destination = Path(destination)
    if (destination / "train").is_dir() and (destination / "test").is_dir():
        print(f"PlantDoc already exists at {destination}; leaving it unchanged.")
        return
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty dataset directory: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="plantdoc-download-") as temp:
        temp_path = Path(temp)
        archive = temp_path / "plantdoc.zip"
        _download(PLANTDOC_URL, archive)
        extracted = temp_path / "extracted"
        extracted.mkdir()
        _safe_extract(archive, extracted)
        repo_dir = extracted / f"PlantDoc-Dataset-{PLANTDOC_URL.rsplit('/', 1)[-1]}"
        if not repo_dir.is_dir():
            repo_dir = next(
                path for path in extracted.iterdir()
                if path.is_dir() and (path / "train").is_dir()
            )
        destination.mkdir(parents=True, exist_ok=True)
        for name in ("train", "test", "README.md", "LICENSE.txt"):
            source = repo_dir / name
            if source.is_dir():
                shutil.copytree(source, destination / name)
            elif source.is_file():
                shutil.copy2(source, destination / name)
    print(f"PlantDoc downloaded from pinned commit to {destination}")


def _safe_class_name(value):
    name = str(value).strip().replace("\\", "_").replace("/", "_")
    if not name or name in {".", ".."}:
        raise ValueError(f"Invalid dataset class name: {value!r}")
    return name


def prepare_fieldplant_export(export_dir, destination):
    """Crop YOLOv8 disease boxes into a class-folder image dataset."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "FieldPlant preparation needs PyYAML. Install requirements-train.txt."
        ) from exc

    export_dir = Path(export_dir)
    destination = Path(destination)
    metadata_path = export_dir / "data.yaml"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Roboflow export metadata not found: {metadata_path}")
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    names = metadata.get("names")
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or not names:
        raise ValueError("FieldPlant YOLO export must define class names in data.yaml.")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty dataset directory: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)

    crop_count = 0
    for split_name in ("train", "valid", "val", "test"):
        image_dir = export_dir / split_name / "images"
        label_dir = export_dir / split_name / "labels"
        if not image_dir.is_dir():
            continue
        output_split = "validation" if split_name in {"valid", "val"} else split_name
        for image_path in sorted(image_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in {
                ".jpg", ".jpeg", ".png", ".bmp"
            }:
                continue
            annotation = label_dir / f"{image_path.stem}.txt"
            if not annotation.is_file():
                continue
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                width, height = image.size
                for box_index, line in enumerate(
                    annotation.read_text(encoding="utf-8").splitlines()
                ):
                    values = line.split()
                    if len(values) < 5:
                        raise ValueError(f"Malformed YOLO box in {annotation}: {line}")
                    class_index = int(values[0])
                    class_name = names.get(class_index, names.get(str(class_index)))
                    if class_name is None:
                        raise ValueError(
                            f"Class index {class_index} is missing from {metadata_path}."
                        )
                    center_x, center_y, box_width, box_height = map(float, values[1:5])
                    left = max(0, int((center_x - box_width / 2) * width))
                    top = max(0, int((center_y - box_height / 2) * height))
                    right = min(width, int((center_x + box_width / 2) * width))
                    bottom = min(height, int((center_y + box_height / 2) * height))
                    if right <= left or bottom <= top:
                        continue
                    class_dir = destination / output_split / _safe_class_name(class_name)
                    class_dir.mkdir(parents=True, exist_ok=True)
                    relative_name = image_path.relative_to(export_dir).as_posix()
                    image_id = hashlib.sha1(relative_name.encode("utf-8")).hexdigest()[:10]
                    filename = f"{image_path.stem}_{image_id}_{box_index:03d}.jpg"
                    image.crop((left, top, right, bottom)).save(class_dir / filename)
                    crop_count += 1
    if not crop_count:
        raise ValueError(
            "No annotated FieldPlant boxes found in the YOLOv8 export; "
            "expected train/valid/test images and matching labels folders."
        )
    print(f"Prepared {crop_count} FieldPlant crops under {destination}")


def download_fieldplant(destination, workspace, project, version, accept_license):
    if not accept_license:
        raise ValueError(
            "Review the current Roboflow project license and pass --accept-license "
            "only if your intended use complies with it."
        )
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "Set ROBOFLOW_API_KEY in the environment; credentials are never stored "
            "in this repository."
        )
    try:
        from roboflow import Roboflow
    except ImportError as exc:
        raise RuntimeError(
            "Install the optional dataset downloader with "
            "`python -m pip install -r requirements-datasets.txt`."
        ) from exc

    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty dataset directory: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fieldplant-download-") as temp:
        export = (
            Roboflow(api_key=api_key)
            .workspace(workspace)
            .project(project)
            .version(version)
            .download("yolov8", location=str(Path(temp) / "export"))
        )
        prepare_fieldplant_export(export.location, destination)
    source = _read_sources()["fieldplant"]
    attribution = (
        f"Source: {source['universe_page']}\n"
        f"Paper: {source['attribution']}\n"
        f"License reported by a public download guide: {source['license']}\n"
        "Check the current source project terms before reuse or redistribution.\n"
        f"License reference: {source['license_url']}\n"
        "Images were cropped from the source YOLOv8 annotations for classification.\n"
    )
    (destination / "SOURCE_ATTRIBUTION.txt").write_text(
        attribution, encoding="utf-8"
    )
    print(f"FieldPlant export converted into class folders at {destination}")


def main():
    sources = _read_sources()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("plantdoc", "fieldplant", "all"))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--fieldplant-workspace", default=sources["fieldplant"]["workspace"])
    parser.add_argument("--fieldplant-project", default=sources["fieldplant"]["project"])
    parser.add_argument("--fieldplant-version", type=int, default=sources["fieldplant"]["version"])
    parser.add_argument(
        "--accept-license", action="store_true",
        help="Confirm you reviewed the current FieldPlant project terms.",
    )
    args = parser.parse_args()

    if args.dataset in ("plantdoc", "all"):
        download_plantdoc(args.data_dir / "plantdoc")
    if args.dataset in ("fieldplant", "all"):
        download_fieldplant(
            args.data_dir / "fieldplant",
            args.fieldplant_workspace,
            args.fieldplant_project,
            args.fieldplant_version,
            args.accept_license,
        )


if __name__ == "__main__":
    main()
