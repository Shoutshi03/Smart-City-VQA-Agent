import argparse
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE_DIR = BASE_DIR / "data" / "sample_images"
DEFAULT_INDEX_PATH = BASE_DIR / "data" / "faiss_index.bin"
DEFAULT_METADATA_PATH = BASE_DIR / "data" / "metadata.json"
DEFAULT_MODEL_NAME = "google/siglip-base-patch16-224"
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def _load_annotations(image_dir: Path) -> dict[str, dict[str, Any]]:
    """Load optional per-image annotations from annotations.json if present."""
    annotations_file = image_dir / "annotations.json"
    if not annotations_file.exists():
        return {}
    try:
        with open(annotations_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        print(f"Warning: Could not read {annotations_file}: {exc}")
        return {}


def _to_portable_path(path: Path) -> str:
    """Return a POSIX path relative to BASE_DIR when possible."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(BASE_DIR).as_posix()
    except ValueError:
        return resolved.as_posix()


def create_faiss_index(
    image_dir: Path | str = DEFAULT_IMAGE_DIR,
    index_path: Path | str = DEFAULT_INDEX_PATH,
    metadata_path: Path | str = DEFAULT_METADATA_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    model: SentenceTransformer | None = None,
) -> int:
    """Encode images in image_dir with SigLIP and save a FAISS L2 index + JSON metadata."""
    img_dir = Path(image_dir)
    idx_path = Path(index_path)
    meta_path = Path(metadata_path)

    if not img_dir.exists():
        print(f"Image directory not found: {img_dir}")
        return 0

    image_paths = sorted(
        p for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not image_paths:
        print(f"No supported images found in {img_dir}")
        return 0

    encoder = model or SentenceTransformer(model_name)
    annotations = _load_annotations(img_dir)

    print(f"Processing {len(image_paths)} urban scenes...")
    embeddings: list[np.ndarray] = []
    metadata_records: list[dict[str, Any]] = []

    for img_path in image_paths:
        try:
            with Image.open(img_path) as raw_img:
                img = raw_img.convert("RGB")
                img.thumbnail((1024, 1024))
                embedding = encoder.encode(img)

            embeddings.append(embedding)
            ann = annotations.get(img_path.name, {})
            metadata_records.append(
                {
                    "image_path": _to_portable_path(img_path),
                    "filename": img_path.name,
                    "description": str(ann.get("description", "")),
                    "tags": list(ann.get("tags", [])) if isinstance(ann.get("tags"), list) else [],
                }
            )
        except Exception as exc:
            print(f"Error processing {img_path.name}: {exc}")

    if not embeddings:
        print("No valid embeddings generated.")
        return 0

    matrix = np.asarray(embeddings, dtype="float32")
    index = faiss.IndexFlatL2(matrix.shape[1])
    index.add(matrix)

    idx_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(idx_path))
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata_records, f, indent=2, ensure_ascii=False)

    print(f"FAISS index saved to {idx_path} ({len(metadata_records)} images indexed)")
    return len(metadata_records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS visual memory index for SmartCityAgent.")
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--index-path", type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    args = parser.parse_args()

    create_faiss_index(
        image_dir=args.image_dir,
        index_path=args.index_path,
        metadata_path=args.metadata_path,
        model_name=args.model_name,
    )


if __name__ == "__main__":
    main()
