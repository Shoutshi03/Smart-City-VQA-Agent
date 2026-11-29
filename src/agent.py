import json
import os
import random
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import faiss
from dotenv import load_dotenv
from google.genai import Client, errors
from PIL import Image
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

DEFAULT_INDEX_PATH = BASE_DIR / "data" / "faiss_index.bin"
DEFAULT_METADATA_PATH = BASE_DIR / "data" / "metadata.json"
DEFAULT_PERCEPTION_MODEL = "google/siglip-base-patch16-224"
DEFAULT_PRIMARY_MODEL = "gemini-3.8-flash"
DEFAULT_FALLBACK_MODEL = "gemini-3.5-flash-lite"


class SmartCityAgent:
    """Multimodal Smart City VQA agent combining SigLIP+FAISS visual RAG with Gemini."""

    def __init__(
        self,
        index_path: str | Path = DEFAULT_INDEX_PATH,
        metadata_path: str | Path = DEFAULT_METADATA_PATH,
        primary_model: str | None = None,
        fallback_model: str | None = None,
        perception_model: Any | None = None,
        client: Any | None = None,
    ) -> None:
        resolved_index = self._resolve_path(index_path)
        resolved_meta = self._resolve_path(metadata_path)

        # 1. SigLIP perception engine
        self.model_name = DEFAULT_PERCEPTION_MODEL
        if perception_model is not None:
            self.perception_model = perception_model
        else:
            print(f"Initializing Perception Engine ({self.model_name})...")
            self.perception_model = SentenceTransformer(self.model_name)

        # 2. FAISS vector memory + JSON metadata
        self.index, self.metadata = self._load_memory(resolved_index, resolved_meta)

        # 3. Gemini client and model configuration
        if client is not None:
            self.client = client
        else:
            api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError(
                    f"API key not found. Add GEMINI_API_KEY to {ENV_PATH} "
                    "or set the GEMINI_API_KEY environment variable."
                )
            self.client = Client(api_key=api_key)

        self.primary_model = primary_model or os.getenv("GEMINI_MODEL", DEFAULT_PRIMARY_MODEL)
        self.fallback_model = fallback_model or os.getenv(
            "GEMINI_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL
        )

    @staticmethod
    def _resolve_path(path: str | Path) -> Path:
        p = Path(path)
        return p if p.is_absolute() else BASE_DIR / p

    @staticmethod
    def _load_memory(index_path: Path, metadata_path: Path) -> tuple[Any | None, list[dict[str, Any]]]:
        if not (index_path.exists() and metadata_path.exists()):
            print("Warning: FAISS index or metadata not found. Visual RAG is disabled.")
            return None, []

        index = faiss.read_index(str(index_path))
        with open(metadata_path, "r", encoding="utf-8") as f:
            raw_meta = json.load(f)

        metadata: list[dict[str, Any]] = []
        for item in raw_meta:
            if isinstance(item, dict):
                metadata.append(item)
            else:
                metadata.append({"image_path": str(item), "filename": Path(str(item)).name})

        print(f"Memory Loaded: {len(metadata)} scenes indexed.")
        return index, metadata

    @staticmethod
    def prepare_image(image: Image.Image, max_size: int = 1024) -> Image.Image:
        """Convert to RGB and resize in-place on a copy to bound inference latency."""
        img_copy = image.convert("RGB").copy()
        img_copy.thumbnail((max_size, max_size))
        return img_copy

    def search_similar_scenes(self, query_image: Image.Image, k: int = 2) -> list[dict[str, Any]]:
        """Retrieve top-k visually similar historical scenes from FAISS."""
        if self.index is None or not self.metadata or k <= 0:
            return []

        query_emb = self.perception_model.encode(query_image).reshape(1, -1).astype("float32")
        distances, indices = self.index.search(query_emb, min(k, len(self.metadata)))

        results: list[dict[str, Any]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1 or idx >= len(self.metadata):
                continue
            entry = dict(self.metadata[idx])
            rel_or_abs = Path(entry.get("image_path", ""))
            resolved = rel_or_abs if rel_or_abs.is_absolute() else BASE_DIR / rel_or_abs
            entry["resolved_path"] = str(resolved) if resolved.exists() else None
            entry["distance"] = float(dist)
            results.append(entry)
        return results

    def _build_prompt_and_contents(
        self,
        processed_image: Image.Image,
        question: str,
        similar_scenes: list[dict[str, Any]],
    ) -> tuple[list[Any], list[tuple[str, str]]]:
        """Build multimodal Gemini contents (prompt + current view + retrieved historical views)."""
        history_lines: list[str] = []
        historical_images: list[Image.Image] = []
        gallery_items: list[tuple[str, str]] = []

        for i, scene in enumerate(similar_scenes, start=1):
            label = scene.get("filename") or scene.get("image_path", f"scene_{i}")
            desc = scene.get("description", "").strip()
            dist = scene.get("distance")
            dist_str = f" (L2={dist:.2f})" if isinstance(dist, (int, float)) else ""
            detail = f": {desc}" if desc else ""
            history_lines.append(f"- Reference #{i} [{label}]{dist_str}{detail}")

            resolved_path = scene.get("resolved_path")
            if resolved_path:
                gallery_items.append((resolved_path, f"{label}{dist_str}"))
                try:
                    with Image.open(resolved_path) as hist_raw:
                        historical_images.append(self.prepare_image(hist_raw, max_size=512))
                except Exception:
                    pass

        history_str = "\n".join(history_lines) if history_lines else "No prior history available."
        image_note = (
            "The first image is the current camera view. Any subsequent images are visually "
            "similar historical reference scenes retrieved from memory."
            if historical_images
            else "The attached image is the current camera view."
        )

        prompt = f"""SYSTEM ROLE: You are a Woven City Smart Safety & Mobility Agent.
{image_note}

HISTORICAL MEMORY CONTEXT:
{history_str}

USER REQUEST:
{question.strip()}

TASK:
1. Analyze the current camera view for safety risks, pedestrians, vehicles, and traffic flow.
2. Compare with the retrieved historical reference scenes when relevant.
3. Provide a concise, actionable recommendation in English using a numbered list (1, 2, 3...).
"""
        contents: list[Any] = [prompt, processed_image, *historical_images]
        return contents, gallery_items

    def stream_vqa_response(
        self,
        image: Image.Image,
        question: str,
        k: int = 2,
        max_retries: int = 3,
    ) -> Iterator[tuple[str, list[tuple[str, str]], str]]:
        """Stream VQA response with exponential backoff on 429/503 and fallback model."""
        processed_image = self.prepare_image(image)
        similar_scenes = self.search_similar_scenes(processed_image, k=k)
        contents, gallery_items = self._build_prompt_and_contents(
            processed_image, question, similar_scenes
        )

        models_to_try = [self.primary_model]
        if self.fallback_model and self.fallback_model != self.primary_model:
            models_to_try.append(self.fallback_model)

        last_err: Exception | None = None
        for current_model in models_to_try:
            for attempt in range(max_retries):
                try:
                    stream = self.client.models.generate_content_stream(
                        model=current_model,
                        contents=contents,
                    )
                    accumulated = ""
                    for chunk in stream:
                        chunk_text = getattr(chunk, "text", None)
                        if chunk_text:
                            accumulated += chunk_text
                            yield accumulated, gallery_items, current_model
                    if not accumulated:
                        yield "", gallery_items, current_model
                    return
                except errors.APIError as exc:
                    last_err = exc
                    if getattr(exc, "code", None) in (503, 429) and attempt < max_retries - 1:
                        time.sleep((2 ** attempt) + random.uniform(0.1, 0.5))
                        continue
                    break
                except Exception as exc:
                    last_err = exc
                    break

        raise RuntimeError(f"Inference failed across models ({models_to_try}): {last_err}")

    def get_vqa_response(
        self,
        image: Image.Image,
        question: str,
        k: int = 2,
        max_retries: int = 3,
    ) -> str:
        """Run VQA inference and return the complete formatted response."""
        final_text = ""
        used_model = self.primary_model
        for text, _, model_name in self.stream_vqa_response(
            image=image, question=question, k=k, max_retries=max_retries
        ):
            final_text = text
            used_model = model_name
        return f"[Model: {used_model}]\n\n{final_text}"
