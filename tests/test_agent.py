import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import numpy as np
from google.genai import errors
from PIL import Image

import app
from src.agent import SmartCityAgent
from src.indexer import create_faiss_index


class FakeEncoder:
    """Deterministic lightweight encoder for testing FAISS indexing and retrieval."""

    def encode(self, image: Image.Image) -> np.ndarray:
        arr = np.asarray(image.resize((4, 4)), dtype="float32").mean(axis=(0, 1))
        vec = np.zeros(8, dtype="float32")
        vec[:3] = arr / 255.0
        return vec


class FakeModels:
    def __init__(self, fail_primary: bool = False):
        self.fail_primary = fail_primary
        self.calls: list[str] = []

    def generate_content_stream(self, model: str, contents: list):
        self.calls.append(model)
        if self.fail_primary and model == "primary-model":
            raise errors.APIError(503, {"error": {"message": "Service unavailable"}}, None)
        return iter(
            [
                SimpleNamespace(text="1. Clear crosswalk. "),
                SimpleNamespace(text="2. Safe to proceed."),
            ]
        )


class FakeClient:
    def __init__(self, fail_primary: bool = False):
        self.models = FakeModels(fail_primary=fail_primary)


class SmartCityTests(unittest.TestCase):
    def test_prepare_image_resizes_and_converts_rgba(self):
        img = Image.new("RGBA", (2048, 1024), (255, 0, 0, 128))
        processed = SmartCityAgent.prepare_image(img, max_size=1024)
        self.assertEqual(processed.mode, "RGB")
        self.assertLessEqual(max(processed.size), 1024)

    def test_indexer_and_agent_rag_streaming(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "imgs"
            img_dir.mkdir()

            Image.new("RGB", (200, 200), (255, 0, 0)).save(img_dir / "scene_a.jpg")
            Image.new("RGB", (200, 200), (0, 0, 255)).save(img_dir / "scene_b.png")
            (img_dir / "annotations.json").write_text(
                json.dumps({"scene_a.jpg": {"description": "Crosswalk with red car", "tags": ["crosswalk"]}}),
                encoding="utf-8",
            )

            idx_path = tmp_path / "faiss_index.bin"
            meta_path = tmp_path / "metadata.json"
            count = create_faiss_index(
                image_dir=img_dir,
                index_path=idx_path,
                metadata_path=meta_path,
                model=FakeEncoder(),
            )
            self.assertEqual(count, 2)
            self.assertTrue(idx_path.exists())
            self.assertTrue(meta_path.exists())

            agent = SmartCityAgent(
                index_path=idx_path,
                metadata_path=meta_path,
                primary_model="primary-model",
                fallback_model="fallback-model",
                perception_model=FakeEncoder(),
                client=FakeClient(fail_primary=False),
            )
            query = Image.new("RGB", (100, 100), (250, 5, 5))
            results = agent.search_similar_scenes(query, k=1)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["filename"], "scene_a.jpg")
            self.assertEqual(results[0]["description"], "Crosswalk with red car")

            response = agent.get_vqa_response(query, "Is it safe to cross?", k=1)
            self.assertIn("[Model: primary-model]", response)
            self.assertIn("1. Clear crosswalk. 2. Safe to proceed.", response)

    def test_fallback_on_api_503(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_client = FakeClient(fail_primary=True)
            agent = SmartCityAgent(
                index_path=tmp_path / "missing.bin",
                metadata_path=tmp_path / "missing.json",
                primary_model="primary-model",
                fallback_model="fallback-model",
                perception_model=FakeEncoder(),
                client=fake_client,
            )
            query = Image.new("RGB", (64, 64), (10, 10, 10))
            response = agent.get_vqa_response(query, "Check hazards", max_retries=1)
            self.assertIn("[Model: fallback-model]", response)
            self.assertEqual(fake_client.models.calls, ["primary-model", "fallback-model"])

    def test_app_predict_validates_inputs(self):
        outputs = list(app.predict(None, ""))
        self.assertEqual(len(outputs), 1)
        self.assertIn("Please upload an urban scene", outputs[0][0])
        self.assertEqual(outputs[0][1], [])


if __name__ == "__main__":
    unittest.main()
