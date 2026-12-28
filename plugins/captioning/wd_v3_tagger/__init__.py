"""WD v3 tagger plugin for PixlStash.

Tags pictures with one of SmilingWolf's WD v3 tagger models, picked in the
plugin's settings: ViT, SwinV2, ViT-Large or EVA02-Large. PixlStash's own WD14
tagger runs one fixed model, ConvNeXt, and this plugin offers the other four.

Copy the whole ``wd_v3_tagger`` folder into your user captioning plugin
directory and restart PixlStash Server. See the README beside this file.
"""

from __future__ import annotations

import csv
import logging
import os
import threading
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download, scan_cache_dir, try_to_load_from_cache
from PIL import Image, ImageOps
from pixlstash.tagger_plugins.base import TaggerPlugin, TagResult

logger = logging.getLogger(__name__)

# key -> (HuggingFace repo, pinned commit). Keep in step with ``models`` below.
MODELS = {
    "vit": (
        "SmilingWolf/wd-vit-tagger-v3",
        "7f6b584d0bd3f55c4531f14ba3d4761b2bccdc0f",
    ),
    "swinv2": (
        "SmilingWolf/wd-swinv2-tagger-v3",
        "627aef95638667ddcaa3ac8ae625e88ea5b02f51",
    ),
    "vit-large": (
        "SmilingWolf/wd-vit-large-tagger-v3",
        "ae469aa2e4706a3af08d3673cf73a11d1add314c",
    ),
    "eva02-large": (
        "SmilingWolf/wd-eva02-large-tagger-v3",
        "b25b82a03f7282e41aa2f257a52c7583b710bd1c",
    ),
}
DEFAULT_MODEL = "eva02-large"
MODEL_FILE = "model.onnx"
LABEL_FILE = "selected_tags.csv"

DEFAULT_THRESHOLD = 0.85
# The same tags PixlStash's built-in WD14 tagger drops.
DROPPED_TAGS = frozenset({"solo", "general", "male_focus", "meme", "sensitive"})
# Videos are tagged by their first frame, as the built-in tagger does.
VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"})
GENERAL_CATEGORY = "0"


class WdV3Tagger(TaggerPlugin):
    """Tags pictures with a WD v3 model chosen in the plugin's settings."""

    name = "wd_v3_tagger"
    display_name = "WD v3 Tagger"
    description = "Tags with one of SmilingWolf's larger WD v3 tagger models."
    # The header, read without importing the plugin: keep the values literal.
    author = "IsoChronus <https://github.com/IsoChronus>"
    license = "MIT"
    models = [
        {
            "name": "SmilingWolf/wd-vit-tagger-v3",
            "license": "Apache-2.0",
            "revision": "7f6b584d0bd3f55c4531f14ba3d4761b2bccdc0f",
        },
        {
            "name": "SmilingWolf/wd-swinv2-tagger-v3",
            "license": "Apache-2.0",
            "revision": "627aef95638667ddcaa3ac8ae625e88ea5b02f51",
        },
        {
            "name": "SmilingWolf/wd-vit-large-tagger-v3",
            "license": "Apache-2.0",
            "revision": "ae469aa2e4706a3af08d3673cf73a11d1add314c",
        },
        {
            "name": "SmilingWolf/wd-eva02-large-tagger-v3",
            "license": "Apache-2.0",
            "revision": "b25b82a03f7282e41aa2f257a52c7583b710bd1c",
        },
    ]

    supports_tags = True
    supports_descriptions = False
    requires_download = True
    default_enabled = False

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._device = "cpu"
        self._session = None
        self._loaded_key: str | None = None
        # "cuda" or "cpu": where the loaded session runs, for model_version().
        self._run_on = "cpu"
        self._input_name = ""
        self._target_size = 0
        # Column indices of the general tags in the model output, and their
        # names with underscores already turned into spaces.
        self._tag_indices: list[int] = []
        self._tag_names: list[str] = []

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def parameter_schema(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "model",
                "label": "Model",
                "type": "select",
                "default": DEFAULT_MODEL,
                "options": [
                    {"value": "vit", "label": "ViT"},
                    {"value": "swinv2", "label": "SwinV2"},
                    {"value": "vit-large", "label": "ViT-Large"},
                    {"value": "eva02-large", "label": "EVA02-Large (most accurate)"},
                ],
                "description": "Which WD v3 model tags the pictures.",
            },
            {
                "name": "threshold",
                "label": "Confidence threshold",
                "type": "number",
                "default": DEFAULT_THRESHOLD,
                "min": 0.01,
                "max": 1.0,
                "step": 0.01,
                "description": "Tags scored below this are dropped.",
            },
        ]

    def model_version(self) -> str:
        """Name the loaded model, its pinned revision, and how it is run.

        PixlStash marks stored predictions stale when this changes, so a
        different model choice rewrites them. The device and the ONNX Runtime
        release are in it too, since the GPU and the CPU give slightly
        different confidences. The threshold is left out: the stored
        confidences do not depend on it.
        """
        key = self._loaded_key or DEFAULT_MODEL
        repo, revision = MODELS[key]
        return (
            f"{repo.split('/')[1]}-{revision[:7]}-{self._run_on}-ort{ort.__version__}"
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def setup(self, device: str) -> None:
        self._device = device

    def _model_key(self, parameters: dict[str, Any] | None) -> str:
        """The model asked for, else the one last loaded, else the default.

        The settings screen's download button passes no parameters, so the
        fallback to the loaded model is what lets it fetch the right one after
        a first batch. A saved value that is not a string is ignored like an
        unknown name, since a list or a dict cannot be looked up in MODELS.
        """
        key = (parameters or {}).get("model")
        if isinstance(key, str) and key in MODELS:
            return key
        return self._loaded_key or DEFAULT_MODEL

    def needs_download(self, parameters: dict[str, Any] | None = None) -> bool:
        repo, revision = MODELS[self._model_key(parameters)]
        return not all(
            isinstance(try_to_load_from_cache(repo, filename, revision=revision), str)
            for filename in (MODEL_FILE, LABEL_FILE)
        )

    def download(
        self,
        parameters: dict[str, Any] | None = None,
        progress_callback=None,
    ) -> None:
        self._fetch(self._model_key(parameters))

    @staticmethod
    def _fetch(key: str) -> tuple[str, str]:
        """Download (or find in the cache) one model's two files."""
        repo, revision = MODELS[key]
        model_path = hf_hub_download(repo, MODEL_FILE, revision=revision)
        label_path = hf_hub_download(repo, LABEL_FILE, revision=revision)
        return model_path, label_path

    def _providers(self) -> list:
        if self._device.startswith("cuda") and (
            "CUDAExecutionProvider" in ort.get_available_providers()
        ):
            options = {"arena_extend_strategy": "kSameAsRequested"}
            _, _, index = self._device.partition(":")
            if index.isdigit():
                options["device_id"] = int(index)
            return [("CUDAExecutionProvider", options), "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def init(self, parameters: dict[str, Any]) -> None:
        key = self._model_key(parameters)
        with self._lock:
            if self._session is not None and self._loaded_key == key:
                return
        # The download and load run outside the lock, so the settings screen's
        # calls into is_loaded() do not wait for a large model to arrive.
        model_path, label_path = self._fetch(key)
        indices, names = _read_general_tags(label_path)
        session = ort.InferenceSession(model_path, providers=self._providers())
        model_input = session.get_inputs()[0]
        with self._lock:
            # The input is NHWC with a square side, 448 for every v3 model.
            self._session = session
            self._input_name = model_input.name
            self._target_size = int(model_input.shape[1])
            self._tag_indices = indices
            self._tag_names = names
            self._loaded_key = key
            # ONNX Runtime falls back to the CPU when the CUDA provider cannot
            # start, so ask the session where it runs, not the device setting.
            cuda = session.get_providers()[0] == "CUDAExecutionProvider"
            self._run_on = "cuda" if cuda else "cpu"
            logger.info(
                "WD v3 tagger loaded %s on %s", MODELS[key][0], session.get_providers()
            )

    def unload(self) -> None:
        with self._lock:
            self._session = None
            self._loaded_key = None
            self._tag_indices = []
            self._tag_names = []

    def is_loaded(self) -> bool:
        with self._lock:
            return self._session is not None

    def list_downloaded_artifacts(self) -> list[dict[str, Any]]:
        artifacts = []
        for key, (repo, revision) in MODELS.items():
            paths = [
                try_to_load_from_cache(repo, filename, revision=revision)
                for filename in (MODEL_FILE, LABEL_FILE)
            ]
            if all(isinstance(path, str) for path in paths):
                artifacts.append(
                    {
                        "name": key,
                        "label": f"{repo} @ {revision[:7]}",
                        "size_bytes": sum(os.path.getsize(path) for path in paths),
                    }
                )
        return artifacts

    def delete_artifact(self, name: str) -> None:
        if name not in MODELS:
            raise ValueError(f"Unknown WD v3 model: {name!r}")
        repo, revision = MODELS[name]
        cache = scan_cache_dir()
        hashes = [
            rev.commit_hash
            for cached in cache.repos
            if cached.repo_id == repo and cached.repo_type == "model"
            for rev in cached.revisions
            if rev.commit_hash == revision
        ]
        if not hashes:
            raise ValueError(f"WD v3 model {name!r} is not downloaded")
        with self._lock:
            if self._loaded_key == name:
                self._session = None
                self._loaded_key = None
        cache.delete_revisions(*hashes).execute()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def tag_images(
        self,
        image_paths: list[str],
        parameters: dict[str, Any],
        preloaded: dict | None = None,
        stop_event=None,
    ) -> dict[str, list[TagResult]]:
        """Tag each picture, one at a time, with the loaded model.

        A picture that cannot be read or tagged is left out of the result.
        PixlStash then keeps it pending rather than storing it as tagged with
        nothing, and the rest of the batch is still stored. ``None`` is not
        used for it: PixlStash's tag path reads every value as a list.
        """
        try:
            threshold = float(parameters.get("threshold", DEFAULT_THRESHOLD))
        except (TypeError, ValueError):
            threshold = DEFAULT_THRESHOLD
        threshold = min(1.0, max(0.01, threshold))

        with self._lock:
            session = self._session
            input_name = self._input_name
            size = self._target_size
            indices = self._tag_indices
            names = self._tag_names

        results: dict[str, list[TagResult]] = {}
        for path in image_paths:
            if stop_event is not None and stop_event.is_set():
                break
            try:
                batch = _prepare(_open(path), size)
                probs = session.run(None, {input_name: batch})[0][0]
                tags = [
                    (names[i], float(probs[column]))
                    for i, column in enumerate(indices)
                    if probs[column] >= threshold
                ]
                tags.sort(key=lambda item: item[1], reverse=True)
                results[path] = [TagResult(tag=tag, confidence=p) for tag, p in tags]
            except Exception:
                logger.warning("WD v3 tagger could not tag %s", path, exc_info=True)
        return results


def _read_general_tags(label_path: str) -> tuple[list[int], list[str]]:
    """Return the output columns and display names of the general tags."""
    indices: list[int] = []
    names: list[str] = []
    with open(label_path, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        if header[:3] != ["tag_id", "name", "category"]:
            raise ValueError(f"Unexpected {LABEL_FILE} header: {header}")
        for column, row in enumerate(reader):
            raw = row[1]
            if row[2] != GENERAL_CATEGORY or raw in DROPPED_TAGS:
                continue
            tag = raw.replace("_", " ").strip().lower()
            if tag:
                indices.append(column)
                names.append(tag)
    return indices, names


def _open(path: str) -> Image.Image:
    """Open a picture upright, or the first frame of a video."""
    if os.path.splitext(path)[1].lower() not in VIDEO_EXTENSIONS:
        with Image.open(path) as image:
            # PixlStash turns pictures by their EXIF orientation before its own
            # taggers see them, so this does too.
            return ImageOps.exif_transpose(image)
    capture = cv2.VideoCapture(path)
    try:
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        raise ValueError(f"No frame could be read from {path}")
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def _prepare(image: Image.Image, size: int) -> np.ndarray:
    """Turn a picture into the model's input, as SmilingWolf's reference does.

    Transparency goes onto white, the picture is padded to a white square and
    resized, and the channels are reordered to BGR. Values stay in 0-255, as
    the reference passes them.
    """
    canvas = Image.new("RGBA", image.size, (255, 255, 255))
    canvas.alpha_composite(image.convert("RGBA"))
    rgb = canvas.convert("RGB")

    side = max(rgb.size)
    square = Image.new("RGB", (side, side), (255, 255, 255))
    square.paste(rgb, ((side - rgb.width) // 2, (side - rgb.height) // 2))
    if side != size:
        square = square.resize((size, size), Image.BICUBIC)

    array = np.asarray(square, dtype=np.float32)[:, :, ::-1]
    return np.expand_dims(array, axis=0)
