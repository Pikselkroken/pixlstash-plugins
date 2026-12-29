"""Remove Background plugin for PixlStash.

Cuts the subject out of a picture with BiRefNet lite, and leaves the rest transparent
or fills it with one colour. The model runs on ONNX Runtime, which PixlStash
already ships, on the graphics card when ONNX Runtime can use it.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image, ImageChops, ImageColor
from pixlstash.image_plugins.base import ImagePlugin

logger = logging.getLogger(__name__)

MODEL_REPO = "onnx-community/BiRefNet_lite-ONNX"
MODEL_REVISION = "de15b22ba131738a16dff04aab8bdf8dc32e3ac1"
# The same model twice, and the masks are the same to the eye. Half precision is
# about five times faster on a graphics card, and two to five times slower on the
# processor.
CARD_FILE = "onnx/model_fp16.onnx"
PROCESSOR_FILE = "onnx/model.onnx"

# The input the model was trained on, from its preprocessor_config.json.
INPUT_SIZE = (1024, 1024)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_COLOUR = "#ffffff"
# A mask that never gets this sure of a pixel, out of 255, holds no subject.
MIN_SUBJECT = 128

CPU = "CPUExecutionProvider"
# In order of preference. The options are the ones that keep memory down on
# CUDA, and the model format CoreML needs for a model of this kind.
ACCELERATORS = [
    (
        "CUDAExecutionProvider",
        {
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
        },
    ),
    (
        "CoreMLExecutionProvider",
        {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"},
    ),
]


class RemoveBackground(ImagePlugin):
    """Cuts the subject out of every picture in the batch."""

    name = "remove_background"
    display_name = "Remove background"
    description = "Cuts out the subject, on a transparent or a plain background."
    # The header a tool reads to describe this plugin. Keep the values literal:
    # they are meant to be readable without importing the plugin.
    author = "IsoChronus <https://github.com/IsoChronus>"
    license = "MIT"
    models = [
        {
            "name": "onnx-community/BiRefNet_lite-ONNX",
            "license": "MIT",
            "revision": "de15b22ba131738a16dff04aab8bdf8dc32e3ac1",
        }
    ]

    supports_images = True
    supports_videos = False
    # Asks for the transparency a picture already has, so it can be kept.
    # A PixlStash that does not know this attribute sends an opaque picture.
    transparency = "rgba"

    def parameter_schema(self) -> list[dict[str, Any]]:
        # "string" with "enum" and not "select": the Filters dialog draws a
        # dropdown for the first and a text field for the second.
        return [
            {
                "name": "background",
                "label": "Background",
                "type": "string",
                "default": "transparent",
                "enum": ["transparent", "colour"],
                "enumLabels": {
                    "transparent": "Transparent",
                    "colour": "Fill with a colour",
                },
                "description": "Transparent pictures are saved as PNG.",
            },
            {
                "name": "colour",
                "label": "Fill colour",
                "type": "string",
                "default": DEFAULT_COLOUR,
                "description": (
                    "A hex code such as #00ff00, or a name such as white. Used "
                    "when the background is filled with a colour."
                ),
            },
            {
                "name": "device",
                "label": "Run on",
                "type": "string",
                "default": "auto",
                "enum": ["auto", "cpu"],
                "enumLabels": {
                    "auto": "Graphics card if possible",
                    "cpu": "Processor (slower)",
                },
                "description": (
                    "Pick the processor when another program, such as ComfyUI, "
                    "needs the graphics card."
                ),
            },
        ]

    def run(
        self,
        images: list[Image.Image],
        parameters: dict[str, Any] | None = None,
        progress_callback=None,
        error_callback=None,
        captions: list[str] | None = None,
    ) -> list[Image.Image]:
        """Return one cut-out per input, in the same order."""
        total = len(images)
        if not total:
            return []
        params = parameters or {}
        fill = params.get("background", "transparent") == "colour"
        colour = _parse_colour(params.get("colour", DEFAULT_COLOUR))
        if colour is None:
            if fill:
                return self._give_up(
                    images,
                    error_callback,
                    f"{params.get('colour')!r} is not a colour. Use a hex code "
                    "such as #00ff00, or a name such as white.",
                )
            colour = _parse_colour(DEFAULT_COLOUR)

        # Loaded for this run and dropped after it. The host makes a new module
        # and a new instance on every request and never calls an unload hook, so
        # a cached model would hold the graphics card with nothing to free it.
        self.report_progress(
            progress_callback,
            current=0,
            total=total,
            message="Loading the model. The first run downloads it",
        )
        try:
            session = _open_session(params.get("device", "auto") == "cpu")
        except Exception as exc:
            logger.exception("Could not load %s", MODEL_REPO)
            return self._give_up(
                images, error_callback, "Could not load the background model", exc
            )

        out: list[Image.Image] = []
        for index, image in enumerate(images):
            try:
                # None when the switch to the processor below failed.
                session = session or _open_session(cpu_only=True)
                # Outside the try, so that a broken picture costs only itself.
                rgb = _flatten(image, colour)
                try:
                    mask = _subject_mask(session, rgb)
                except Exception as exc:
                    if session.get_providers()[0] == CPU:
                        raise
                    # Most often a graphics card without enough free memory,
                    # and that would fail for every picture still to come.
                    logger.warning(
                        "%s could not run %s, so the rest of this run uses the "
                        "processor: %s",
                        session.get_providers()[0],
                        MODEL_REPO,
                        exc,
                    )
                    # Frees the card before the next load. The traceback holds
                    # the session as well.
                    session = exc.__traceback__ = None
                    session = _open_session(cpu_only=True)
                    mask = _subject_mask(session, rgb)
                if mask.getextrema()[1] < MIN_SUBJECT:
                    self.report_error(
                        error_callback,
                        index=index,
                        message="Found no subject to cut out, so nothing was changed",
                    )
                    out.append(image)
                else:
                    out.append(_compose(image, mask, colour, fill))
                self.report_progress(
                    progress_callback,
                    current=index + 1,
                    total=total,
                    message=(
                        f"Removed background {index + 1}/{total} "
                        f"on the {_device_label(session)}"
                    ),
                )
            except Exception as exc:
                logger.exception("Could not remove the background of image %d", index)
                self.report_error(
                    error_callback,
                    index=index,
                    message="Failed to remove the background",
                    details={"error": str(exc)},
                )
                # The untransformed original: the list must stay the same length
                # as the input, and the host sees that nothing changed.
                out.append(image)
        return out

    def _give_up(
        self,
        images: list[Image.Image],
        error_callback,
        message: str,
        exc: Exception | None = None,
    ) -> list[Image.Image]:
        """Report *message* for every picture and hand them all back as they are."""
        details = {"error": str(exc)} if exc else None
        for index in range(len(images)):
            self.report_error(
                error_callback, index=index, message=message, details=details
            )
        return list(images)


def _parse_colour(value: Any) -> tuple[int, int, int] | None:
    """*value* as an RGB triple, or ``None`` when it does not name a colour."""
    try:
        return ImageColor.getrgb(str(value).strip())[:3]
    except ValueError:
        return None


def _open_session(cpu_only: bool) -> ort.InferenceSession:
    """Open the model on the best device there is, or on the processor."""
    # ONNX Runtime reports to Microsoft which models are run, unless told not to.
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    # With it, ONNX Runtime holds a second block of memory from the second picture
    # on. That does not fit on a card with 4 GB, and each picture then takes
    # more than thirty times as long.
    options.enable_mem_pattern = False
    # Errors only. At its default it warns about every step of the half-precision
    # file that it cannot work out in advance.
    options.log_severity_level = 3

    available = ort.get_available_providers()
    accelerator = next((p for p in ACCELERATORS if p[0] in available), None)
    if accelerator and not cpu_only:
        if hasattr(ort, "preload_dlls"):
            # ONNX Runtime does not look for the CUDA libraries that pip installs,
            # and a single one it cannot find puts the whole session on the
            # processor. PixlStash loads them for its own models, but a run may
            # come before any of those. It does nothing on macOS.
            ort.preload_dlls()
        try:
            session = ort.InferenceSession(
                _download(CARD_FILE), options, providers=[accelerator, CPU]
            )
            if session.get_providers()[0] != CPU:
                return session
            reason = "ONNX Runtime did not accept it"
        except Exception as exc:
            reason = exc
        logger.warning(
            "Could not open %s on %s, using the processor: %s",
            MODEL_REPO,
            accelerator[0],
            reason,
        )
    # Needs about 1 GB less this way, at the same speed.
    options.enable_cpu_mem_arena = False
    return ort.InferenceSession(_download(PROCESSOR_FILE), options, providers=[CPU])


def _download(file: str) -> str:
    """The path of *file* in the Hugging Face cache, fetched when it is not there."""
    return hf_hub_download(MODEL_REPO, file, revision=MODEL_REVISION)


def _device_label(session: ort.InferenceSession) -> str:
    return "processor" if session.get_providers()[0] == CPU else "graphics card"


def _flatten(image: Image.Image, colour: tuple[int, int, int]) -> Image.Image:
    """*image* as RGB, with *colour* behind the transparency it may have."""
    if not image.has_transparency_data:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    flat = Image.new("RGB", image.size, colour)
    flat.paste(rgba, mask=rgba.getchannel("A"))
    return flat


def _subject_mask(session: ort.InferenceSession, rgb: Image.Image) -> Image.Image:
    """Run the model on *rgb* and return its mask at the picture's own size."""
    small = rgb.resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    pixels = (np.asarray(small, dtype=np.float32) / 255.0 - MEAN) / STD
    batch = pixels.transpose(2, 0, 1)[np.newaxis]
    logits = session.run(None, {session.get_inputs()[0].name: batch})[0]
    # The model gives logits, not a mask between 0 and 1.
    mask = 1.0 / (1.0 + np.exp(-np.squeeze(logits).astype(np.float32)))
    return Image.fromarray((mask * 255.0).round().astype(np.uint8)).resize(
        rgb.size, Image.Resampling.BILINEAR
    )


def _compose(
    image: Image.Image,
    mask: Image.Image,
    colour: tuple[int, int, int],
    fill: bool,
) -> Image.Image:
    """Put what *mask* keeps of *image* on *colour*, or on transparency."""
    backdrop = Image.new("RGB", image.size, colour)
    if fill:
        return Image.composite(_flatten(image, colour), backdrop, mask)
    alpha = mask
    if image.has_transparency_data:
        # What was transparent before stays transparent.
        alpha = ImageChops.multiply(mask, image.convert("RGBA").getchannel("A"))
    # Thumbnails and taggers drop the transparency and look at the colours under
    # it. Left alone, those are the old background, and the cut-out would look
    # and tag just like the picture it came from.
    shown = alpha.point(lambda value: 255 if value else 0)
    result = Image.composite(image.convert("RGB"), backdrop, shown)
    result.putalpha(alpha)
    return result


if __name__ == "__main__":
    # Enough of a check to catch the compositing going wrong. No model involved.
    red, blue, white = (200, 10, 20), (0, 0, 255), (255, 255, 255)
    picture = Image.new("RGB", (4, 1), red)
    half = Image.fromarray(np.array([[0, 1, 128, 255]], dtype=np.uint8))
    cut = _compose(picture, half, white, fill=False)
    assert cut.mode == "RGBA"
    assert np.asarray(cut)[0].tolist() == [
        [*white, 0],
        [*red, 1],
        [*red, 128],
        [*red, 255],
    ]
    filled = _compose(picture, half, blue, fill=True)
    assert filled.mode == "RGB"
    assert filled.getpixel((0, 0)) == blue and filled.getpixel((3, 0)) == red
    # Pixels that were transparent already stay so, in both modes.
    holed = picture.convert("RGBA")
    holed.putpixel((3, 0), (*red, 0))
    assert _compose(holed, half, white, fill=False).getpixel((3, 0)) == (*white, 0)
    assert _compose(holed, half, blue, fill=True).getpixel((3, 0)) == blue
    assert _parse_colour(" #00ff00 ") == (0, 255, 0)
    assert _parse_colour("#00ff0080") == (0, 255, 0)
    assert _parse_colour("no such colour") is None and _parse_colour(None) is None
    # A bad colour reports every picture and changes none, without a model.
    problems: list[dict[str, Any]] = []
    same = RemoveBackground().run(
        [picture, holed],
        {"background": "colour", "colour": "nope"},
        error_callback=problems.append,
    )
    assert same[0] is picture and same[1] is holed and len(problems) == 2
    print("ok")
