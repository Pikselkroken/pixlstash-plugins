# WD v3 Tagger

Tags pictures with one of SmilingWolf's WD v3 tagger models, picked in the
plugin's settings: ViT, SwinV2, ViT-Large or EVA02-Large.

PixlStash's own WD14 tagger runs one fixed model, WD ConvNeXt v3. On
SmilingWolf's published macro-F1 figures, SwinV2, ViT-Large and EVA02-Large
each score higher than it, in that order, and ViT scores about the same.
EVA02-Large, the default, scores highest. The two large models are also about
three times the size of the others, so they are slower.

It works like the built-in tagger: general tags only (no rating or character
tags), the same 0.85 default threshold, and the same dropped tags (`solo`,
`general`, `male_focus`, `meme`, `sensitive`). Pictures are turned upright by
their EXIF orientation first, and a video is tagged by its first frame. Each
tag is stored with its confidence.

**Captioning plugins load on PixlStash 1.10.0 and later.** Earlier releases
cannot load anything from `plugins/captioning/`.

## Install

Copy this whole folder into your user captioning plugin directory (take the
exact path from **Settings → Auto-tagging**) and restart PixlStash Server, or
run:

```bash
pixlstash-cli plugins install wd_v3_tagger
```

Then pick **WD v3 Tagger** as the tag plugin in **Settings → Auto-tagging**,
choose a model, and press its download button before the first run.

The download button fetches the default model, or the one the last batch
used, because PixlStash does not pass the saved settings to it yet. After you
switch models, the new one downloads on its first batch instead, and that
batch waits for it.

## Dependencies

None beyond what PixlStash already installs. `requirements.txt` lists what the
plugin imports (`onnxruntime`, `numpy`, `Pillow`, `huggingface_hub`,
`opencv-python-headless`) so it can be installed into a bare environment.
**Do not pip-install it into a working PixlStash environment**: it could move
`onnxruntime` or `numpy` underneath one. PixlStash ships `opencv-python`, which
provides the same `cv2` module as the headless package.

## Parameters

| Parameter | Type | Default | Meaning |
|-----------|------|---------|---------|
| `model` | select | `eva02-large` | `vit`, `swinv2`, `vit-large` or `eva02-large`. Changing it marks stored confidences stale, so PixlStash rewrites them. |
| `threshold` | number | `0.85` | Tags scored below this are dropped. Clamped to 0.01 to 1. |

The model version stored with each confidence names the model, the device it
ran on (`cpu` or `cuda`) and the ONNX Runtime release. The GPU and the CPU
give slightly different confidences, so moving to the other one, or to a new
ONNX Runtime release, marks stored confidences stale too.

## Models

Each model is downloaded from HuggingFace on first use, at a pinned revision,
into the normal HuggingFace cache. Only `model.onnx` and `selected_tags.csv`
are fetched. All four run locally: no picture leaves your machine.

| Key | Repository | Revision | Download | License |
|-----|------------|----------|----------|---------|
| `vit` | [SmilingWolf/wd-vit-tagger-v3](https://huggingface.co/SmilingWolf/wd-vit-tagger-v3) | `7f6b584` | about 380 MB | Apache 2.0 |
| `swinv2` | [SmilingWolf/wd-swinv2-tagger-v3](https://huggingface.co/SmilingWolf/wd-swinv2-tagger-v3) | `627aef9` | about 470 MB | Apache 2.0 |
| `vit-large` | [SmilingWolf/wd-vit-large-tagger-v3](https://huggingface.co/SmilingWolf/wd-vit-large-tagger-v3) | `ae469aa` | about 1.3 GB | Apache 2.0 |
| `eva02-large` | [SmilingWolf/wd-eva02-large-tagger-v3](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3) | `b25b82a` | about 1.3 GB | Apache 2.0 |

Downloaded models are listed under the plugin in **Settings → Auto-tagging**,
each with a delete button.

## Known limits

- It runs on the GPU only when PixlStash runs on CUDA and the installed ONNX
  Runtime has the CUDA provider. Otherwise it runs on the CPU. The GPU Docker
  image has that build. A pip install brings the CPU build, and PixlStash's
  start-up check says how to swap it.
- It has no Apple or AMD GPU path. On those machines it runs on the CPU.
- Pictures are tagged one at a time.
- PixlStash never unloads a third-party plugin, so a model stays in memory
  until the server restarts. Deleting it from the settings screen frees it.
- A picture that cannot be read or tagged is logged as a warning and left
  out of the result, so it stays waiting for tags. The rest of the batch is
  still stored. PixlStash holds back a file it cannot decode itself, and
  tries the others again on a later pass.

## Tested against

PixlStash `develop` (2.1.0.dev2, at `3cf2ef7`) on Linux under WSL2, with an
AMD Ryzen 9 5900X and an NVIDIA RTX 5090. All four models, at the revisions in
the table above, tagged two test photos, a copy turned by EXIF, a short video
and a file that is not a picture. They ran at a 0.35 threshold, so that more
tags could be compared, and once more at the 0.85 default.

| Model | CPU, per picture | RTX 5090, per picture |
|-------|------------------|-----------------------|
| `vit` | about 0.5 s | about 0.1 s |
| `swinv2` | about 0.8 s | about 0.1 s |
| `vit-large` | about 1.6 s | about 0.1 s |
| `eva02-large` | about 1.3 s | about 0.1 s |

Times include reading and decoding each file.

- CPU: `onnxruntime` 1.32.0, the build a pip install of PixlStash brings.
- GPU: `onnxruntime-gpu` 1.32.0 for CUDA 13, as in the GPU Docker image,
  with PixlStash's `torch` 2.15.0+cu132 loaded first, as the server does.
- At the 0.85 default the GPU and the CPU gave the same tags. Their
  confidences differed by 0.01 at most.
- The copy turned by EXIF got the photo's tags, except for three tags close
  to the threshold with `vit-large`. Fed sideways without the turn, the
  same picture got 3 to 11 different tags.
- The file that is not a picture was left out of the result with a logged
  warning. The rest of the batch kept its tags.
- Deleting a loaded model unloaded it and took it off the list. Downloading
  it again brought it back.
- `pixlstash-cli plugins test --image` and this repository's tests pass, with
  the model run included.

## License

MIT, see the [LICENSE](LICENSE) in this folder.

The four models are **Apache 2.0**, from SmilingWolf on HuggingFace.
