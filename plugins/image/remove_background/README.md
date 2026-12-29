# Remove Background

Cuts the subject out of a picture. What is left becomes transparent, or is
filled with one colour of your choice.

The subject is found by BiRefNet lite, a model that separates the foreground
from the background. It handles thin and fine edges, and it needs no clicks and
no prompt, so a whole selection can be done in one go.

The original picture is never changed. PixlStash adds each result as a new
picture beside it.

## Install

Copy **`remove_background.py`**, the file and not this folder, into your user
image plugin directory; the image plugin loader only scans for `.py` files. It
appears in the Filters menu the next time that menu is listed, since image
plugins are re-scanned per request, so no restart is needed.

Transparent results need **PixlStash 2.1.1 or newer**. An older version has no
way to keep transparency, and saves the subject on the fill colour instead.

The model is downloaded the first time you run the plugin: 114 MB for the
graphics card, or 224 MB for the processor. The run waits for it, so start with
one picture.

## Dependencies

None beyond PixlStash itself. ONNX Runtime, huggingface_hub, numpy and Pillow
all ship with it. They are listed in `requirements.txt` so that the plugin says
what it imports.

Do not install `requirements.txt` into a working PixlStash without looking. The
packages `onnxruntime` and `onnxruntime-gpu` write to the same folder, and
putting the first over the second takes the graphics card away from every part
of PixlStash that uses it.

## Parameters

| Parameter | Type | Default | Meaning |
|-----------|------|---------|---------|
| `background` | choice | `transparent` | `transparent` saves a PNG with the background removed. `colour` fills the background instead. |
| `colour` | text | `#ffffff` | The fill colour, as a hex code or a name such as `white`. |
| `device` | choice | `auto` | `auto` uses the graphics card when ONNX Runtime can, and the processor when it cannot. `cpu` always uses the processor. |

**A picture without a clear subject is left alone.** The plugin says so for that
picture, and no copy is added. The same goes for a picture that fails.

**A colour it cannot read stops the run.** Nothing is changed, rather than a
whole batch being filled with a colour you did not ask for.

**Transparency a picture already has is kept.** The cut-out only ever removes
more.

**The fill colour matters for transparent results too.** Thumbnails and the
taggers do not see transparency, they see the colour stored under it. The plugin
stores the fill colour there, so the subject shows on white by default and the
old background does not end up in the tags.

**If the graphics card runs out of memory**, the rest of the run moves to the
processor, and the progress text says which of the two is in use. Pick `cpu`
yourself when another program, such as ComfyUI, needs the card.

The model looks at the picture at 1024 by 1024 pixels, and the mask is scaled
back up to the full size. On a very large picture the edge is therefore softer
than the picture itself.

**On the processor it needs about 8 GB of free memory** while it runs, whatever
the size of the picture, and it takes about 10 to 40 seconds per picture. On a
graphics card it needs about 4 GB there, and it takes about a second per picture
once the model is loaded.

Video is not supported (`supports_videos = False`), and PixlStash skips animated
pictures.

Running `remove_background.py` directly executes a handful of assertions over
the compositing and prints `ok`. It does not download the model.

## Models

| Model | License | Revision | Download |
|-------|---------|----------|----------|
| [onnx-community/BiRefNet_lite-ONNX](https://huggingface.co/onnx-community/BiRefNet_lite-ONNX) | MIT | `de15b22ba131738a16dff04aab8bdf8dc32e3ac1` | 114 MB (`model_fp16.onnx`, graphics card) or 224 MB (`model.onnx`, processor) |

This is the ONNX version of
[ZhengPeng7/BiRefNet_lite](https://huggingface.co/ZhengPeng7/BiRefNet_lite),
also MIT. The revision is pinned, so the files cannot change under you. They hold
a model and no code, and they are kept in the normal Hugging Face cache.

The pictures stay on your machine. The download is the only thing the plugin
uses the network for.

## Tested against

- PixlStash `develop` with ONNX Runtime 1.32.0 on Linux, on a CUDA graphics card
  and on the processor.
- Installed with `pixlstash-cli plugins install` and run on the card through the
  app's API, on a JPEG and a PNG: with a transparent result, with a green
  background, and with a colour that cannot be read.
- A card that runs out of memory was played by a stand-in, with the download of
  the processor file failing at first.

Not tested on Windows or macOS.

## License

MIT, see the [LICENSE](LICENSE) in this folder.
