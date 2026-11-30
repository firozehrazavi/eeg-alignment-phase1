# Single 4-TRAIN-image CPU extraction — existing Colab, no new notebook

**Validated as of 2026-11-30:** GitHub Actions run [46367694428](https://github.com/firozehrazavi/eeg-alignment-phase1/actions/runs/46367694428) passed 13 architecture + 9 source-keyed unit tests + 1 **real OpenCLIP 3.3.0 API synthetic pixel** test, with random model weights and **no dataset tensors**. Native OpenCLIP `ViT-B-32` layer 6 produced `image_patches [1,49,768]`, caption vector `[1,512]`, and 8×512 text-span slots. This is a *technical contract*, not a semantic retrieval result.

**The user's existing Google Drive has the original images and caption metadata but not a verified pinned OpenCLIP weight file.** Source original `01_baseline.ipynb` / `02_loso.ipynb` use `CLIP_ARCH='ViT-B-32'`, `CLIP_PRETRAINED='openai'`. That exact official pretrained pair is chosen (not a LAION replacement) to minimize semantic-target drift. The one-time checkpoint download is permitted only when the researcher executes the explicit `--allow-checkpoint-download` command, and cached **on Google Drive**, not laptop C:.

Use **ONE code cell in an existing Colab notebook**, with runtime set to **CPU**, not GPU. No new Colab notebook.

```python
from google.colab import drive
drive.mount("/content/drive")
import os, subprocess, sys
repo = "/content/eeg-pr12-smoke"
branch = "research/guarded-patch-phrase-cpu-20261130"
source = "https://github.com/firozehrazavi/eeg-alignment-phase1.git"
if os.path.exists(repo):
    remote = subprocess.check_output(["git","-C",repo,"remote","get-url","origin"],text=True).strip()
    if remote != source:
        raise RuntimeError("Refusing to replace an unrelated local directory")
    subprocess.run(["git","-C",repo,"fetch","--depth","1","origin",branch],check=True)
    subprocess.run(["git","-C",repo,"checkout","--detach","FETCH_HEAD"],check=True)
else:
    subprocess.run(["git","clone","--depth","1","--branch",branch,source,repo],check=True)
subprocess.run([sys.executable,"-m","pip","install","-q","open_clip_torch==3.3.0"],check=True)
os.chdir(repo)
subprocess.run([sys.executable,"-m","scripts.colab_four_image_cpu_smoke",
                "--allow-checkpoint-download"],check=True)
```

Expected result (actual values remain **unmeasured** until run):
- The script first checks exact trusted SHA256 of `THINGS-EEG2/images_set/image_metadata.npy` and `eeg_results/cache/captions_blip_large.json`, checks JPEG bytes for `aardvark_01b.jpg` through `aardvark_04s.jpg`, and refuses changed data.
- Only then downloads/caches official OpenAI pretrained ViT-B/32 weights **once** to `MyDrive/eeg_results/cache/openclip_openai_b32_weights`, using the library's own source URL checksum; records full checkpoint SHA256.
- Extracts only 4 training images with 49×768 patch tokens and whole-caption/text-span embeddings; writes `MyDrive/eeg_results/clip_keyed_cpu_v1/train_00000_00003.pt` and sibling JSON manifest, validates SHA256 roundtrip.
- Idempotent: repeated execution validates the shard and exits without re-downloading. Output original 06b files unchanged. Official test images/EEG never opened.
- Errors are **stop conditions**: no hot fixes by ignoring hash or silently switching to a different pretrained CLIP model.

**Critical next scientific gate:** do NOT authorize full 16,540-image extraction or GPU train from a 4-image success alone. Separately lock raw EEG/image/BLIP provenance and a fit-only normalizer. Then profile a limited source-keyed 256-image extraction cost and check visual→phrase specificity and same-concept caption controls before proceeding. Image-free EEG→Caption remains text-candidate retrieval, not language generation.
