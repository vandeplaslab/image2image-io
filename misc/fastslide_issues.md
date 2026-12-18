# fastslide issues found while integrating it into image2image-io

Draft issue reports for https://github.com/NKI-AI/fastslide, for review before filing.
Every snippet is self-contained: it writes a small synthetic file with tifffile and prints the result, so no private
data is needed. The outputs shown were produced by running the snippets.

Environment (applies to all issues):

- fastslide 0.8.7 (wheel `cp312-abi3-macosx_11_0_arm64`)
- Python 3.12.13, numpy 2.5.5, tifffile 2026.12.12
- macOS 27.0.1, arm64

Summary, most severe first:

| # | Issue | Kind | Severity |
|---|-------|------|----------|
| 1 | OME-TIFF named `.tif`/`.tiff` is read as Generic TIFF; planar channels and pyramid levels get mixed up | Bug, silent wrong data | High |
| 2 | Aperio reader returns a blank image instead of raising when tiles fail to decode | Bug, silent wrong data | High |
| 3 | OME-TIFF reader ignores pyramid levels stored as SubIFDs | Bug / missing feature | High |
| 4 | Uncompressed (compression=1) tiles are not supported | Missing feature | Medium |
| 5 | Grayscale uint16 CZI is returned as 3-channel RGB | Bug | Medium |
| 6 | `SlideImageView` does not keep its parent `FastSlide` open | Bug | Low |
| 7 | No way to read a subset of channels | Feature request | Medium |
| 8 | `FastSlide` cannot be pickled | Feature request | Low |
| 9 | Documentation describes an older API | Docs | Low |

---

## 1. OME-TIFF named `.tif`/`.tiff` is read as Generic TIFF, mixing up planar channels and pyramid levels

**Summary.** Format detection seems to use the file extension only. An OME-TIFF saved with a plain `.tiff` extension
(common in practice) goes to the Generic TIFF reader, which ignores the OME-XML. For a planar multichannel image
with a SubIFD pyramid, the Generic TIFF reader then reports 1 channel, returns only channel 0 at full resolution, and
lists every lower-resolution (level, channel) page as its own pyramid level. No error or warning is raised, so
callers silently get the wrong data. The same bytes named `.ome.tiff` are read with the correct 3 channels (but see
issue 3).

**Reproduction.**

```python
import tempfile
from pathlib import Path

import fastslide
import numpy as np
import tifffile

tmp = Path(tempfile.mkdtemp())
image = np.random.default_rng(0).integers(0, 255, (3, 1024, 1024), dtype=np.uint8)
levels = [image, image[:, ::2, ::2], image[:, ::4, ::4]]
for name in ["planar.ome.tiff", "planar.tiff"]:
    path = tmp / name
    with tifffile.TiffWriter(path, ome=True) as writer:
        kwargs = {"tile": (256, 256), "photometric": "minisblack", "compression": "zlib"}
        writer.write(levels[0], subifds=2, metadata={"axes": "CYX"}, **kwargs)
        for level in levels[1:]:
            writer.write(np.ascontiguousarray(level), subfiletype=1, **kwargs)
    slide = fastslide.FastSlide.from_file_path(path)
    print(name, slide.format, "channels:", slide.num_channels, "levels:", slide.level_dimensions)
    for index, (width, height) in enumerate(slide.level_dimensions):
        plane = slide.read_region((0, 0), index, (width, height)).to_separate().numpy().reshape(-1, height, width)[0]
        found = [(lv, ch) for lv, data in enumerate(levels) for ch in range(3)
                 if data[ch].shape == plane.shape and np.array_equal(data[ch], plane)]
        print(f"  level {index}: first plane is (true level, channel) {found}")
```

**Observed.**

```
planar.ome.tiff OME-TIFF channels: 3 levels: ((1024, 1024),)
  level 0: first plane is (true level, channel) [(0, 0)]
planar.tiff Generic TIFF channels: 1 levels: ((1024, 1024), (512, 512), (512, 512), (512, 512), (256, 256), (256, 256), (256, 256))
  level 0: first plane is (true level, channel) [(0, 0)]
  level 1: first plane is (true level, channel) [(1, 0)]
  level 2: first plane is (true level, channel) [(1, 1)]
  level 3: first plane is (true level, channel) [(1, 2)]
  level 4: first plane is (true level, channel) [(2, 0)]
  level 5: first plane is (true level, channel) [(2, 1)]
  level 6: first plane is (true level, channel) [(2, 2)]
```

**Expected.** Detect OME-TIFF from the OME-XML in the first `ImageDescription` rather than from the extension. At a
minimum, the Generic TIFF reader should not report channel pages as pyramid levels: it should either read them as
channels or raise an error for layouts it does not support.

---

## 2. Aperio reader returns a blank image instead of raising when tiles fail to decode

**Summary.** When tiles cannot be decoded, `read_region` on an Aperio slide returns normally with every pixel set
to 255. The only sign of failure is a stack trace per tile printed straight to stderr (not through Python
`logging` or `warnings`). The Generic TIFF reader raises `RuntimeError` for the same failure (issue 4), which is the
behaviour I would expect.

**Reproduction.** Uncompressed tiles are used here only because they trigger a decode failure (issue 4). Any decode
error on this code path behaves the same way.

```python
import tempfile
from pathlib import Path

import fastslide
import numpy as np
import tifffile

path = Path(tempfile.mkdtemp()) / "slide.svs"
image = np.random.default_rng(0).integers(0, 255, (1024, 1024, 3), dtype=np.uint8)
description = "Aperio Image Library v12.0.15\r\n1024x1024 [0,0 1024x1024] (256x256)|MPP = 0.5"
with tifffile.TiffWriter(path) as writer:
    writer.write(image, tile=(256, 256), photometric="rgb", compression=None, description=description)
    writer.write(image[::2, ::2], tile=(256, 256), photometric="rgb", compression=None, description=description,
                 subfiletype=1)
slide = fastslide.FastSlide.from_file_path(path)
region = slide.read_region((0, 0), 0, (1024, 1024)).to_interleaved().numpy()
print(slide.format, "no exception; matches source:", np.array_equal(region, image), "unique values:", np.unique(region))
```

**Observed** (stdout; stderr additionally gets one multi-line stack trace per tile):

```
Aperio no exception; matches source: False unique values: [255]
```

**Expected.** `read_region` raises when any tile in the requested region cannot be decoded, as the Generic TIFF
reader does. Diagnostics would ideally go through Python's `logging`/`warnings`, not straight to stderr.

---

## 3. OME-TIFF reader ignores pyramid levels stored as SubIFDs

**Summary.** OME-TIFF stores reduced-resolution levels as SubIFDs of each full-resolution page (this is what
tifffile, bioformats2raw/raw2ometiff, QuPath and image2image-io write). fastslide reports only the full-resolution
level for such files, so any overview or thumbnail needs a full-resolution decode. For a 100k x 50k slide that
makes zoomed-out access impractical.

**Reproduction.**

```python
import tempfile
from pathlib import Path

import fastslide
import numpy as np
import tifffile

path = Path(tempfile.mkdtemp()) / "pyramid.ome.tiff"
image = np.random.default_rng(0).integers(0, 255, (2048, 2048, 3), dtype=np.uint8)
with tifffile.TiffWriter(path, ome=True) as writer:
    kwargs = {"tile": (256, 256), "photometric": "rgb", "compression": "zlib"}
    writer.write(image, subifds=2, **kwargs)
    writer.write(image[::2, ::2], subfiletype=1, **kwargs)
    writer.write(image[::4, ::4], subfiletype=1, **kwargs)
with tifffile.TiffFile(path) as tif:
    print("tifffile levels:", [level.shape for level in tif.series[0].levels])
print("fastslide level_dimensions:", fastslide.FastSlide.from_file_path(path).level_dimensions)
```

**Observed.**

```
tifffile levels: [(2048, 2048, 3), (1024, 1024, 3), (512, 512, 3)]
fastslide level_dimensions: ((2048, 2048),)
```

**Expected.** `level_dimensions == ((2048, 2048), (1024, 1024), (512, 512))`. The same happens for multichannel (CYX)
OME-TIFFs.

---

## 4. Uncompressed (compression=1) tiles are not supported

**Summary.** Tiles with `Compression = 1` (none) fail with `Unsupported compression scheme 1`. Uncompressed tiled
TIFFs are common for intermediate and exported data. (On Aperio files the same failure is silent, see issue 2.)

**Reproduction.**

```python
import tempfile
from pathlib import Path

import fastslide
import numpy as np
import tifffile

path = Path(tempfile.mkdtemp()) / "uncompressed.tiff"
image = np.random.default_rng(0).integers(0, 255, (1024, 1024, 3), dtype=np.uint8)
tifffile.imwrite(path, image, tile=(256, 256), photometric="rgb", compression=None)
try:
    fastslide.FastSlide.from_file_path(path).read_region((0, 0), 0, (1024, 1024))
except RuntimeError as error:
    print(str(error).splitlines()[0])
```

**Observed.**

```
Failed to read region: Failed to read tile/strip 0 from page 0: Unsupported compression scheme 1 on page 0
```

(the tile index in the message varies between runs.)

**Expected.** Uncompressed tiles are read (they only need copying).

---

## 5. Grayscale uint16 CZI is returned as 3-channel RGB

**Summary.** A single-channel uint16 CZI (czifile reports shape `(..., 1920, 1920, 1)`, dtype uint16) is reported
by fastslide as `ImageFormat.RGB` with 3 channels named Red/Green/Blue. All three channels hold the same data. The
same happened with a larger brightfield Gray16 CZI. This triples memory and I/O, and callers treat a grayscale image
as RGB.

**Reproduction.** Needs a CZI file. `2d-image.czi` from the image2image-io test data
(`tests/_test_data/2d-image.czi` in https://github.com/vandeplaslab/image2image-io) shows it:

```python
import czifile
import fastslide
import numpy as np

path = "2d-image.czi"
with czifile.CziFile(path) as czi:
    print("czifile:", czi.shape, czi.axes, czi.dtype)
slide = fastslide.FastSlide.from_file_path(path)
region = slide.read_region((0, 0), 0, (64, 64))
array = region.to_interleaved().numpy()
print("fastslide:", region.format, region.channels, region.dtype, [c.get("name") for c in slide.channel_metadata],
      "channels identical:", np.array_equal(array[..., 0], array[..., 1]) and np.array_equal(array[..., 1], array[..., 2]))
```

**Observed.**

```
czifile: (1, 1, 1, 1, 1, 1, 1, 1, 1, 1920, 1920, 1) BVIHRSCTZYX0 uint16
fastslide: ImageFormat.RGB 3 uint16 ['Red', 'Green', 'Blue'] channels identical: True
```

**Expected.** `ImageFormat.GRAY` with 1 channel for `Gray16` (and `Gray8`) pixel types. Only `Bgr24`/`Bgr48` should
map to RGB.

---

## 6. `SlideImageView` does not keep its parent `FastSlide` open

**Summary.** A view from `slide.images[i]` becomes unusable once the parent `FastSlide` is garbage collected, so this
common pattern fails:

```python
import tempfile
from pathlib import Path

import fastslide
import numpy as np
import tifffile

path = Path(tempfile.mkdtemp()) / "image.tiff"
tifffile.imwrite(path, np.zeros((512, 512, 3), dtype=np.uint8), tile=(256, 256), photometric="rgb",
                 compression="zlib")
view = fastslide.FastSlide.from_file_path(path).images[0]
view.read_region((0, 0), 0, (16, 16))
```

**Observed.**

```
RuntimeError: Cannot access image: slide reader is closed
```

**Expected.** The view holds a reference to its parent, so the parent stays open while any view is alive.

---

## 7. Feature request: read a subset of channels

`read_region` always decodes every channel. For multiplexed images (CODEX/CyCIF/mIF with 20-60 channels) that are
viewed one channel at a time, this costs a lot. On a 24-channel OME-TIFF, a 1024 x 1024 single-channel crop took
about 50 ms through fastslide against about 12 ms with tifffile, which only decodes the requested plane. Something
like `read_region(..., channels=[3])` would fix it. Earlier documentation mentioned `set_visible_channels`, which is
not in 0.8.7.

---

## 8. Feature request: picklable `FastSlide`

`pickle.dumps(fastslide.FastSlide.from_file_path(path))` raises
`TypeError: cannot pickle 'fastslide._fastslide.FastSlide' object`. That rules out dask graphs that capture a slide
for `dask.distributed` or multiprocessing. A `__reduce__` that reopens from `source_path` (plus the cache and ICC
options) would be enough. Low priority, since tifffile's zarr store has the same limitation.

---

## 9. Documentation describes an older API

The documentation site (https://docs.aifo.dev/fastslide/, checked 2026-12-18) shows `fastslide.SlideReader(...)`,
mentions `set_visible_channels`/`show_all_channels`, and lists only MRXS, SVS and QPTIFF as supported formats. None
of those methods exist in 0.8.7 (`FastSlide.from_file_path`), and
`get_supported_extensions()` lists many more formats. The README is up to date.
