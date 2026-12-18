"""Test the optional fastslide reader."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

from image2image_io.config import CONFIG
from image2image_io.readers import FastSlideImageReader, TiffImageReader, get_reader, get_simple_reader
from image2image_io.readers.fastslide_reader import is_fastslide_available, open_fastslide

requires_fastslide = pytest.mark.skipif(not is_fastslide_available(), reason="fastslide is not installed")

APERIO_DESCRIPTION = "Aperio Image Library v12.0.15\r\n1536x1024 [0,0 1536x1024] (256x256) RGB|AppMag = 20|MPP = 0.5"


def _write_rgb_slide(path: Path, description: str | None = None) -> np.ndarray:
    """Write a 2-level tiled RGB TIFF in the layout used by whole-slide scanners (levels as top-level pages)."""
    image = np.random.default_rng(0).integers(0, 255, (1024, 1536, 3), dtype=np.uint8)
    with tifffile.TiffWriter(path) as writer:
        kws = {"tile": (256, 256), "photometric": "rgb", "compression": "zlib", "description": description}
        writer.write(image, resolution=(1e4 / 0.5, 1e4 / 0.5), resolutionunit="CENTIMETER", **kws)
        writer.write(np.ascontiguousarray(image[::2, ::2]), subfiletype=1, **kws)
    return image


@requires_fastslide
def test_fastslide_rgb_matches_source(tmp_path):
    path = tmp_path / "slide.tif"
    image = _write_rgb_slide(path)

    reader = FastSlideImageReader(path)
    assert reader.is_rgb
    assert reader.shape == (1024, 1536, 3)
    assert reader.dtype == np.uint8
    assert reader.resolution == pytest.approx(0.5)
    assert reader.n_in_pyramid == 2
    assert reader.pyramid[1].shape == (512, 768, 3)
    np.testing.assert_array_equal(reader.pyramid[0].compute(), image)
    np.testing.assert_array_equal(reader.pyramid[1].compute(), image[::2, ::2])
    # unaligned crop spanning several chunks
    np.testing.assert_array_equal(reader.pyramid[0][100:1000, 300:1400].compute(), image[100:1000, 300:1400])
    np.testing.assert_array_equal(reader.get_channel(1).compute(), image[..., 1])


@requires_fastslide
def test_fastslide_multichannel(tmp_path):
    path = tmp_path / "multichannel.ome.tiff"
    image = np.random.default_rng(0).integers(0, 255, (3, 700, 900), dtype=np.uint8)
    metadata = {"axes": "CYX", "Channel": {"Name": ["DAPI", "CD45", "ECAD"]}, "PhysicalSizeX": 0.65}
    tifffile.imwrite(path, image, ome=True, tile=(256, 256), compression="zlib", metadata=metadata)

    reader = FastSlideImageReader(path)
    assert not reader.is_rgb
    assert reader.shape == (3, 700, 900)
    assert reader.channel_names == ["DAPI", "CD45", "ECAD"]
    assert reader.n_channels == 3
    np.testing.assert_array_equal(reader.pyramid[0].compute(), image)
    np.testing.assert_array_equal(reader.get_channel(2).compute(), image[2])


@requires_fastslide
def test_fastslide_pyramid_outlives_reader(tmp_path):
    path = tmp_path / "slide.tif"
    image = _write_rgb_slide(path)

    reader = FastSlideImageReader(path)
    pyramid = reader.pyramid
    reader.close()
    np.testing.assert_array_equal(pyramid[0][:64, :64].compute(), image[:64, :64])


@requires_fastslide
def test_get_reader_uses_fastslide_only_when_enabled(tmp_path):
    path = tmp_path / "slide.svs"
    _write_rgb_slide(path, APERIO_DESCRIPTION)

    assert isinstance(get_simple_reader(path), TiffImageReader)
    with CONFIG.temporary_override(use_fastslide=True):
        _, readers = get_reader(path)
    reader = next(iter(readers.values()))
    assert isinstance(reader, FastSlideImageReader)
    assert reader.shape == (1024, 1536, 3)


def test_get_reader_falls_back_to_tifffile_without_fastslide(tmp_path, monkeypatch):
    import image2image_io.readers as readers_module

    path = tmp_path / "slide.svs"
    _write_rgb_slide(path, APERIO_DESCRIPTION)
    monkeypatch.setattr(readers_module, "is_fastslide_available", lambda: False)
    with CONFIG.temporary_override(use_fastslide=True):
        _, readers = get_reader(path)
    assert isinstance(next(iter(readers.values())), TiffImageReader)


def test_missing_fastslide_raises_helpful_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "fastslide", None)
    with pytest.raises(ImportError, match=r"image2image-io\[fastslide\]"):
        open_fastslide(tmp_path / "slide.mrxs")
