"""Tests for the tile-streaming merge writer."""

from __future__ import annotations

import re

import cv2
import numpy as np
import pytest
import tifffile

from image2image_io.models import MergeImages
from image2image_io.readers import ArrayImageReader
from image2image_io.writers import MergeOmeTiffTileWriter, MergeOmeTiffWriter, OmeTiffTileWriter

SHAPE = (700, 1300)


@pytest.fixture(autouse=True)
def _without_ipp():
    """Use OpenCV's own resize kernels, so the pyramids of both merge writers can be compared exactly.

    On x86 builds the level 1 resize of `MergeOmeTiffWriter` goes through Intel IPP, which rounds differently from the
    kernel of the tile writer: integers can differ by 1 and floats by 1 ULP. See `test_tile_writer.py`.
    """
    use_ipp = cv2.ipp.useIPP()
    cv2.ipp.setUseIPP(False)
    yield
    cv2.ipp.setUseIPP(use_ipp)


def _images(tmp_path) -> dict[str, ArrayImageReader]:
    rng = np.random.default_rng(0)
    return {
        "multi": ArrayImageReader(tmp_path, rng.integers(0, 60000, (3, *SHAPE), dtype=np.uint16)),
        "gray": ArrayImageReader(tmp_path, rng.random((1, *SHAPE)).astype(np.float32) * 100),
        "rgb": ArrayImageReader(tmp_path, rng.integers(0, 255, (*SHAPE, 3), dtype=np.uint8)),
        "small": ArrayImageReader(tmp_path, rng.integers(10, 200, (2, *SHAPE), dtype=np.uint8)),
    }


def _read(path) -> tuple[list[np.ndarray], str]:
    with tifffile.TiffFile(path) as tif:
        return [level.asarray() for level in tif.series[0].levels], tif.ome_metadata


def _normalize(xml: str) -> str:
    return re.sub(r'UUID="urn:uuid:[^"]+"', "", xml).replace('Name="plane"', 'Name="tiled"')


@pytest.mark.parametrize(
    ("kinds", "channel_ids", "as_uint8", "masked"),
    [
        (["multi", "gray"], None, False, False),
        (["multi", "rgb"], [[2, 0], [1]], False, False),
        (["multi", "gray"], [None, [0]], True, False),
        (["multi", "gray"], None, True, True),
        (["rgb", "multi"], None, False, True),
    ],
)
def test_merge_tile_writer_matches_merge_writer(tmp_path, kinds, channel_ids, as_uint8, masked):
    images = _images(tmp_path)
    crop_mask = None
    if masked:
        crop_mask = np.zeros(SHAPE, dtype=np.uint8)
        crop_mask[100:600, 200:1000] = 1

    def _merge() -> MergeImages:
        return MergeImages([images[kind] for kind in kinds], [0.5] * len(kinds))

    plane = MergeOmeTiffWriter(_merge(), crop_mask=crop_mask).write(
        "plane", kinds, tmp_path, tile_size=256, as_uint8=as_uint8, channel_ids=channel_ids
    )
    tiled = MergeOmeTiffTileWriter(_merge(), crop_mask=crop_mask).write(
        "tiled", kinds, tmp_path, tile_size=256, as_uint8=as_uint8, channel_ids=channel_ids
    )
    plane_levels, plane_xml = _read(plane)
    tiled_levels, tiled_xml = _read(tiled)
    assert _normalize(plane_xml) == _normalize(tiled_xml)
    np.testing.assert_array_equal(plane_levels[0], tiled_levels[0])
    assert [level.shape for level in plane_levels] == [level.shape for level in tiled_levels]
    np.testing.assert_array_equal(plane_levels[1], tiled_levels[1])


def test_merge_tile_writer_keeps_uint8_values_with_as_uint8(tmp_path):
    # unlike `MergeOmeTiffWriter`, uint8 channels are not stretched to 0-255, as in the export of a single image
    images = _images(tmp_path)
    merge = MergeImages([images["small"], images["rgb"]], [1, 1])
    path = MergeOmeTiffTileWriter(merge).write("tiled", ["a", "b"], tmp_path, tile_size=256, as_uint8=True)
    levels, _ = _read(path)
    expected = np.concatenate([images["small"].array, np.moveaxis(images["rgb"].array, -1, 0)])
    np.testing.assert_array_equal(levels[0], expected)


class _Shifted:
    """Channel source that shifts a reader by a number of columns, as a resampled image would be."""

    def __init__(self, reader: ArrayImageReader, shift: int, shape: tuple[int, int] = SHAPE):
        self.reader, self.shift = reader, shift
        self.image_shape = shape
        self.resolution = 2.0

    def read_channel(self, channel_id: int, y_slice: slice, x_slice: slice) -> np.ndarray:
        shifted = np.roll(np.asarray(self.reader.get_channel(channel_id, split_rgb=True)), self.shift, axis=1)
        return shifted[y_slice, x_slice]


def test_merge_tile_writer_reads_channel_sources(tmp_path):
    images = _images(tmp_path)
    merge = MergeImages([images["multi"], images["gray"]], [0.5, 0.5])
    sources = [_Shifted(images["multi"], 7), _Shifted(images["gray"], -3)]
    path = MergeOmeTiffTileWriter(merge, sources=sources).write("tiled", ["a", "b"], tmp_path, tile_size=256)
    levels, xml = _read(path)
    expected = np.concatenate(
        [np.roll(images["multi"].array, 7, axis=2), np.roll(images["gray"].array, -3, axis=2).astype(np.float32)]
    )
    np.testing.assert_array_equal(levels[0], expected.astype(levels[0].dtype))
    assert 'PhysicalSizeX="2.0"' in xml
    assert 'Name="C0 - a"' in xml
    assert 'Name="C0 - b"' in xml


def test_merge_tile_writer_needs_one_grid(tmp_path):
    images = _images(tmp_path)
    merge = MergeImages([images["multi"], images["gray"]], [0.5, 0.5])
    sources = [_Shifted(images["multi"], 0), _Shifted(images["gray"], 0, shape=(SHAPE[0], SHAPE[1] - 1))]
    with pytest.raises(ValueError, match="one output grid"):
        MergeOmeTiffTileWriter(merge, sources=sources).write("tiled", ["a", "b"], tmp_path, tile_size=256)
    with pytest.raises(ValueError, match="channel sources"):
        MergeOmeTiffTileWriter(merge, sources=sources[:1])


def test_tile_writer_crop_mask(tmp_path):
    array = np.random.default_rng(0).integers(1, 255, (*SHAPE, 3), dtype=np.uint8)
    crop_mask = np.zeros(SHAPE, dtype=bool)
    crop_mask[50:400, 100:900] = True
    path = OmeTiffTileWriter(array, 1.0, crop_mask=crop_mask).write(
        "masked", tmp_path, tile_size=256, compression="deflate"
    )
    levels, _ = _read(path)
    np.testing.assert_array_equal(levels[0], array * crop_mask[..., None])
    with pytest.raises(ValueError, match="crop mask shape"):
        OmeTiffTileWriter(array, 1.0, crop_mask=crop_mask[:-1])
