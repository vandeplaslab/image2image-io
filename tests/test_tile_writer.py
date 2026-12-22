"""Tile-streaming OME-TIFF writer tests."""

import shutil
import tempfile
import tracemalloc
from pathlib import Path

import cv2
import dask.array as da
import numpy as np
import pytest
import tifffile
import zarr

from image2image_io.readers import get_simple_reader
from image2image_io.writers import OmeTiffTileWriter, write_ome_tiff_from_array, write_ome_tiff_from_tiles
from image2image_io.writers.tiff_tile_writer import downsample_2x


@pytest.fixture(autouse=True)
def _without_ipp():
    """Use OpenCV's own resize kernels, so both writers' pyramids can be compared exactly.

    On x86 builds `cv2.resize(INTER_LINEAR)` at exactly 2x (used by the existing writer) goes through Intel IPP, which
    rounds differently from cv2's area kernel (used by the tile writer): integers can differ by 1 and floats by 1 ULP.
    Without IPP (or on arm64, which has no IPP) both use the same kernel. See `test_pyramid_matches_with_ipp`. The
    exception is uint8 RGB on arm64, see `test_write_rgb`.
    """
    use_ipp = cv2.ipp.useIPP()
    cv2.ipp.setUseIPP(False)
    yield
    cv2.ipp.setUseIPP(use_ipp)


def _levels(path):
    reader = get_simple_reader(path)
    return reader, [np.asarray(level) for level in reader.pyramid]


def _read_levels(path):
    """Read all levels and close the reader, so the file can be replaced (Windows keeps open files locked)."""
    reader, levels = _levels(path)
    reader.close()
    return levels


def _write_reference(tmp_path, array, **kwargs):
    return write_ome_tiff_from_array(tmp_path / "reference.ome.tiff", None, array, **kwargs)


def _to_zarr(tmp_path, array, chunks):
    store = zarr.create_array(store=str(tmp_path / "source.zarr"), shape=array.shape, chunks=chunks, dtype=array.dtype)
    store[:] = array
    return store


def _assert_no_leftovers(tmp_path):
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp") or p.name.startswith(".")]
    assert not leftovers, f"Temporary files were not removed: {leftovers}"


@pytest.mark.parametrize("kind", ["zarr", "dask"])
def test_write_awkward_shape(tmp_path, kind):
    array = np.random.default_rng(0).random((5, 1300, 2100), dtype=np.float32)
    channel_names = [f"ion {i}" for i in range(5)]
    source = _to_zarr(tmp_path, array, (1, 300, 700)) if kind == "zarr" else da.from_array(array, chunks=(1, 512, 600))

    path = write_ome_tiff_from_tiles(
        tmp_path / "test.ome.tiff", source, resolution=0.65, channel_names=channel_names, tile_size=512
    )
    reference = _write_reference(tmp_path, array, resolution=0.65, channel_names=channel_names, tile_size=512)
    assert path.name == "test.ome.tiff"
    _assert_no_leftovers(tmp_path)

    reader, levels = _levels(path)
    _, ref_levels = _levels(reference)
    assert reader.dtype == np.float32
    assert reader.channel_names == channel_names
    assert reader.resolution == pytest.approx(0.65)
    assert tuple(reader.shape) == array.shape
    assert len(levels) == len(ref_levels) == 2
    np.testing.assert_array_equal(levels[0], array)
    for level, ref_level in zip(levels, ref_levels):
        assert level.shape == ref_level.shape
        np.testing.assert_array_equal(level, ref_level)


def test_same_structure_as_existing_writer(tmp_path):
    array = np.random.default_rng(1).random((2, 1300, 2100), dtype=np.float32)
    path = write_ome_tiff_from_tiles(tmp_path / "test.ome.tiff", array, resolution=0.5, tile_size=512)
    reference = _write_reference(tmp_path, array, resolution=0.5, tile_size=512)
    with tifffile.TiffFile(path) as tif, tifffile.TiffFile(reference) as ref:
        assert tif.is_bigtiff and ref.is_bigtiff
        assert tif.is_ome and ref.is_ome
        assert len(tif.pages) == len(ref.pages)
        for page, ref_page in zip(tif.pages, ref.pages):
            assert page.shape == ref_page.shape
            assert page.tile == ref_page.tile
            assert page.compression == ref_page.compression
            assert page.photometric == ref_page.photometric
            assert len(page.subifds) == len(ref_page.subifds)
        assert [level.shape for level in tif.series[0].levels] == [level.shape for level in ref.series[0].levels]


def test_deep_pyramid_against_existing_writer(tmp_path):
    # sizes are multiples of 4, so both writers sample the same 2^k grid
    y, x = np.mgrid[0:2048, 0:3072].astype(np.float32)
    array = np.stack([0.01 * y + 0.02 * x, 5.0 - 0.003 * x + 0.001 * y]).astype(np.float32)
    path = write_ome_tiff_from_tiles(tmp_path / "test.ome.tiff", array, resolution=1.0, tile_size=256)
    reference = _write_reference(tmp_path, array, resolution=1.0, tile_size=256)

    _, levels = _levels(path)
    _, ref_levels = _levels(reference)
    assert len(levels) == len(ref_levels) == 3
    assert [level.shape for level in levels] == [level.shape for level in ref_levels]
    np.testing.assert_array_equal(levels[0], ref_levels[0])
    np.testing.assert_array_equal(levels[1], ref_levels[1])
    # level 2: the existing writer bilinearly samples level 0 (mean of the central 2x2 pixels of each 4x4 block),
    # while this writer averages the whole block; on linear data both equal the block center value
    np.testing.assert_allclose(levels[2], ref_levels[2], rtol=0, atol=1e-4)


def test_pyramid_has_no_tile_seams():
    array = np.random.default_rng(2).random((1000, 1500), dtype=np.float32)
    expected = array[:1000, :1500].reshape(500, 2, 750, 2).mean(axis=(1, 3))
    np.testing.assert_allclose(downsample_2x(array), expected, rtol=1e-6)
    odd = np.random.default_rng(3).random((7, 9, 3), dtype=np.float32)
    assert downsample_2x(odd).shape == (3, 4, 3)


def test_pyramid_levels_are_origin_anchored(tmp_path):
    # odd sizes and a tile size that does not divide them; level k must be the 2^k block mean of level 0
    array = np.random.default_rng(4).random((1, 1555, 1789), dtype=np.float32)
    path = write_ome_tiff_from_tiles(tmp_path / "test.ome.tiff", array, resolution=1.0, tile_size=256)
    _, levels = _levels(path)
    assert len(levels) == 3
    for k, level in enumerate(levels):
        f = 2**k
        h, w = 1555 // f, 1789 // f
        expected = array[0, : h * f, : w * f].astype(np.float64).reshape(h, f, w, f).mean(axis=(1, 3))
        # single-channel images are read back as (Y, X)
        np.testing.assert_allclose(level, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_write_integer(tmp_path, dtype):
    array = np.random.default_rng(5).integers(0, np.iinfo(dtype).max, (3, 1100, 1300), dtype=dtype)
    path = write_ome_tiff_from_tiles(tmp_path / "test.ome.tiff", array, resolution=2.0, tile_size=512)
    reference = _write_reference(tmp_path, array, resolution=2.0, tile_size=512)
    reader, levels = _levels(path)
    _, ref_levels = _levels(reference)
    assert reader.dtype == dtype
    assert reader.channel_names == ["C0", "C1", "C2"]
    assert len(levels) == len(ref_levels) == 2
    for level, ref_level in zip(levels, ref_levels):
        np.testing.assert_array_equal(level, ref_level)


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_write_as_uint8(tmp_path, dtype):
    rng = np.random.default_rng(6)
    array = (rng.random((2, 1100, 1300)) * 1000).astype(dtype)
    array[1] += 50  # different per-channel range
    path = write_ome_tiff_from_tiles(tmp_path / "test.ome.tiff", array, resolution=1.0, tile_size=512, as_uint8=True)
    reference = _write_reference(tmp_path, array, resolution=1.0, tile_size=512, as_uint8=True)
    reader, levels = _levels(path)
    _, ref_levels = _levels(reference)
    assert reader.dtype == np.uint8
    for level, ref_level in zip(levels, ref_levels):
        np.testing.assert_array_equal(level, ref_level)


def test_write_without_pyramid(tmp_path):
    array = np.random.default_rng(7).random((2, 1300, 2100), dtype=np.float32)
    path = write_ome_tiff_from_tiles(
        tmp_path / "test.ome.tiff", array, resolution=1.0, tile_size=512, write_pyramid=False
    )
    _, levels = _levels(path)
    assert len(levels) == 1
    np.testing.assert_array_equal(levels[0], array)
    with tifffile.TiffFile(path) as tif:
        assert all(not page.subifds for page in tif.pages)
        assert tif.pages[0].is_tiled
    _assert_no_leftovers(tmp_path)


def test_overwrite(tmp_path):
    first = np.zeros((1, 600, 700), dtype=np.float32)
    second = np.ones((1, 600, 700), dtype=np.float32)
    path = write_ome_tiff_from_tiles(tmp_path / "test.ome.tiff", first, resolution=1.0, tile_size=256)
    mtime = path.stat().st_mtime_ns

    # existing file is kept when overwrite is False
    same = write_ome_tiff_from_tiles(tmp_path / "test.ome.tiff", second, resolution=1.0, tile_size=256)
    assert same == path
    assert path.stat().st_mtime_ns == mtime
    np.testing.assert_array_equal(_read_levels(path)[0], first[0])

    write_ome_tiff_from_tiles(tmp_path / "test.ome.tiff", second, resolution=1.0, tile_size=256, overwrite=True)
    np.testing.assert_array_equal(_read_levels(path)[0], second[0])
    _assert_no_leftovers(tmp_path)


def test_image_smaller_than_tile(tmp_path):
    array = np.random.default_rng(8).random((3, 100, 150), dtype=np.float32)
    path = write_ome_tiff_from_tiles(tmp_path / "test.ome.tiff", array, resolution=1.0, tile_size=1024)
    reference = _write_reference(tmp_path, array, resolution=1.0, tile_size=1024)
    reader, levels = _levels(path)
    _, ref_levels = _levels(reference)
    assert len(levels) == len(ref_levels) == 1
    np.testing.assert_array_equal(levels[0], array)
    assert reader.channel_names == ["C0", "C1", "C2"]


@pytest.mark.parametrize("shape", [(2, 256, 256), (2, 256, 900), (2, 900, 256), (300, 256, 3)])
def test_side_equal_to_smallest_tile(tmp_path, shape):
    array = np.random.default_rng(8).integers(0, 255, shape, dtype=np.uint8)
    path = write_ome_tiff_from_tiles(tmp_path / "test.ome.tiff", array, resolution=1.0, compression="deflate")
    _, levels = _levels(path)
    assert len(levels) == 1
    np.testing.assert_array_equal(levels[0], array)
    _assert_no_leftovers(tmp_path)


def test_write_single_channel(tmp_path):
    array = np.random.default_rng(9).random((1300, 2100), dtype=np.float32)
    path = write_ome_tiff_from_tiles(tmp_path / "test.ome.tiff", array, resolution=1.0, tile_size=512)
    reference = _write_reference(tmp_path, array, resolution=1.0, tile_size=512)
    reader, levels = _levels(path)
    _, ref_levels = _levels(reference)
    assert reader.n_channels == 1
    assert len(levels) == len(ref_levels) == 2
    for level, ref_level in zip(levels, ref_levels):
        np.testing.assert_array_equal(np.squeeze(level), np.squeeze(ref_level))


def test_write_rgb(tmp_path):
    array = np.random.default_rng(10).integers(0, 255, (1300, 2100, 3), dtype=np.uint8)
    path = write_ome_tiff_from_tiles(
        tmp_path / "test.ome.tiff", array, resolution=1.0, tile_size=512, compression="deflate"
    )
    reference = _write_reference(tmp_path, array, resolution=1.0, tile_size=512, compression="deflate")
    reader, levels = _levels(path)
    _, ref_levels = _levels(reference)
    assert reader.is_rgb
    assert len(levels) == len(ref_levels) == 2
    np.testing.assert_array_equal(levels[0], array)
    np.testing.assert_array_equal(ref_levels[0], array)
    # 2x2 mean, rounded half up
    total = array.reshape(650, 2, 1050, 2, 3).sum(axis=(1, 3), dtype=np.int32)
    np.testing.assert_array_equal(levels[1], (total + 2) // 4)
    # on arm64, the kernel used by the existing writer rounds up after each axis, so it can differ by 1
    np.testing.assert_allclose(levels[1].astype(np.int32), ref_levels[1].astype(np.int32), rtol=0, atol=1)

    # default compression for RGB is jpeg, as in the existing writer
    path = write_ome_tiff_from_tiles(tmp_path / "jpeg.ome.tiff", array, resolution=1.0, tile_size=512)
    with tifffile.TiffFile(path) as tif:
        assert tif.pages[0].compression == tifffile.COMPRESSION.JPEG


def test_narrow_multichannel_is_not_rgb(tmp_path):
    # (C, Y, X) with X == 4 looks like RGBA to the shape guess; is_rgb=False keeps it multichannel
    array = np.random.default_rng(11).random((6, 300, 4), dtype=np.float32)
    names = [f"ion {i}" for i in range(6)]
    path = write_ome_tiff_from_tiles(
        tmp_path / "test.ome.tiff", array, resolution=0.5, channel_names=names, tile_size=256, is_rgb=False
    )
    with tifffile.TiffFile(path) as tif:
        assert tif.pages[0].compression != tifffile.COMPRESSION.JPEG  # float data cannot be jpeg
        assert tif.pages[0].photometric == tifffile.PHOTOMETRIC.MINISBLACK
        data = tif.series[0].asarray()
        xml = tif.ome_metadata
    np.testing.assert_array_equal(data, array)
    assert all(f'Name="{name}"' in xml for name in names)
    _assert_no_leftovers(tmp_path)
    # without the override the shape is guessed as RGB(A), as before
    assert OmeTiffTileWriter(array, resolution=0.5).is_rgb


def test_is_rgb_override(tmp_path):
    rgb = np.random.default_rng(12).integers(0, 255, (300, 260, 3), dtype=np.uint8)
    assert OmeTiffTileWriter(rgb, resolution=1.0, is_rgb=True).is_rgb
    # an RGB-shaped array written as 300 channels of 260 x 3 pixels
    writer = OmeTiffTileWriter(rgb, resolution=1.0, is_rgb=False)
    assert not writer.is_rgb and writer.n_channels == 300 and writer.image_shape == (260, 3)
    path = write_ome_tiff_from_tiles(
        tmp_path / "rgb.ome.tiff", rgb, resolution=1.0, tile_size=256, compression="deflate", is_rgb=True
    )
    reader, levels = _levels(path)
    assert reader.is_rgb
    np.testing.assert_array_equal(levels[0], rgb)
    with tifffile.TiffFile(path) as tif:
        assert tif.pages[0].photometric == tifffile.PHOTOMETRIC.RGB
    # True must fit the shape
    for shape in [(2, 64, 64), (64, 64), (64, 64, 5)]:
        with pytest.raises(ValueError, match="is_rgb=True"):
            write_ome_tiff_from_tiles(tmp_path / "bad.ome.tiff", np.zeros(shape, np.uint8), 1.0, is_rgb=True)


def test_invalid_input(tmp_path):
    with pytest.raises(ValueError, match="channel names"):
        write_ome_tiff_from_tiles(tmp_path / "a.ome.tiff", np.zeros((2, 64, 64)), 1.0, channel_names=["a"])
    with pytest.raises(ValueError, match="shape"):
        write_ome_tiff_from_tiles(tmp_path / "a.ome.tiff", np.zeros((1, 2, 64, 64)), 1.0)
    with pytest.raises(ValueError, match="multiple of 16"):
        write_ome_tiff_from_tiles(tmp_path / "a.ome.tiff", np.zeros((2, 64, 64)), 1.0, tile_size=1000)


class _FailingArray:
    """Array that fails while being read."""

    shape = (2, 1300, 2100)
    dtype = np.dtype(np.float32)

    def __getitem__(self, key):
        if key[0] == 1:
            raise OSError("read failed")
        return np.zeros((key[1].stop - key[1].start, key[2].stop - key[2].start), dtype=self.dtype)


def test_failure_removes_temporary_files(tmp_path):
    with pytest.raises(OSError, match="read failed"):
        write_ome_tiff_from_tiles(tmp_path / "test.ome.tiff", _FailingArray(), resolution=1.0, tile_size=512)
    assert not list(tmp_path.iterdir())


def _redirect_tempdir(tmp_path, monkeypatch):
    """Point the system temp directory at a fresh folder and return the folder and a separate output folder."""
    scratch, output = tmp_path / "scratch", tmp_path / "output"
    scratch.mkdir()
    output.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    return scratch, output


def test_pyramid_scratch_is_in_system_temp_dir(tmp_path, monkeypatch):
    """Scratch stores go to the system temp directory (not next to the output, e.g. on a share) and are removed."""
    scratch, output = _redirect_tempdir(tmp_path, monkeypatch)
    created = []
    mkdtemp = tempfile.mkdtemp

    def _mkdtemp(*args, **kwargs):
        created.append(Path(mkdtemp(*args, **kwargs)))
        return str(created[-1])

    monkeypatch.setattr(tempfile, "mkdtemp", _mkdtemp)
    array = np.random.default_rng(0).integers(0, 1000, (3, 1300, 1100), dtype=np.uint16)
    write_ome_tiff_from_tiles(output / "test.ome.tiff", array, resolution=1.0, tile_size=256)
    assert len(created) == 1
    assert created[0].parent == scratch
    assert not list(scratch.iterdir())
    assert [p.name for p in output.iterdir()] == ["test.ome.tiff"]


def test_scratch_cleanup_failure_does_not_fail_export(tmp_path, monkeypatch):
    scratch, output = _redirect_tempdir(tmp_path, monkeypatch)
    monkeypatch.setattr(shutil, "rmtree", lambda *args, **kwargs: None)
    array = np.random.default_rng(0).integers(0, 1000, (1300, 1100), dtype=np.uint16)
    path = write_ome_tiff_from_tiles(output / "test.ome.tiff", array, resolution=1.0, tile_size=256)
    assert path.exists()
    assert len(list(scratch.iterdir())) == 1


class _RecordingArray:
    """Proxy that records the largest region requested from the wrapped array."""

    def __init__(self, array):
        self.array = array
        self.shape = array.shape
        self.dtype = array.dtype
        self.chunks = array.chunks
        self.max_request = 0

    def __getitem__(self, key):
        data = self.array[key]
        self.max_request = max(self.max_request, data.nbytes)
        return data


def test_memory_is_bounded_by_tiles(tmp_path):
    n_channels, size, chunk = 3, 6000, 512
    source = zarr.create_array(
        store=str(tmp_path / "source.zarr"),
        shape=(n_channels, size, size),
        chunks=(1, chunk, chunk),
        dtype=np.float32,
    )
    rng = np.random.default_rng(11)
    for c in range(n_channels):
        for y in range(0, size, chunk):
            for x in range(0, size, chunk):
                source[c, y : y + chunk, x : x + chunk] = rng.random((chunk, chunk), dtype=np.float32)
    plane_bytes = size * size * 4
    proxy = _RecordingArray(source)

    writer = OmeTiffTileWriter(proxy, resolution=1.0)
    writer.max_block_bytes = 8 * 1024**2
    tracemalloc.start()
    try:
        path = writer.write("test", tmp_path, tile_size=512)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # one block is 512 x 4096 float32 (8 MB); the traced peak also includes zarr decoding and tifffile's buffer
    assert proxy.max_request <= writer.max_block_bytes
    assert peak < plane_bytes / 3, f"Peak traced memory {peak / 1e6:.1f} MB is too close to a plane"
    _assert_no_leftovers(tmp_path)

    reader = get_simple_reader(path)
    assert len(reader.pyramid) == 4
    np.testing.assert_array_equal(
        np.asarray(reader.pyramid[0][2, 4000:4100, 5900:6000]), source[2, 4000:4100, 5900:6000]
    )


@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_pyramid_matches_with_ipp(tmp_path, dtype):
    """With OpenCV's default backend (Intel IPP on x86), the writers agree to within rounding of the 2x2 mean."""
    cv2.ipp.setUseIPP(True)  # restored by `_without_ipp`; a no-op on builds without IPP
    rng = np.random.default_rng(11)
    if dtype == np.uint16:
        array = rng.integers(0, np.iinfo(dtype).max, (2, 1100, 1300), dtype=dtype)
    else:
        array = rng.random((2, 1100, 1300), dtype=dtype)
    path = write_ome_tiff_from_tiles(tmp_path / "test.ome.tiff", array, resolution=1.0, tile_size=512)
    reference = _write_reference(tmp_path, array, resolution=1.0, tile_size=512)
    levels = _read_levels(path)
    ref_levels = _read_levels(reference)
    assert len(levels) == len(ref_levels) == 2
    np.testing.assert_array_equal(levels[0], ref_levels[0])
    if dtype == np.uint16:
        # half-up vs half-to-even rounding of the 2x2 mean
        np.testing.assert_allclose(levels[1].astype(np.int32), ref_levels[1].astype(np.int32), rtol=0, atol=1)
    else:
        np.testing.assert_allclose(levels[1], ref_levels[1], rtol=1e-6, atol=0)
