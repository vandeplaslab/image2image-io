# ruff: noqa: INP001
"""Sharded OME-Zarr (NGFF 0.5) writer tests."""

from pathlib import Path

import numpy as np
import pytest
import zarr

from image2image_io.readers import get_simple_reader
from image2image_io.writers import (
    OmeZarrWrapper,
    build_ome_zarr_pyramid,
    create_ome_zarr,
    write_ome_zarr_from_array,
)


def _n_files(array_path: Path) -> int:
    """Return the number of chunk or shard files of one zarr array."""
    return sum(1 for path in (array_path / "c").rglob("*") if path.is_file())


@pytest.mark.parametrize("sharding", [True, False])
def test_write_ome_zarr_sharding(tmp_path, sharding):
    """Test that sharding groups chunks into fewer files and keeps the pixels."""
    array = np.random.default_rng().integers(1, 255, (2, 128, 128), dtype=np.uint8)
    path = write_ome_zarr_from_array(
        tmp_path / "image.ome.zarr", None, array, channel_names=["A", "B"], tile_size=16, sharding=sharding
    )
    root = zarr.open_group(path, mode="r")

    level0 = root["0"]
    assert level0.chunks == (1, 16, 16)
    assert level0.shards == ((1, 64, 64) if sharding else None)
    assert level0.metadata.dimension_names == ("c", "y", "x")
    # 2 channels x 2 x 2 shards against 2 channels x 8 x 8 chunks
    assert _n_files(path / "0") == (8 if sharding else 128)
    assert root["3"].shards is None  # a 16 x 16 level is a single chunk

    reader = get_simple_reader(path)
    assert reader.channel_names == ["A", "B"]
    assert reader.n_in_pyramid == 4
    np.testing.assert_array_equal(reader.get_channel(1).compute(), array[1])


def test_write_ome_zarr_ngff_05_metadata(tmp_path):
    """Test that metadata follows NGFF 0.5: everything under the root ``ome`` attribute."""
    array = np.zeros((2, 64, 64), dtype=np.uint8)
    path = write_ome_zarr_from_array(tmp_path / "meta.ome.zarr", None, array, resolution=0.5, tile_size=16)
    attrs = zarr.open_group(path, mode="r").attrs.asdict()

    assert "multiscales" not in attrs
    ome = attrs["ome"]
    assert ome["version"] == "0.5"
    multiscale = ome["multiscales"][0]
    assert "version" not in multiscale
    assert multiscale["name"] == "meta.ome.zarr"
    assert [axis["name"] for axis in multiscale["axes"]] == ["c", "y", "x"]
    assert multiscale["axes"][1]["unit"] == "micrometer"
    assert multiscale["datasets"][1]["coordinateTransformations"] == [{"type": "scale", "scale": [1.0, 1.0, 1.0]}]
    assert [channel["label"] for channel in ome["omero"]["channels"]] == ["C0", "C1"]


def test_write_ome_zarr_wrapper_sharding(tmp_path):
    """Test that the incremental writer shards its levels."""
    array = np.random.default_rng().integers(0, 255, (2, 128, 128), dtype=np.uint8)
    wrapper = OmeZarrWrapper()
    with wrapper.write(
        channel_names=["A", "B"],
        resolution=0.5,
        shape=array.shape,
        dtype=array.dtype,
        name="wrapped",
        output_dir=tmp_path,
        tile_size=16,
    ):
        for channel_index in range(2):
            wrapper.add_channel(channel_index, "", array[channel_index])

    assert zarr.open_group(wrapper.path, mode="r")["0"].shards == (1, 64, 64)
    reader = get_simple_reader(wrapper.path)
    assert reader.resolution == 0.5
    np.testing.assert_array_equal(reader.get_channel(0).compute(), array[0])


def test_create_ome_zarr_streaming(tmp_path):
    """Test block-by-block writing of the full-resolution level, then building the pyramid."""
    array = np.random.default_rng().random((2, 128, 96), dtype=np.float32)
    array[:, :64, :64] = np.nan  # one empty shard per channel
    level0 = create_ome_zarr(
        tmp_path / "stream.ome.zarr",
        shape=array.shape,
        dtype=np.float32,
        channel_names=["A", "B"],
        resolution=2.0,
        tile_size=16,
        fill_value=np.nan,
        attributes={"complete": False},
    )
    path = tmp_path / "stream.ome.zarr"
    assert level0.shards == (1, 64, 64)
    assert get_simple_reader(path).n_in_pyramid == 1  # readable before the pyramid exists

    step_y, step_x = level0.shards[1:]
    for y in range(0, array.shape[1], step_y):
        for x in range(0, array.shape[2], step_x):
            level0[:, y : y + step_y, x : x + step_x] = array[:, y : y + step_y, x : x + step_x]
    assert _n_files(path / "0") == 6  # 2 channels x (2 x 2 shards - 1 empty)

    assert build_ome_zarr_pyramid(path, tile_size=16) == 3
    assert build_ome_zarr_pyramid(path, tile_size=16) == 3  # rebuilding replaces the levels
    root = zarr.open_group(path, mode="r")
    assert root.attrs["complete"] is False
    assert root["1"].shape == (2, 64, 48)
    assert np.isnan(root["1"].fill_value)

    reader = get_simple_reader(path)
    assert reader.channel_names == ["A", "B"]
    assert reader.resolution == 2.0
    assert reader.n_in_pyramid == 3
    np.testing.assert_array_equal(reader.get_channel(1).compute(), array[1])
    scales = [d["coordinateTransformations"][0]["scale"] for d in root.attrs["ome"]["multiscales"][0]["datasets"]]
    assert scales == [[1.0, 2.0, 2.0], [1.0, 4.0, 4.0], [1.0, 8.0, 8.0]]


def test_create_ome_zarr_compressors_and_pyramid_transform(tmp_path):
    """Test that the compressors apply to every level and the transform to every downsampled block."""
    path = tmp_path / "blosc.ome.zarr"
    codec = zarr.codecs.BloscCodec(cname="zstd", clevel=5, shuffle="bitshuffle")
    level0 = create_ome_zarr(path, shape=(1, 64, 64), dtype=np.float32, tile_size=16, compressors=[codec])
    level0[:] = np.random.default_rng(0).random((1, 64, 64), dtype=np.float32)
    assert build_ome_zarr_pyramid(path, tile_size=16, transform=lambda block: np.floor(block * 4) / 4) == 3
    root = zarr.open_group(path, mode="r")
    for key in ("0", "1", "2"):
        assert [type(c).__name__ for c in root[key].compressors] == ["BloscCodec"]
    for key in ("1", "2"):
        values = root[key][:]
        np.testing.assert_array_equal(values, np.floor(values * 4) / 4)


def test_create_ome_zarr_shard_size(tmp_path):
    """Test an explicit shard side, clipped to the array, and its validation."""
    level0 = create_ome_zarr(tmp_path / "a.ome.zarr", shape=(2, 100, 40), dtype=np.float32, tile_size=16, shard_size=32)
    assert level0.shards == (1, 32, 32)
    level0 = create_ome_zarr(tmp_path / "b.ome.zarr", shape=(2, 100, 20), dtype=np.float32, tile_size=16, shard_size=64)
    assert level0.shards == (1, 64, 32)  # x has 2 chunks
    level0 = create_ome_zarr(tmp_path / "c.ome.zarr", shape=(64, 64), dtype=np.uint8, tile_size=16, shard_size=16)
    assert level0.shards is None  # one chunk per shard
    with pytest.raises(ValueError, match="multiple of tile_size"):
        create_ome_zarr(tmp_path / "d.ome.zarr", shape=(64, 64), dtype=np.uint8, tile_size=16, shard_size=24)


def test_create_ome_zarr_existing(tmp_path):
    """Test that an existing store is only replaced with ``overwrite``."""
    path = tmp_path / "exists.ome.zarr"
    create_ome_zarr(path, shape=(32, 32), dtype=np.uint8)
    with pytest.raises(FileExistsError):
        create_ome_zarr(path, shape=(32, 32), dtype=np.uint8)
    assert create_ome_zarr(path, shape=(16, 16), dtype=np.uint8, overwrite=True).shape == (16, 16)
