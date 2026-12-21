"""OME-Zarr writer utilities."""

from __future__ import annotations

import math
import shutil
import typing as ty
from contextlib import contextmanager
from pathlib import Path

import cv2
import dask.array as da
import numpy as np
import numpy.typing as npt
import zarr
from koyo.decorators import retry
from koyo.typing import PathLike
from loguru import logger
from skimage.transform import resize as skimage_resize

from image2image_io.utils.utilities import ensure_dask_array

if ty.TYPE_CHECKING:
    from image2image_io.readers._base_reader import BaseReader
    from image2image_io.writers.tiff_writer import OmeTiffWriter, Transformer

logger = logger.bind(src="OME-Zarr")

NGFF_VERSION = "0.5"
# a shard groups up to 4x4 y/x chunks, at most 16 MiB uncompressed (same rule as the volume writer)
_MAX_SHARD_FACTOR = 4
_MAX_SHARD_BYTES = 16 * 1024**2


def write_ome_zarr(
    path: PathLike,
    reader: BaseReader,
    as_uint8: bool | None = None,
    tile_size: int = 1024,
    channel_ids: list[int] | None = None,
    channel_names: list[str] | None = None,
    overwrite: bool = False,
    write_pyramid: bool = True,
    ome_name: str | None = None,
    sharding: bool = True,
) -> Path:
    """Write a reader to an OME-Zarr (NGFF 0.5, zarr v3) store.

    With ``sharding`` (default), chunks of each pyramid level are grouped into shard files.
    """
    output_path = normalize_ome_zarr_path(path)
    if not _prepare_output_path(output_path, overwrite):
        return output_path

    channel_ids, channel_names = _prepare_channels(reader, channel_ids, channel_names)
    image, axes = _reader_to_dask_image(reader, channel_ids)
    if as_uint8 is None:
        as_uint8 = image.dtype == np.uint8
    if as_uint8:
        image = _convert_to_uint8(image, axes)

    y_size, x_size = _get_yx_shape(image, axes)
    max_layer = _get_max_layer((y_size, x_size), tile_size) if write_pyramid else 0
    chunks = _get_chunks(image.shape, axes, tile_size)
    coordinate_transformations = _get_coordinate_transformations(axes, reader.resolution, max_layer)
    omero = _get_omero_metadata(channel_names, reader.channel_colors)

    root = zarr.open_group(str(output_path), mode="w", zarr_format=3)
    _write_ome_zarr_pyramid(
        image,
        root,
        max_layer=max_layer,
        chunks=chunks,
        axes=axes,
        coordinate_transformations=coordinate_transformations,
        omero=omero,
        name=ome_name or output_path.name,
        sharding=sharding,
    )
    logger.trace(f"Wrote OME-Zarr store to {output_path}")
    return output_path


def _write_ome_zarr_pyramid(
    image: da.Array,
    root: zarr.Group,
    max_layer: int,
    chunks: tuple[int, ...],
    axes: str,
    coordinate_transformations: list[list[dict[str, ty.Any]]],
    omero: dict[str, list[dict[str, str]]],
    name: str,
    sharding: bool,
) -> None:
    """Write a Dask image pyramid using the Zarr 3 array API."""
    pyramid = [image]
    for _ in range(max_layer):
        previous = pyramid[-1]
        y_axis = axes.index("y")
        x_axis = axes.index("x")
        output_shape = list(previous.shape)
        output_shape[y_axis] //= 2
        output_shape[x_axis] //= 2
        pyramid.append(_resize_dask_image(previous, tuple(output_shape)))
    datasets = []
    for pyramid_index, level in enumerate(pyramid):
        level_chunks = _get_chunks(level.shape, axes, chunks[axes.index("y")])
        target = _create_level(root, pyramid_index, level.shape, level_chunks, level.dtype, axes, 0, sharding)
        # blocks aligned to shards, so no shard is written by two tasks
        da.store(level.rechunk(target.shards or target.chunks), target)
        datasets.append(
            {
                "path": str(pyramid_index),
                "coordinateTransformations": coordinate_transformations[pyramid_index],
            }
        )

    _set_ome_metadata(root, name, axes, datasets, omero)


def _resize_dask_image(image: da.Array, output_shape: tuple[int, ...]) -> da.Array:
    """Resize a Dask image blockwise using linear interpolation."""
    factors = np.asarray(output_shape) / np.asarray(image.shape, dtype=float)
    input_chunks = tuple(image.chunksize)
    prepared_chunks = tuple(np.maximum(1, np.round(np.asarray(input_chunks) * factors) / factors).astype(int))
    image = image.rechunk(prepared_chunks)
    output_chunks = tuple(np.floor(np.asarray(prepared_chunks) * factors).astype(int))

    def _resize_block(block: np.ndarray) -> np.ndarray:
        return skimage_resize(
            block.astype(float),
            output_chunks,
            order=1,
            mode="reflect",
            anti_aliasing=False,
        ).astype(block.dtype)

    output = da.map_blocks(_resize_block, image, dtype=image.dtype, chunks=output_chunks)
    output_slices = tuple(slice(0, size) for size in output_shape)
    return output[output_slices].rechunk(input_chunks).astype(image.dtype)


def write_ome_zarr_from_array(
    path: PathLike,
    reader: BaseReader | None,
    array: np.ndarray,
    resolution: float | None = None,
    channel_names: list[str] | None = None,
    tile_size: int = 1024,
    as_uint8: bool | None = None,
    ome_name: str | None = None,
    write_pyramid: bool = True,
    overwrite: bool = False,
    sharding: bool = True,
) -> Path:
    """Write a numpy array to an OME-Zarr store."""
    from image2image_io.readers.array_reader import ArrayImageReader

    if reader:
        resolution = resolution or reader.resolution
        channel_names = channel_names or reader.channel_names
    resolution = resolution or 1.0

    array_reader = ArrayImageReader("", array, resolution=resolution, channel_names=channel_names)
    return write_ome_zarr(
        path,
        array_reader,
        as_uint8=as_uint8,
        tile_size=tile_size,
        overwrite=overwrite,
        write_pyramid=write_pyramid,
        ome_name=ome_name,
        sharding=sharding,
    )


def create_ome_zarr(
    path: PathLike,
    shape: tuple[int, ...],
    dtype: npt.DTypeLike,
    channel_names: list[str] | None = None,
    resolution: float = 1.0,
    tile_size: int = 1024,
    fill_value: float = 0,
    sharding: bool = True,
    shard_size: int | None = None,
    attributes: dict[str, ty.Any] | None = None,
    overwrite: bool = False,
    ome_name: str | None = None,
    compressors: ty.Any = "auto",
) -> zarr.Array:
    """Create an OME-Zarr store with an empty full-resolution level, to be filled block by block.

    Parameters
    ----------
    path
        Output store, ``.ome.zarr`` is appended when the name has no zarr suffix.
    shape
        ``(c, y, x)`` or ``(y, x)`` shape of the full-resolution level.
    dtype
        Pixel data type.
    channel_names
        One name per channel, ``C0``, ``C1``, ... by default.
    resolution
        Pixel size in micrometers.
    tile_size
        Chunk side along y and x.
    fill_value
        Value of pixels that are never written; blocks equal to it are not stored.
    sharding
        Group chunks into shard files.
    shard_size
        Shard side along y and x, a multiple of ``tile_size``. By default a shard holds up to 4x4
        chunks and at most 16 MiB uncompressed. Match it to the blocks you write, so each shard is
        written once.
    attributes
        Extra root attributes stored next to the ``ome`` metadata.
    overwrite
        Replace an existing store instead of raising ``FileExistsError``.
    ome_name
        Multiscale name, the store name by default.
    compressors
        zarr compressors of every level, e.g. ``zarr.codecs.BloscCodec(cname="zstd", shuffle="bitshuffle")``;
        zarr's default (``"auto"``) otherwise. :func:`build_ome_zarr_pyramid` reuses them.

    Returns
    -------
    zarr.Array
        The full-resolution level. Write each block in one assignment aligned to ``array.shards``
        (or ``array.chunks`` without sharding), since a partial shard write rewrites the whole shard.
        Call :func:`build_ome_zarr_pyramid` once all blocks are written.
    """
    output_path = normalize_ome_zarr_path(path)
    if output_path.exists():
        if not overwrite:
            msg = f"OME-Zarr store {output_path} already exists."
            raise FileExistsError(msg)
        _remove_output_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(shape) not in (2, 3):
        msg = f"Expected a (c, y, x) or (y, x) shape, got {shape}."
        raise ValueError(msg)
    if shard_size is not None and (shard_size <= 0 or shard_size % tile_size):
        msg = f"shard_size ({shard_size}) must be a positive multiple of tile_size ({tile_size})."
        raise ValueError(msg)
    axes = "cyx" if len(shape) == 3 else "yx"
    n_channels = shape[0] if axes == "cyx" else 1
    channel_names = channel_names or [f"C{index}" for index in range(n_channels)]
    if len(channel_names) != n_channels:
        msg = f"Got {len(channel_names)} channel names for {n_channels} channels."
        raise ValueError(msg)

    root = zarr.open_group(str(output_path), mode="w", zarr_format=3)
    if attributes:
        root.attrs.update(attributes)
    chunks = _get_chunks(tuple(shape), axes, tile_size)
    array = _create_level(
        root, 0, tuple(shape), chunks, np.dtype(dtype), axes, fill_value, sharding, shard_size, compressors
    )
    datasets = [{"path": "0", "coordinateTransformations": _get_coordinate_transformations(axes, resolution, 0)[0]}]
    _set_ome_metadata(root, ome_name or output_path.name, axes, datasets, _get_omero_metadata(channel_names, None))
    return array


def build_ome_zarr_pyramid(
    path: PathLike,
    tile_size: int = 1024,
    transform: ty.Callable[[np.ndarray], np.ndarray] | None = None,
) -> int:
    """Add downsampled levels to an OME-Zarr store created by :func:`create_ome_zarr`.

    Each level halves y and x of the previous one (linear interpolation) and is read back from the
    stored previous level. Existing downsampled levels are replaced. Chunking, sharding, fill value and
    compressors follow the full-resolution level.

    Parameters
    ----------
    path
        Store created by :func:`create_ome_zarr`.
    tile_size
        Chunk side along y and x; levels are added until one fits in a tile.
    transform
        Applied to every block of a downsampled level before it is stored (same shape and dtype), e.g.
        the precision reduction applied to the full-resolution level.

    Returns
    -------
    int
        Number of levels in the store, including the full-resolution level.
    """
    root = zarr.open_group(str(path), mode="r+")
    ome = root.attrs["ome"]
    multiscale = ome["multiscales"][0]
    axes = "".join(axis["name"] for axis in multiscale["axes"])
    base = multiscale["datasets"][0]
    for key in list(root.array_keys()):
        if key != base["path"]:
            del root[key]
    level0 = root[base["path"]]
    sharding = level0.shards is not None
    max_layer = _get_max_layer((level0.shape[axes.index("y")], level0.shape[axes.index("x")]), tile_size)
    scale = next(item["scale"] for item in base["coordinateTransformations"] if item["type"] == "scale")

    datasets = [base]
    previous = level0
    for pyramid_index in range(1, max_layer + 1):
        source = da.from_zarr(previous, chunks=previous.shards or previous.chunks)
        output_shape = list(source.shape)
        for axis_name in "yx":
            output_shape[axes.index(axis_name)] //= 2
        level = _resize_dask_image(source, tuple(output_shape))
        previous = _create_level(
            root,
            pyramid_index,
            tuple(output_shape),
            _get_chunks(tuple(output_shape), axes, tile_size),
            level0.dtype,
            axes,
            level0.fill_value,
            sharding,
            compressors=level0.compressors,
        )
        level = level.rechunk(previous.shards or previous.chunks)
        if transform is not None:
            level = level.map_blocks(transform, dtype=level.dtype)
        da.store(level, previous)
        level_scale = [value * 2**pyramid_index if name in "yx" else value for name, value in zip(axes, scale)]
        datasets.append(
            {"path": str(pyramid_index), "coordinateTransformations": [{"type": "scale", "scale": level_scale}]}
        )
    multiscale["datasets"] = datasets
    root.attrs["ome"] = ome
    return len(datasets)


class OmeZarrWrapper:
    """OME-Zarr wrapper for incremental channel writes."""

    reader: BaseReader
    writer: OmeTiffWriter
    root: zarr.Group
    path: Path

    as_uint8: bool
    arrays: list[zarr.Array]
    axes: str
    channel_names: list[str]
    dtype: np.dtype
    n_channels: int
    output_path: Path
    pyramid_shapes: list[tuple[int, int]]
    resolution: float
    tmp_output_path: Path
    written_channels: set[int]
    write_pyramid: bool

    @property
    def is_rgb(self) -> bool:
        """Return whether the wrapped image is RGB."""
        return self.reader.is_rgb

    @contextmanager
    def write(
        self,
        channel_names: list[str],
        resolution: float,
        shape: tuple[int, ...],
        dtype: np.dtype,
        name: str,
        output_dir: Path | str = "",
        write_pyramid: bool = True,
        tile_size: int = 1024,
        as_uint8: bool | None = None,
        overwrite: bool = False,
        transformer: Transformer | None = None,
        ome_name: str | None = None,
        sharding: bool = True,
    ) -> ty.Generator[OmeZarrWrapper, None, None]:
        """Initialize an OME-Zarr store and yield a channel appender."""
        from image2image_io.readers._base_reader import DummyReader
        from image2image_io.writers.tiff_writer import OmeTiffWriter

        self.reader = DummyReader(
            channel_names=channel_names,
            resolution=resolution,
            shape=shape,
            dtype=dtype,
        )
        self.writer = OmeTiffWriter(reader=self.reader, transformer=transformer)
        self.channel_names = channel_names
        self.n_channels = len(channel_names)
        self.resolution = resolution
        self.as_uint8 = dtype == np.uint8 if as_uint8 is None else as_uint8
        self.dtype = np.dtype(np.uint8 if self.as_uint8 else dtype)
        self.axes = "yxc" if self.reader.is_rgb else "cyx"
        self.output_path = normalize_ome_zarr_path(Path(output_dir) / name)
        self.tmp_output_path = self.output_path.parent / f"{self.output_path.name}.tmp"
        self.written_channels = set()

        if not _prepare_output_path(self.output_path, overwrite):
            msg = f"OME-Zarr store {self.output_path} already exists."
            raise FileExistsError(msg)
        _remove_output_path(self.tmp_output_path)
        self.tmp_output_path.parent.mkdir(parents=True, exist_ok=True)

        y_size, x_size = _get_wrapper_yx_shape(self.reader, transformer)
        max_layer = _get_max_layer((y_size, x_size), tile_size) if write_pyramid else 0
        self.write_pyramid = max_layer > 0
        self.pyramid_shapes = _get_pyramid_shapes((y_size, x_size), max_layer)
        self.root = zarr.open_group(str(self.tmp_output_path), mode="w", zarr_format=3)
        self.arrays = self._create_datasets(tile_size, sharding)
        self._write_metadata(ome_name or self.output_path.name)

        try:
            yield self
            self._validate_written_channels()
        except Exception:
            _remove_output_path(self.tmp_output_path)
            raise

        retry(lambda: self.tmp_output_path.rename(self.output_path), PermissionError)()
        self.path = self.output_path
        logger.trace(f"Renamed temporary OME-Zarr store to {self.output_path}")

    def add_channel(self, channel_index: int | list[int], channel_name: str | list[str], array: np.ndarray) -> None:
        """Add one channel or one RGB channel group to the store."""
        if self.is_rgb:
            if not isinstance(channel_index, list) or not isinstance(channel_name, list):
                msg = "RGB OME-Zarr writing requires channel indices and names as lists."
                raise TypeError(msg)
            self._add_rgb_channel(channel_index, array)
            return
        if not isinstance(channel_index, int):
            msg = "Multichannel OME-Zarr writing requires a single integer channel index."
            raise TypeError(msg)
        self._add_multichannel_channel(channel_index, array)

    def _create_datasets(self, tile_size: int, sharding: bool) -> list[zarr.Array]:
        """Create empty zarr datasets for every pyramid level."""
        arrays = []
        for pyramid_index, (y_size, x_size) in enumerate(self.pyramid_shapes):
            shape = (y_size, x_size, self.n_channels) if self.axes == "yxc" else (self.n_channels, y_size, x_size)
            chunks = _get_chunks(shape, self.axes, tile_size)
            arrays.append(_create_level(self.root, pyramid_index, shape, chunks, self.dtype, self.axes, 0, sharding))
        return arrays

    def _write_metadata(self, name: str) -> None:
        """Write NGFF multiscale metadata for the pre-created datasets."""
        datasets = []
        transformations = _get_coordinate_transformations(self.axes, self.resolution, len(self.pyramid_shapes) - 1)
        for pyramid_index, transformation in enumerate(transformations):
            datasets.append({"path": str(pyramid_index), "coordinateTransformations": transformation})
        _set_ome_metadata(self.root, name, self.axes, datasets, _get_omero_metadata(self.channel_names, None))

    def _add_rgb_channel(self, channel_indices: list[int], array: np.ndarray) -> None:
        """Add an RGB image to the store."""
        if array.ndim != 3:
            msg = f"RGB array must be 3D, got shape {array.shape}."
            raise ValueError(msg)
        if len(channel_indices) != array.shape[2]:
            msg = "The number of RGB channel indices must match the array channel dimension."
            raise ValueError(msg)
        for channel_index in channel_indices:
            self._validate_channel_index(channel_index)
        for array_index, channel_index in enumerate(channel_indices):
            plane = self.writer._process_image(
                array[:, :, array_index],
                resolution=self.resolution,
                as_uint8=self.as_uint8,
            )
            self._write_plane(channel_index, plane)

    def _add_multichannel_channel(self, channel_index: int, array: np.ndarray) -> None:
        """Add a single channel to the store."""
        self._validate_channel_index(channel_index)
        plane = self.writer._process_image(array, resolution=self.resolution, as_uint8=self.as_uint8)
        self._write_plane(channel_index, plane)

    def _validate_channel_index(self, channel_index: int) -> None:
        """Validate a channel index before writing."""
        if channel_index < 0 or channel_index >= self.n_channels:
            msg = f"Channel index {channel_index} is outside the available channel range."
            raise IndexError(msg)
        if channel_index in self.written_channels:
            msg = f"Channel index {channel_index} has already been written."
            raise ValueError(msg)

    def _write_plane(self, channel_index: int, plane: np.ndarray) -> None:
        """Write a processed channel plane to all pyramid levels."""
        if plane.shape != self.pyramid_shapes[0]:
            msg = f"Channel plane shape {plane.shape} does not match expected shape {self.pyramid_shapes[0]}."
            raise ValueError(msg)
        for pyramid_index, (y_size, x_size) in enumerate(self.pyramid_shapes):
            if pyramid_index == 0:
                pyramid_plane = plane
            else:
                pyramid_plane = cv2.resize(plane, (x_size, y_size), interpolation=cv2.INTER_LINEAR)
            pyramid_plane = np.asarray(pyramid_plane, dtype=self.dtype)
            if self.axes == "yxc":
                self.arrays[pyramid_index][:, :, channel_index] = pyramid_plane
            else:
                self.arrays[pyramid_index][channel_index, :, :] = pyramid_plane
        self.written_channels.add(channel_index)

    def _validate_written_channels(self) -> None:
        """Validate that all channels were written before finalizing."""
        missing_channels = sorted(set(range(self.n_channels)) - self.written_channels)
        if missing_channels:
            msg = f"Cannot finalize OME-Zarr store; missing channel indices: {missing_channels}."
            raise ValueError(msg)


def normalize_ome_zarr_path(path: PathLike) -> Path:
    """Return a path ending in `.ome.zarr` or `.zarr`."""
    output_path = Path(path)
    if output_path.name.endswith((".ome.zarr", ".zarr")):
        return output_path
    return output_path.parent / f"{output_path.name}.ome.zarr"


def _prepare_output_path(path: Path, overwrite: bool) -> bool:
    """Prepare the output path for writing."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        return True
    if not overwrite:
        logger.warning("OME-Zarr store {} already exists, skipping...", path)
        return False
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    return True


def _remove_output_path(path: Path) -> None:
    """Remove an existing output path."""
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _prepare_channels(
    reader: BaseReader, channel_ids: list[int] | None, channel_names: list[str] | None
) -> tuple[list[int], list[str]]:
    """Return validated channel ids and names."""
    if channel_ids is None:
        channel_ids = list(range(reader.n_channels))
    if not all(isinstance(channel_id, int) for channel_id in channel_ids):
        msg = "OME-Zarr writing only supports integer channel ids."
        raise ValueError(msg)
    if channel_names is None:
        channel_names = reader.channel_names
    if len(channel_ids) != len(channel_names):
        channel_names = [channel_names[channel_id] for channel_id in channel_ids]
    if len(channel_ids) != len(channel_names):
        msg = "The number of channel ids and channel names does not match."
        raise ValueError(msg)
    return channel_ids, channel_names


def _reader_to_dask_image(reader: BaseReader, channel_ids: list[int]) -> tuple[da.Array, str]:
    """Convert a reader to a dask image and NGFF axes string."""
    channel_axis, _n_channels = reader.get_channel_axis_and_n_channels(reader.shape)
    if channel_axis is None:
        if channel_ids != [0]:
            msg = "Single-channel OME-Zarr writing only accepts channel id 0."
            raise ValueError(msg)
        return ensure_dask_array(reader.pyramid[0]), "yx"

    if reader.is_rgb:
        channels = [ensure_dask_array(reader.get_channel(channel_id, split_rgb=True)) for channel_id in channel_ids]
        return da.stack(channels, axis=0), "cyx"

    image = ensure_dask_array(reader.pyramid[0])
    if channel_axis == 0:
        return image[channel_ids, :, :], "cyx"
    if channel_axis == 1:
        return da.moveaxis(image[:, channel_ids, :], 1, 0), "cyx"
    if channel_axis == 2:
        return da.moveaxis(image[:, :, channel_ids], 2, 0), "cyx"
    msg = f"Unsupported channel axis {channel_axis} for OME-Zarr writing."
    raise ValueError(msg)


def _convert_to_uint8(image: da.Array, axes: str) -> da.Array:
    """Scale image intensities to uint8."""
    if image.dtype == np.uint8:
        return image
    if axes == "cyx":
        return da.stack([_scale_plane_to_uint8(image[index]) for index in range(image.shape[0])], axis=0)
    return _scale_plane_to_uint8(image)


def _scale_plane_to_uint8(image: da.Array) -> da.Array:
    """Scale a single image plane to uint8."""
    image = image.astype(np.float32)
    image_min = image.min()
    image_max = image.max()
    scaled = da.where(image_max > image_min, (image - image_min) / (image_max - image_min) * 255, 0)
    return da.clip(scaled, 0, 255).astype(np.uint8)


def _get_yx_shape(image: da.Array, axes: str) -> tuple[int, int]:
    """Return y/x shape from an image and axes string."""
    return int(image.shape[axes.index("y")]), int(image.shape[axes.index("x")])


def _get_wrapper_yx_shape(reader: BaseReader, transformer: Transformer | None) -> tuple[int, int]:
    """Return the output y/x shape for an incremental wrapper."""
    if transformer is not None:
        x_size, y_size = transformer.output_size
        return y_size, x_size
    return reader.image_shape


def _get_pyramid_shapes(image_shape: tuple[int, int], max_layer: int) -> list[tuple[int, int]]:
    """Return y/x shapes for every pyramid level."""
    y_size, x_size = image_shape
    return [(max(1, y_size // (2**level)), max(1, x_size // (2**level))) for level in range(max_layer + 1)]


def _get_max_layer(image_shape: tuple[int, int], tile_size: int) -> int:
    """Return the number of downsampled pyramid levels to write."""
    if tile_size <= 0:
        return 0
    max_layer = 0
    min_size = min(image_shape)
    while min_size // (2 ** (max_layer + 1)) >= tile_size:
        max_layer += 1
    return max_layer


def _get_chunks(shape: tuple[int, ...], axes: str, tile_size: int) -> tuple[int, ...]:
    """Return chunks for OME-Zarr writing."""
    if tile_size <= 0:
        return shape
    chunks = []
    for axis_name, axis_size in zip(axes, shape):
        if axis_name == "c":
            chunks.append(1)
        else:
            chunks.append(min(int(axis_size), tile_size))
    return tuple(chunks)


def _get_shards(
    shape: tuple[int, ...],
    chunks: tuple[int, ...],
    axes: str,
    dtype: npt.DTypeLike,
    shard_size: int | None = None,
) -> tuple[int, ...] | None:
    """Return a shard shape grouping y/x chunks, or None when a shard would hold a single chunk.

    Without ``shard_size``, a shard holds up to 4x4 chunks and at most 16 MiB uncompressed.
    """
    factor = 0
    if shard_size is None:
        chunk_bytes = math.prod(chunks) * np.dtype(dtype).itemsize
        factor = min(_MAX_SHARD_FACTOR, max(1, math.isqrt(_MAX_SHARD_BYTES // chunk_bytes)))
    shards = []
    for axis_name, size, chunk in zip(axes, shape, chunks):
        if axis_name not in "yx":
            shards.append(chunk)
            continue
        n_chunks = factor if shard_size is None else max(1, shard_size // chunk)
        shards.append(chunk * min(n_chunks, math.ceil(size / chunk)))
    return None if tuple(shards) == tuple(chunks) else tuple(shards)


def _create_level(
    root: zarr.Group,
    index: int,
    shape: tuple[int, ...],
    chunks: tuple[int, ...],
    dtype: npt.DTypeLike,
    axes: str,
    fill_value: float,
    sharding: bool,
    shard_size: int | None = None,
    compressors: ty.Any = "auto",
) -> zarr.Array:
    """Create one pyramid level array, optionally sharded, named by its axes."""
    return root.create_array(
        name=str(index),
        shape=shape,
        chunks=chunks,
        shards=_get_shards(shape, chunks, axes, dtype, shard_size) if sharding else None,
        dtype=dtype,
        fill_value=fill_value,
        dimension_names=tuple(axes),
        compressors=compressors,
    )


def _set_ome_metadata(
    root: zarr.Group,
    name: str,
    axes: str,
    datasets: list[dict[str, ty.Any]],
    omero: dict[str, list[dict[str, str]]],
) -> None:
    """Write NGFF 0.5 metadata under the root ``ome`` attribute."""
    root.attrs["ome"] = {
        "version": NGFF_VERSION,
        "multiscales": [{"name": name, "axes": _get_axes_metadata(axes), "datasets": datasets}],
        "omero": omero,
    }


def _get_coordinate_transformations(axes: str, resolution: float, max_layer: int) -> list[list[dict[str, ty.Any]]]:
    """Return NGFF scale coordinate transformations for each pyramid level."""
    transformations = []
    for pyramid_index in range(max_layer + 1):
        downscale = 2**pyramid_index
        scale = [1.0 if axis_name == "c" else float(resolution) * downscale for axis_name in axes]
        transformations.append([{"type": "scale", "scale": scale}])
    return transformations


def _get_axes_metadata(axes: str) -> list[dict[str, str]]:
    """Return NGFF axes metadata."""
    return [
        {"name": axis_name, "type": "channel"}
        if axis_name == "c"
        else {"name": axis_name, "type": "space", "unit": "micrometer"}
        for axis_name in axes
    ]


def _get_omero_metadata(channel_names: list[str], channel_colors: list[str] | None) -> dict[str, list[dict[str, str]]]:
    """Return OMERO channel metadata."""
    channels = []
    for index, channel_name in enumerate(channel_names):
        channel = {"label": channel_name}
        if channel_colors and index < len(channel_colors):
            channel["color"] = channel_colors[index].lstrip("#")
        channels.append(channel)
    return {"channels": channels}
