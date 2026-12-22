"""Tile-streaming OME-TIFF writer for images that do not fit in memory.

The plane-based writers (`OmeTiffWriter`, `OmeTiffWrapper`) need each channel as an in-memory array. For gigapixel,
many-channel images (e.g. (200, 80000, 60000) float32) a single plane is tens of GB, so this writer streams tiles
instead: tifffile's ``TiffWriter.write`` is given a generator of tiles, and the source is read in tile-row blocks that
are a few tiles wide (aligned with the source ``.chunks`` when available). Peak memory is bounded by a few blocks
(``OmeTiffTileWriter.max_block_bytes``), never by a plane. Source chunks taller than the tile size are read once per
tile row they span, so chunks of at most ``tile_size`` rows read best.

The file layout is taken from the existing writer: `OmeTiffWriter._prepare_tiff` (through a `DummyReader`, as
`OmeTiffWrapper` does) decides the output/temporary file names, OME-XML, tile size, number of pyramid levels,
compression and photometric options. Each channel is one page with its sub-resolutions stored as SubIFDs; the file is
written to ``<name>.ome.tiff.tmp`` and renamed when complete.

Pyramid design
--------------
With SubIFDs, all sub-resolutions of a channel must be written right after the channel's full-resolution page, so
level k+1 must be available once level k has been written. Levels are therefore built level-by-level: while level k is
streamed into the TIFF, each block is reduced 2x2 and written to an uncompressed temporary zarr store (in the system
temp directory, set with TMP/TEMP/TMPDIR, removed afterwards), which is then streamed as level k+1. The source is read
exactly once per channel (twice with ``as_uint8``, which needs the channel min/max first). The temporary store holds the
reduced levels of a single channel only (~1/3 of one plane) and is reused for every channel.

The alternative, computing every sub-resolution tile directly from level 0, re-reads the source once per level and needs
a 2^k-times larger read per tile, which is not bounded by a tile at deep levels and is expensive when the source is
computed lazily (e.g. a dask graph).

Down-sampling is a 2x2 mean anchored at the image origin (an odd last row/column is dropped, which gives the same
``size // 2`` level shapes as the existing writer), computed with ``cv2.resize(..., INTER_AREA)``. Level 1 is
therefore identical to the existing writer when both dimensions are even: its ``cv2.resize(..., INTER_LINEAR)``
switches to the same area kernel when the scale is exactly 2. The exceptions are OpenCV with Intel IPP (x86 builds),
where that call goes through IPP, which rounds differently: integers can then differ by 1 and floats by 1 ULP, and uint8
RGB on arm64, where OpenCV 5 rounds up after each axis: the existing writer's values can then be 1 too high.
Level k >= 2 differs: the existing writer resizes level 0
directly with bilinear interpolation (which averages only the central 2x2 pixels of each 2^k x 2^k block, and drifts
slightly when a dimension is not a multiple of 2^k), while this writer averages the whole block. Both agree on smooth
data.

Differences from the plane-based writer: pages are always tiled (the existing writer writes untiled pages when there
is no pyramid or the image is smaller than a tile; streaming needs tiles), and edge tiles are zero-padded by tifffile.
Neither is visible when reading the image back.
"""

from __future__ import annotations

import math
import shutil
import tempfile
import typing as ty
from pathlib import Path

import cv2
import numpy as np
import zarr
from koyo.timer import MeasureTimer
from koyo.typing import PathLike
from loguru import logger
from tifffile import TiffWriter
from tqdm import tqdm

from image2image_io.utils.utilities import guess_rgb
from image2image_io.writers.tiff_writer import OmeTiffWriter

# dtypes accepted by cv2.resize with INTER_AREA
_CV2_DTYPES = (np.uint8, np.uint16, np.int16, np.float32, np.float64)


class SliceableArray(ty.Protocol):
    """Array-like object that can be sliced into numpy arrays (numpy, memmap, zarr, dask, ...)."""

    shape: tuple[int, ...]
    dtype: ty.Any

    def __getitem__(self, key: ty.Any) -> ty.Any:
        """Return the requested region."""
        ...


BlockReader = ty.Callable[[int, int, int, int], np.ndarray]


class OmeTiffTileWriter:
    """OME-TIFF writer that streams tiles from an array-like source.

    Attributes
    ----------
    max_block_bytes: int
        Upper bound on the size of a single block read from the source (and buffered by tifffile before compression).
        A block is always at least one tile.
    """

    max_block_bytes: int = 16 * 1024**2

    def __init__(
        self,
        array: SliceableArray,
        resolution: float,
        channel_names: list[str] | None = None,
        is_rgb: bool | None = None,
        crop_mask: np.ndarray | None = None,
    ):
        """Class for writing large array-like images to pyramidal OME-TIFF tile-by-tile.

        Parameters
        ----------
        array: SliceableArray
            Image with (C, Y, X), (Y, X) or RGB (Y, X, 3) layout. Anything that returns numpy-convertible data when
            sliced works, e.g. zarr.Array, dask array, numpy array or memmap.
        resolution: float
            Pixel size in um.
        channel_names: list of str, optional
            Channel names. Defaults to C0, C1, ... (or R, G, B for RGB images).
        is_rgb: bool, optional
            Whether the array is an interleaved RGB(A) image (Y, X, 3 or 4). None (default) guesses it from the shape:
            any 3-D array whose last dimension is 3 or 4 is treated as RGB, which also matches a (C, Y, X) array with
            X in (3, 4). Pass False for such multichannel arrays, True to require RGB (raises ValueError if the
            shape is not (Y, X, 3) or (Y, X, 4)).
        crop_mask: np.ndarray, optional
            (Y, X) mask of 0 and 1 that every channel is multiplied by, after the conversion to uint8 (like
            `OmeTiffWriter`). It is read one block at a time, so it can be a memory-mapped or zarr array.
        """
        shape = tuple(int(s) for s in array.shape)
        if len(shape) not in (2, 3):
            msg = f"Expected array with (C, Y, X), (Y, X) or (Y, X, 3) shape, got {shape}."
            raise ValueError(msg)
        if is_rgb is None:
            is_rgb = guess_rgb(shape)
        elif is_rgb and (len(shape) != 3 or shape[2] not in (3, 4)):
            msg = f"is_rgb=True needs a (Y, X, 3) or (Y, X, 4) array, got shape {shape}."
            raise ValueError(msg)
        self.array = array
        self.shape = shape
        self.dtype = np.dtype(array.dtype)
        self.resolution = resolution
        self.is_rgb = bool(is_rgb)
        if self.is_rgb:
            self.n_channels, self.image_shape, self.n_samples = 1, (shape[0], shape[1]), shape[2]
        elif len(shape) == 2:
            self.n_channels, self.image_shape, self.n_samples = 1, shape, 1
        else:
            self.n_channels, self.image_shape, self.n_samples = shape[0], (shape[1], shape[2]), 1
        if min(self.image_shape) == 0 or self.n_channels == 0:
            msg = f"Cannot write an empty image (shape={shape})."
            raise ValueError(msg)

        if channel_names is None:
            if self.is_rgb and self.n_samples == 3:
                channel_names = ["R", "G", "B"]
            else:
                n = self.n_samples if self.is_rgb else self.n_channels
                channel_names = [f"C{i}" for i in range(n)]
        expected = self.n_samples if self.is_rgb else self.n_channels
        if len(channel_names) != expected:
            msg = f"Expected {expected} channel names, got {len(channel_names)}."
            raise ValueError(msg)
        self.channel_names = list(channel_names)
        if crop_mask is not None and tuple(crop_mask.shape) != self.image_shape:
            msg = f"The crop mask shape {tuple(crop_mask.shape)} does not match the image shape {self.image_shape}."
            raise ValueError(msg)
        self.crop_mask = crop_mask

    def write(
        self,
        name: str,
        output_dir: PathLike = "",
        write_pyramid: bool = True,
        tile_size: int = 1024,
        compression: str | None = "default",
        as_uint8: bool = False,
        overwrite: bool = False,
        ome_name: str | None = None,
    ) -> Path:
        """Write the image to OME-TIFF tile-by-tile.

        Parameters
        ----------
        name: str
            Name to be written WITHOUT extension, for example if name = "cool_image" the file would be
            "cool_image.ome.tiff"
        output_dir: PathLike
            Directory where the image will be saved
        write_pyramid: bool
            Whether to write the OME-TIFF with sub-resolutions or not
        tile_size: int
            What size to write OME-TIFF tiles to disk, must be a multiple of 16
        compression: str
            tifffile string to pass to compression argument, defaults to "deflate" for minisblack
            and "jpeg" for RGB type images
        as_uint8: bool
            Whether to save the image in the 0-255 intensity range (rescaled per channel using the channel's min/max),
            substantially reducing file size at the cost of some intensity information. Requires an extra pass over
            the source.
        overwrite: bool
            Whether to overwrite the file if it already exists
        ome_name: str
            Name to be written to the OME-XML metadata, if None, the name is the same as the image name

        Returns
        -------
        output_file_name: Path
            File path to the written OME-TIFF (or the existing file if it exists and overwrite is False)
        """
        from image2image_io.readers._base_reader import DummyReader

        if tile_size <= 0 or tile_size % 16 != 0:
            msg = f"Tile size must be a positive multiple of 16, got {tile_size}."
            raise ValueError(msg)

        reader = DummyReader(
            resolution=self.resolution, channel_names=self.channel_names, shape=self.shape, dtype=self.dtype
        )
        # the reader would guess RGB and the image shape from the array shape again; use this writer's decision
        reader._is_rgb = self.is_rgb
        reader._image_shape = self.image_shape
        writer = OmeTiffWriter(reader)
        tmp_output_file_name, output_file_name, options, _, _, as_uint8_, write_pyramid = writer._prepare_tiff(
            name=name,
            output_dir=output_dir,
            write_pyramid=write_pyramid,
            tile_size=tile_size,
            compression=compression,
            as_uint8=as_uint8,
            channel_names=self.channel_names,
            overwrite=overwrite,
            ome_name=ome_name,
        )
        # no output file name means we are skipping
        if tmp_output_file_name is None:
            return Path(output_file_name)
        assert options is not None, "Options must be defined"

        y_size, x_size = self.image_shape
        n_levels = writer.n_pyr_levels if write_pyramid else 1
        level_shapes = [(y_size >> level, x_size >> level) for level in range(n_levels)]
        # streaming always needs tiles, even when the existing writer would write untiled pages
        tile = writer.tile_size or min(tile_size, _round_up(max(y_size, x_size), 16))
        options = {**options, "tile": (tile, tile)}
        convert = bool(as_uint8_) and self.dtype != np.uint8
        out_dtype = np.dtype(np.uint8) if convert else self.dtype
        logger.trace(f"Streaming tiles of {tile}x{tile}; pyramid levels: {level_shapes}")

        tmp_dir = None
        try:
            with TiffWriter(tmp_output_file_name, bigtiff=True) as tif, MeasureTimer() as main_timer:
                levels: list[zarr.Array] = []
                if n_levels > 1:
                    # local temp dir, not next to the output: on network shares the chunk files (rewritten for every
                    # channel) can fail to be replaced and the directory can end up inaccessible
                    tmp_dir = Path(tempfile.mkdtemp(prefix=f"{output_file_name.name}."))
                    levels = self._create_level_stores(tmp_dir, level_shapes[1:], tile, out_dtype)

                for channel_index in tqdm(range(self.n_channels), desc="Writing channels..."):
                    channel_name = "RGB" if self.is_rgb else self.channel_names[channel_index]
                    read_block = self._get_source_reader(channel_index)
                    if convert:
                        read_block = self._get_uint8_reader(read_block, tile)
                    if self.crop_mask is not None:
                        read_block = _get_masked_reader(read_block, self.crop_mask)
                    self._write_channel(
                        tif,
                        read_block,
                        channel_index,
                        channel_name,
                        levels,
                        level_shapes,
                        tile,
                        out_dtype,
                        options,
                        subifds=writer.subifds,
                        description=writer.omexml,
                    )
            logger.trace(f"Exported OME-TIFF in {main_timer()}")
        except BaseException:
            Path(tmp_output_file_name).unlink(missing_ok=True)
            raise
        finally:
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                if tmp_dir.exists():
                    logger.warning(f"Could not remove temporary directory '{tmp_dir}'.")

        return writer._finalize_output(tmp_output_file_name, output_file_name)

    def _write_channel(
        self,
        tif: TiffWriter,
        read_block: BlockReader,
        channel_index: int,
        channel_name: str,
        levels: list[zarr.Array],
        level_shapes: list[tuple[int, int]],
        tile: int,
        dtype: np.dtype,
        options: dict[str, ty.Any],
        subifds: int | None,
        description: bytes,
    ) -> None:
        """Write one channel page and its sub-resolutions."""
        msg = f"Writing image for channel={channel_name} ({channel_index})"
        past_msg = msg.replace("Writing", "Wrote")
        logger.trace(f"{msg} - {level_shapes[0]}...")
        with MeasureTimer() as write_timer:
            for level, level_shape in enumerate(level_shapes):
                if level > 0:
                    logger.trace(f"{msg} pyramid index {level} - {level_shape}...")
                    read_block = _get_zarr_reader(levels[level - 1])
                target = levels[level] if level < len(levels) else None
                block_width = self._get_block_width(level, level_shape[1], tile, dtype)
                tiles = _iter_tiles(read_block, level_shape, tile, block_width, target)
                buffersize = tile * block_width * self.n_samples * dtype.itemsize
                shape = (*level_shape, self.n_samples) if self.is_rgb else level_shape
                if level == 0:
                    tif.write(
                        tiles,
                        shape=shape,
                        dtype=dtype,
                        subifds=subifds,
                        description=description,
                        buffersize=buffersize,
                        **options,
                    )
                else:
                    tif.write(tiles, shape=shape, dtype=dtype, buffersize=buffersize, subfiletype=1, **options)
                logger.trace(f"{past_msg} pyramid index {level} in {write_timer(since_last=True)}")

    def _get_block_width(self, level: int, width: int, tile: int, dtype: np.dtype) -> int:
        """Width of the blocks read at once: as many tiles as fit in the budget, aligned to the source chunks."""
        tile_bytes = tile * tile * self.n_samples * dtype.itemsize
        n_tiles = max(1, self.max_block_bytes // tile_bytes)
        chunk_width = _get_chunk_width(self.array, -2 if self.is_rgb else -1) if level == 0 else None
        if chunk_width:
            chunk_tiles = math.ceil(chunk_width / tile)
            if n_tiles >= chunk_tiles:
                n_tiles -= n_tiles % chunk_tiles
        return min(n_tiles * tile, _round_up(width, tile))

    def _create_level_stores(
        self, path: Path, level_shapes: list[tuple[int, int]], tile: int, dtype: np.dtype
    ) -> list[zarr.Array]:
        """Create uncompressed temporary stores for the sub-resolutions of one channel."""
        # level k is filled with blocks of tile // 2 rows (reduced from tile rows), so these chunks are written whole
        chunk = max(tile // 2, 1)
        stores = []
        for level, (y_size, x_size) in enumerate(level_shapes, start=1):
            shape: tuple[int, ...] = (y_size, x_size, self.n_samples) if self.is_rgb else (y_size, x_size)
            chunks: tuple[int, ...] = (chunk, chunk, self.n_samples) if self.is_rgb else (chunk, chunk)
            stores.append(
                zarr.create_array(
                    store=str(path / str(level)),
                    shape=shape,
                    chunks=chunks,
                    dtype=dtype,
                    compressors=None,
                    fill_value=0,
                    zarr_format=3,
                )
            )
        return stores

    def _get_source_reader(self, channel_index: int) -> BlockReader:
        """Return function that reads a (Y, X) or (Y, X, S) block of the channel from the source."""
        array = self.array
        if self.is_rgb or len(self.shape) == 2:

            def _read(y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
                return np.asarray(array[y0:y1, x0:x1])

        else:

            def _read(y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
                return np.asarray(array[channel_index, y0:y1, x0:x1])

        return _read

    def _get_uint8_reader(self, read_block: BlockReader, tile: int) -> BlockReader:
        """Wrap reader so that blocks are rescaled to 0-255 using the channel min/max (same as the existing writer)."""
        y_size, x_size = self.image_shape
        block_width = self._get_block_width(0, x_size, tile, self.dtype)
        min_value, max_value = None, None
        for y0 in range(0, y_size, tile):
            for x0 in range(0, x_size, block_width):
                block = read_block(y0, min(y0 + tile, y_size), x0, min(x0 + block_width, x_size))
                block_min, block_max = block.min(axis=(0, 1)), block.max(axis=(0, 1))
                min_value = block_min if min_value is None else np.minimum(min_value, block_min)
                max_value = block_max if max_value is None else np.maximum(max_value, block_max)
        scale, shift = _get_rescale_factors(np.asarray(min_value, np.float64), np.asarray(max_value, np.float64))
        dtype = self.dtype

        def _read(y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
            return _rescale_to_uint8(read_block(y0, y1, x0, x1), scale, shift, dtype)

        return _read


def write_ome_tiff_from_tiles(
    path: PathLike,
    array: SliceableArray,
    resolution: float,
    channel_names: list[str] | None = None,
    tile_size: int = 1024,
    compression: str | None = "default",
    write_pyramid: bool = True,
    as_uint8: bool = False,
    ome_name: str | None = None,
    overwrite: bool = False,
    is_rgb: bool | None = None,
) -> Path:
    """Write a large array-like image to pyramidal OME-TIFF by streaming tiles.

    Unlike `write_ome_tiff_from_array`, the image is never loaded as a whole plane: the source is read in tile-sized
    blocks, so memory use is bounded by a few tiles. The output has the same structure as the file written by
    `write_ome_tiff_from_array` (pyramid levels, channel names, pixel size, dtype, compression).

    Parameters
    ----------
    path: PathLike
        Output path, e.g. "path/to/image.ome.tiff".
    array: SliceableArray
        Image with (C, Y, X), (Y, X) or RGB (Y, X, 3) layout, e.g. zarr.Array, dask array, numpy array or memmap.
        Reads are aligned with ``array.chunks`` when available; chunks of at most ``tile_size`` rows read best.
    resolution: float
        Pixel size in um.
    channel_names: list of str, optional
        Channel names. Defaults to C0, C1, ... (or R, G, B for RGB images).
    tile_size: int
        Tile size, must be a multiple of 16. It also determines the number of pyramid levels.
    compression: str, optional
        tifffile compression, "default" means "deflate" for multichannel and "jpeg" for RGB images.
    write_pyramid: bool
        Whether to write sub-resolutions.
    as_uint8: bool
        Whether to rescale each channel to 0-255 and save as uint8. Requires an extra pass over the source.
    ome_name: str, optional
        Name written to the OME-XML metadata. Defaults to the file name.
    overwrite: bool
        Whether to overwrite an existing file. If False and the file exists, it is left untouched.
    is_rgb: bool, optional
        Whether the array is an interleaved RGB(A) image. None (default) guesses it from the shape (a 3-D array whose
        last dimension is 3 or 4 is RGB, including a (C, Y, X) array with X in (3, 4)); False forces (C, Y, X)
        channels; True requires a (Y, X, 3) or (Y, X, 4) array and raises ValueError otherwise.

    Returns
    -------
    Path
        Path to the OME-TIFF file.
    """
    path = Path(path)
    filename = path.name.replace(".ome.tiff", "")
    writer = OmeTiffTileWriter(array, resolution=resolution, channel_names=channel_names, is_rgb=is_rgb)
    return writer.write(
        filename,
        path.parent,
        write_pyramid=write_pyramid,
        tile_size=tile_size,
        compression=compression,
        as_uint8=as_uint8,
        overwrite=overwrite,
        ome_name=ome_name,
    )


def _iter_tiles(
    read_block: BlockReader,
    shape: tuple[int, int],
    tile: int,
    block_width: int,
    target: zarr.Array | None = None,
) -> ty.Generator[np.ndarray, None, None]:
    """Yield tiles in row-major order (as tifffile expects), reading blocks of one tile row and `block_width` columns.

    Edge tiles are yielded as they are; tifffile pads them to the full tile size. If `target` is given, every block is
    also reduced 2x2 and written to it.
    """
    y_size, x_size = shape
    for y0 in range(0, y_size, tile):
        y1 = min(y0 + tile, y_size)
        for bx0 in range(0, x_size, block_width):
            block = read_block(y0, y1, bx0, min(bx0 + block_width, x_size))
            if target is not None:
                reduced = downsample_2x(block)
                if reduced.size:
                    # tile and block_width are even, so offsets stay on the level's 2x2 grid
                    ty0, tx0 = y0 // 2, bx0 // 2
                    target[ty0 : ty0 + reduced.shape[0], tx0 : tx0 + reduced.shape[1]] = reduced
            for x0 in range(0, block.shape[1], tile):
                yield block[:, x0 : x0 + tile]


def downsample_2x(image: np.ndarray) -> np.ndarray:
    """Reduce (Y, X) or (Y, X, S) image by 2x2 mean; an odd last row/column is dropped.

    Uses the same kernel as the existing writer's level 1 (cv2 area interpolation, rounding integers half up).
    """
    y_size, x_size = image.shape[0] // 2, image.shape[1] // 2
    image = image[: y_size * 2, : x_size * 2]
    if image.size == 0:
        return image[:y_size, :x_size]
    if image.dtype.type in _CV2_DTYPES and (image.ndim == 2 or image.shape[2] <= 4):
        reduced = cv2.resize(image, (x_size, y_size), interpolation=cv2.INTER_AREA)
        # cv2 drops a trailing singleton dimension
        return reduced.reshape(y_size, x_size, *image.shape[2:])
    accum_dtype = np.int64 if np.issubdtype(image.dtype, np.integer) else np.float64
    total = image[0::2, 0::2].astype(accum_dtype) + image[1::2, 0::2] + image[0::2, 1::2] + image[1::2, 1::2]
    if accum_dtype is np.int64:
        return ((total + 2) // 4).astype(image.dtype)
    return (total * 0.25).astype(image.dtype)


def _get_rescale_factors(min_value: np.ndarray, max_value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return scale and shift that map [min, max] to [0, 255], following SimpleITK's RescaleIntensity."""
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(
            min_value != max_value,
            255.0 / (max_value - min_value),
            np.where(max_value != 0, 255.0 / max_value, 0.0),
        )
    return scale, -min_value * scale


def _rescale_to_uint8(block: np.ndarray, scale: np.ndarray, shift: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Rescale block to uint8, matching SimpleITK's RescaleIntensity followed by Cast as used by the existing writer."""
    # SimpleITK rescales in double, casts back to the input type and clamps, then casts (truncates) to uint8
    rescaled = block.astype(np.float64) * scale + shift
    rescaled = np.clip(rescaled.astype(dtype), 0, 255)
    return rescaled.astype(np.uint8)


def _get_masked_reader(read_block: BlockReader, crop_mask: SliceableArray) -> BlockReader:
    """Wrap reader so that blocks are multiplied by the matching region of the (Y, X) crop mask."""

    def _read(y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        block = read_block(y0, y1, x0, x1)
        mask = np.asarray(crop_mask[y0:y1, x0:x1])
        if block.ndim == 3:
            mask = mask[..., None]
        return (block * mask).astype(block.dtype, copy=False)

    return _read


def _get_zarr_reader(array: zarr.Array) -> BlockReader:
    """Return function that reads a block from a temporary pyramid level."""

    def _read(y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        return array[y0:y1, x0:x1]

    return _read


def _get_chunk_width(array: SliceableArray, axis: int) -> int | None:
    """Return chunk size along `axis` for zarr/dask arrays, or None if the array is not chunked."""
    chunks = getattr(array, "chunks", None)
    if not chunks:
        return None
    chunk = chunks[axis]
    if isinstance(chunk, tuple):  # dask
        chunk = max(chunk)
    return int(chunk)


def _round_up(value: int, multiple: int) -> int:
    """Round up to the nearest multiple."""
    return math.ceil(value / multiple) * multiple
