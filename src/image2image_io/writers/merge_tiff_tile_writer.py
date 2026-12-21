"""Tile-streaming OME-TIFF writer that merges several images into one file.

`MergeOmeTiffWriter` reads (and transforms) each channel as a whole plane. This writer reads every channel one block
at a time and streams it through `OmeTiffTileWriter`, so memory stays bounded by a few blocks whatever the image size.

Each image is read through a `ChannelSource`. By default that is the image's reader (`ReaderChannelSource`); callers
that resample images tile by tile (e.g. registration) pass their own sources, which must all share one output grid.
Whole-plane transformers are not supported here: use `MergeOmeTiffWriter` for those.

The output follows `MergeOmeTiffWriter`: channels are named '<channel> - <image>' and stored as the widest data type
of the images. The pyramid and the as_uint8 conversion follow `OmeTiffTileWriter`, which differ in two ways: levels
below the first sub-resolution average whole blocks, and with ``as_uint8`` a channel is only rescaled to 0-255 when the
merged data type is not already uint8 (`MergeOmeTiffWriter` also stretches uint8 channels).
"""

from __future__ import annotations

import typing as ty
from pathlib import Path

import numpy as np
from koyo.typing import PathLike
from loguru import logger

from image2image_io.writers._mixins import MergeWriterMixin
from image2image_io.writers.tiff_tile_writer import OmeTiffTileWriter

if ty.TYPE_CHECKING:
    from image2image_io.models.merge import MergeImages
    from image2image_io.readers import BaseReader


class ChannelSource(ty.Protocol):
    """Channels of one image on the output grid of the merge, read one region at a time."""

    image_shape: tuple[int, int]
    resolution: float

    def read_channel(self, channel_id: int, y_slice: slice, x_slice: slice) -> np.ndarray:
        """Return the (Y, X) region of a channel of the image."""
        ...


class ReaderChannelSource:
    """Channels of a reader as they are stored; the samples of an RGB image are separate channels."""

    def __init__(self, reader: BaseReader):
        self.reader = reader
        self.image_shape = tuple(int(i) for i in reader.image_shape)
        self.resolution = float(reader.resolution)

    def read_channel(self, channel_id: int, y_slice: slice, x_slice: slice) -> np.ndarray:
        """Return the (Y, X) region of a channel of the reader."""
        pixels = self.reader.get_channel(channel_id, split_rgb=True)[y_slice, x_slice]
        if hasattr(pixels, "compute"):
            pixels = pixels.compute()
        return np.asarray(pixels)


class MergedChannels:
    """Sliceable (C, Y, X) view of selected channels of several images, cast to one data type, read block by block.

    Parameters
    ----------
    channels: list of (ChannelSource, int)
        Image and channel id of every output channel, in order.
    dtype: np.dtype
        Data type of the merged image.
    """

    is_rgb = False

    def __init__(self, channels: list[tuple[ChannelSource, int]], dtype: np.dtype):
        if not channels:
            raise ValueError("At least one channel is needed to merge.")
        image_shape = channels[0][0].image_shape
        if any(tuple(source.image_shape) != tuple(image_shape) for source, _ in channels):
            raise ValueError("Merged images must share one output grid.")
        self.channels = channels
        self.dtype = np.dtype(dtype)
        self.image_shape = tuple(image_shape)
        self.shape = (len(channels), *self.image_shape)

    def __getitem__(self, key: tuple[int, slice, slice]) -> np.ndarray:
        """Return the (Y, X) block of a channel."""
        channel, y_slice, x_slice = key
        source, channel_id = self.channels[channel]
        return source.read_channel(channel_id, y_slice, x_slice).astype(self.dtype, copy=False)


class MergeOmeTiffTileWriter(MergeWriterMixin):
    """Write several images into one pyramidal OME-TIFF, streaming tiles rather than whole planes."""

    def __init__(
        self,
        merge: MergeImages,
        sources: list[ChannelSource] | None = None,
        crop_mask: np.ndarray | None = None,
    ):
        """Class for writing multiple images to a single OME-TIFF tile-by-tile.

        Parameters
        ----------
        merge: MergeImages
            Images to merge, with their channel names and channel ids.
        sources: list of ChannelSource, optional
            Where the channels of each image are read from, e.g. images resampled onto a registration grid. They must
            share one output grid. Defaults to the readers of `merge`, which must then have the same size.
        crop_mask: np.ndarray, optional
            (Y, X) mask of 0 and 1 that every channel is multiplied by, after the conversion to uint8.
        """
        self.merge = merge
        self.sources = sources if sources is not None else [ReaderChannelSource(r) for r in merge.readers]
        if len(self.sources) != len(merge.readers):
            raise ValueError(f"Expected {len(merge.readers)} channel sources, got {len(self.sources)}.")
        self.crop_mask = crop_mask

    def write(
        self,
        name: str,
        reader_names: list[str],
        output_dir: PathLike = "",
        tile_size: int = 1024,
        as_uint8: bool | None = False,
        channel_ids: list[list[int] | None] | None = None,
        write_pyramid: bool = True,
        compression: str | None = "default",
        overwrite: bool = True,
    ) -> Path:
        """Write the merged image.

        Parameters
        ----------
        name: str
            Name to be written WITHOUT the extension, for example if name = "cool_image" the file would be
            "cool_image.ome.tiff"
        reader_names: list of str
            Names added after each channel name of a given image to distinguish it.
        output_dir: PathLike
            Directory where the image will be saved
        tile_size: int
            What size to write OME-TIFF tiles to disk, must be a multiple of 16
        as_uint8: bool
            Whether to rescale each channel to 0-255 and save as uint8. Channels are left as they are when the merged
            data type is already uint8.
        channel_ids: list of list of int, optional
            Channel ids to write for each image, None selects all channels of an image.
        write_pyramid: bool
            Whether to write sub-resolutions.
        compression: str, optional
            tifffile compression, "default" means "deflate".
        overwrite: bool
            Whether to replace an existing file (as `MergeOmeTiffWriter` does). If False, it is left untouched.

        Returns
        -------
        Path
            Path to the OME-TIFF file.
        """
        channel_ids_ = self._check_channel_ids(channel_ids)
        channel_names = self._get_channel_names(reader_names)
        merged = MergedChannels(
            [(source, channel_id) for source, ids in zip(self.sources, channel_ids_) for channel_id in ids],
            self._get_merge_dtype(),
        )
        names = [channel_names[index][channel_id] for index, ids in enumerate(channel_ids_) for channel_id in ids]
        logger.info(f"Writing channels: {channel_ids_}")
        logger.info(f"Writing channel names: {names}")
        writer = OmeTiffTileWriter(
            merged, resolution=self.sources[0].resolution, channel_names=names, is_rgb=False, crop_mask=self.crop_mask
        )
        return writer.write(
            name,
            output_dir=output_dir,
            write_pyramid=write_pyramid,
            tile_size=tile_size,
            compression=compression,
            as_uint8=bool(as_uint8),
            overwrite=overwrite,
        )
