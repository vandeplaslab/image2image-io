"""Mixins shared by the OME-TIFF writers."""

from __future__ import annotations

import typing as ty
from pathlib import Path

import numpy as np
from koyo.decorators import retry
from loguru import logger

from image2image_io.readers.utilities import prepare_ome_xml_str
from image2image_io.utils.utilities import get_pyramid_info

if ty.TYPE_CHECKING:
    from image2image_io.models.merge import MergeImages


class TransformerLike(ty.Protocol):
    """Output grid of a transformer, with the size in (x, y) order."""

    output_size: tuple[int, int]
    output_spacing: tuple[float, float]


class OmeTiffLayoutMixin:
    """Output size, pyramid, OME-XML, compression and file handling of the plane-by-plane OME-TIFF writers.

    Attributes
    ----------
    x_size: int
        Size of the output image after transformation in x
    y_size: int
        Size of the output image after transformation in y
    tile_size: int
        Size of tiles to be written
    pyr_levels: list of tuples of int:
        Size of down-sampled images in pyramid
    n_pyr_levels: int
        Number of downsamples in pyramid
    PhysicalSizeY: float
        physical size of image in micron for OME-TIFF in Y
    PhysicalSizeX: float
        physical size of image in micron for OME-TIFF in X
    subifds: int
        Number of sub-resolutions for pyramidal OME-TIFF
    compression: str
        tifffile string to pass to compression argument, defaults to "deflate" for minisblack
        and "jpeg" for RGB type images
    """

    x_size: int | None = None
    y_size: int | None = None
    tile_size: int = 1024
    pyr_levels: list[tuple[int, int]]
    n_pyr_levels: int
    PhysicalSizeY: int | float
    PhysicalSizeX: int | float
    subifds: int | None = None
    compression: str | None = "default"
    omexml: str
    crop_mask: np.ndarray | None = None
    crop_bbox: tuple[int, int, int, int] | None = None

    @staticmethod
    def _clip_bbox(
        crop_bbox: tuple[int, int, int, int] | None, image_shape: tuple[int, int]
    ) -> tuple[int, int, int, int] | None:
        """Clip a (x, y, width, height) bounding box to an image of (y, x) `image_shape`."""
        if crop_bbox is None:
            return None
        x, y, width, height = crop_bbox
        x, y = max(x, 0), max(y, 0)
        if x + width > image_shape[1]:
            width = image_shape[1] - x
        if y + height > image_shape[0]:
            height = image_shape[0] - y
        return x, y, width, height

    def _set_output_size(self, image_shape: tuple[int, int], transformer: TransformerLike | None = None) -> None:
        """Set the output size from the transformer, the crop mask or the (y, x) image shape, then the crop box."""
        if transformer:
            self.x_size, self.y_size = transformer.output_size
        elif self.crop_mask is not None:
            self.y_size, self.x_size = self.crop_mask.shape
        else:
            self.y_size, self.x_size = image_shape
        if self.crop_bbox is not None:
            _, _, self.x_size, self.y_size = self.crop_bbox

    def _set_physical_size(self, resolution: float, transformer: TransformerLike | None = None) -> None:
        """Set the pixel size from the transformer or the image resolution."""
        if transformer:
            self.PhysicalSizeX, self.PhysicalSizeY = transformer.output_spacing
        else:
            self.PhysicalSizeX = self.PhysicalSizeY = resolution

    def _set_pyramid(self, n_channels: int) -> None:
        """Set the pyramid levels of the output size, or a single level when there are no tiles."""
        if self.tile_size:
            self.pyr_levels, _ = get_pyramid_info(self.y_size, self.x_size, n_channels, self.tile_size)
        else:
            self.pyr_levels = [(self.y_size, self.x_size)]
        self.n_pyr_levels = len(self.pyr_levels)

    def _set_compression(self, compression: str | None, is_rgb: bool) -> None:
        """Set the compression, where "default" is "jpeg" for RGB images and "deflate" otherwise."""
        if compression == "default":
            self.compression = "jpeg" if is_rgb else "deflate"
        else:
            self.compression = compression

    def _set_omexml(
        self, image_name: str, channel_names: list[str], dtype: np.dtype | type, is_rgb: bool = False
    ) -> None:
        """Set the OME-XML of the output image."""
        self.omexml = prepare_ome_xml_str(
            self.y_size,
            self.x_size,
            len(channel_names),
            dtype,
            is_rgb,
            PhysicalSizeX=self.PhysicalSizeX,
            PhysicalSizeY=self.PhysicalSizeY,
            PhysicalSizeXUnit="µm",
            PhysicalSizeYUnit="µm",
            Name=image_name,
            Channel=None if is_rgb else {"Name": channel_names},
        )

    @staticmethod
    def _get_output_paths(name: str, output_dir: Path | str) -> tuple[str, Path, Path]:
        """Return the name without extension and the paths of the output and temporary files."""
        name = name.replace(".ome", "").replace(".tiff", "").replace(".tif", "")
        output_file_name = Path(output_dir) / f"{name}.ome.tiff"
        return name, output_file_name, output_file_name.parent / f"{name}.ome.tiff.tmp"

    @staticmethod
    def _finalize_output(tmp_output_file_name: Path, output_file_name: Path) -> Path:
        """Rename the temporary file to the output file once it is complete."""
        retry(lambda: tmp_output_file_name.rename(output_file_name), PermissionError)()
        logger.trace(f"Renamed tmp file to output file ({output_file_name})")
        return Path(output_file_name)


class MergeWriterMixin:
    """Channel selection, data type and channel names of the writers that merge several images into one OME-TIFF."""

    merge: MergeImages

    def _check_channel_ids(self, channel_ids: list[list[int] | None] | None) -> list[list[int]]:
        """Return the channel ids of each image, where None selects all of its channels."""
        if channel_ids is None or not channel_ids:
            channel_ids = [reader.channel_ids for reader in self.merge.readers]
        if len(channel_ids) != len(self.merge.readers):
            raise ValueError(
                f"The number of channel_ids does not match number of images. Expected {len(self.merge.readers)} but"
                f" got {len(channel_ids)}"
            )
        channel_ids_ret = []
        for reader_index, channel_ids_ in enumerate(channel_ids):
            if channel_ids_ is None:
                channel_ids_ = list(range(self.merge.readers[reader_index].n_channels))
            if len(channel_ids_) == 0:
                raise ValueError("Channel ids cannot be empty")
            if max(channel_ids_) > self.merge.readers[reader_index].n_channels - 1:
                raise ValueError("Channel ids cannot be larger than the number of channels in the image")
            channel_ids_ret.append(channel_ids_)
        return channel_ids_ret

    def _get_merge_dtype(self, as_uint8: bool | None = False) -> np.dtype:
        """Return the data type of the merged image: uint8 with `as_uint8`, otherwise the widest of the images.

        If one image is np.uint8 and another np.uint16, the image at np.uint8 will be cast to np.uint16.
        """
        if as_uint8:
            return np.dtype(np.uint8)
        dtype_max_size = [
            (np.finfo(r.dtype).max if np.issubdtype(r.dtype, np.floating) else np.iinfo(r.dtype).max)
            for r in self.merge.readers
        ]
        return np.dtype(self.merge.readers[int(np.argmax(dtype_max_size))].dtype)

    def _get_channel_names(self, reader_names: list[str]) -> list[list[str]]:
        """Return the channel names of each image as '<channel> - <image>'."""
        return [
            [f"{channel_name} - {reader_name}" for channel_name in channel_names]
            for reader_name, channel_names in zip(reader_names, self.merge.channel_names)
        ]
