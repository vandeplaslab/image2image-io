"""OME-TIFF writer for MergeRegImage class."""

from __future__ import annotations

import typing as ty
from pathlib import Path

import cv2
import numpy as np
import SimpleITK as sitk
from koyo.timer import MeasureTimer
from loguru import logger
from tifffile import TiffWriter
from tqdm import tqdm

from image2image_io.constants import SITK_TO_NP_DTYPE
from image2image_io.models.merge import MergeImages
from image2image_io.readers import BaseReader
from image2image_io.utils.utilities import format_merge_channel_names
from image2image_io.writers._mixins import MergeWriterMixin, OmeTiffLayoutMixin


class Transformer(ty.Protocol):
    """Transformer protocol to transform image."""

    output_size: tuple[int, int]
    output_spacing: tuple[float, float]

    def __call__(self, image: sitk.Image) -> sitk.Image:
        """Transform image."""
        ...


class MergeOmeTiffWriter(OmeTiffLayoutMixin, MergeWriterMixin):
    """Class for writing multiple images into a single OME-TIFF, one whole plane at a time.

    Each channel is read (and transformed) as a whole plane. `MergeOmeTiffTileWriter` streams tiles instead, which
    needs far less memory, but cannot apply transformers that work on whole planes.

    See `OmeTiffLayoutMixin` for the attributes describing the output.
    """

    compression: str | None = "deflate"

    def __init__(
        self,
        merge: MergeImages,
        transformers: list[Transformer | None] | None = None,
        crop_mask: np.ndarray | None = None,
        crop_bbox: tuple[int, int, int, int] | None = None,
    ):
        """
        Class for writing multiple images with and without transforms to a single OME-TIFF.

        Parameters
        ----------
        merge: MergeImages
            MergeRegImage to be transformed
        transformers: List of RegTransformSeq or None
            Registration transformation sequences for each wsireg image to be merged
        crop_mask : np.ndarray or None
            Crop mask to apply to images before writing.
        crop_bbox : tuple of ints or None
            Bounding box to crop images to before writing. Values should be x, y, width, height.
        """
        self.merge = merge
        self.transformers = transformers
        self.crop_mask = crop_mask
        self.crop_bbox = crop_bbox
        if self.crop_mask is not None and self.crop_bbox is not None:
            raise ValueError("Cannot supply both crop_mask and crop_bbox")

    def _check_transforms_and_readers(self) -> None:
        """Make sure incoming data is kosher in dimensions."""
        transformations = self.transformers
        if transformations is None:
            transformations = [None for _ in range(len(self.merge.readers))]
        if len(transformations) != len(self.merge.readers):
            raise ValueError("The number of transforms does not match number of images")

    def _check_transforms_sizes_and_resolutions(self) -> None:
        """Check that all transforms as currently loaded output to the same size/resolution."""
        out_size = []
        out_spacing = []
        registered_transforms = self.transformers
        if registered_transforms is None:
            registered_transforms = [None for _ in range(len(self.merge.readers))]
        for reader, transform in zip(self.merge.readers, registered_transforms):
            if transform:
                out_size.append(transform.output_size)
                out_spacing.append(transform.output_spacing)
            else:
                out_size.append(reader.image_shape)
                out_spacing.append((reader.resolution, reader.resolution))

        if not all(out_spacing):
            raise ValueError("All transforms output spacings and untransformed image spacings must match")
        if not all(out_size):
            raise ValueError("All transforms output sizes and untransformed image sizes must match")

    def _prepare_image_info(
        self,
        reader: BaseReader,
        image_name: str,
        dtype: np.dtype,
        channel_names: list[list[str]],
        channel_ids: list[list[int]] | None = None,
        transformer: Transformer | None = None,
        write_pyramid: bool = True,
        tile_size: int = 1024,
        compression: str = "default",
    ) -> None:
        """Prepare OME-XML and other data needed for saving."""
        # output_size is (x, y), image_shape is (y, x)
        image_shape = transformer.output_size[::-1] if transformer is not None else reader.image_shape
        self.crop_bbox = self._clip_bbox(self.crop_bbox, image_shape)
        self._set_output_size(reader.image_shape, transformer)

        self.tile_size = tile_size
        # protect against too large tile size
        while self.y_size / self.tile_size <= 1 or self.x_size / self.tile_size <= 1:
            self.tile_size = self.tile_size // 2
        self._set_pyramid(reader.n_channels)
        self._set_physical_size(reader.resolution, transformer)

        channel_names_ = format_merge_channel_names(channel_names, self.merge.n_channels, channel_ids)
        logger.trace(f"Exporting: {channel_names_} for {channel_ids}")
        self._set_omexml(image_name, channel_names_, dtype)
        self.subifds = self.n_pyr_levels - 1 if write_pyramid is True else None
        self._set_compression(compression, is_rgb=False)

    def _get_merge_sitk_dtype(self, dtype: np.dtype) -> int:
        """Return the SimpleITK pixel type of a numpy data type."""
        merge_dtype_sitk = 0
        for k, v in SITK_TO_NP_DTYPE.items():
            if k < 12 and v == dtype:
                merge_dtype_sitk = k
        return merge_dtype_sitk

    def merge_write_image_by_plane(
        self,
        name: str,
        reader_names: list[str],
        output_dir: Path | str = "",
        write_pyramid: bool = True,
        tile_size: int = 1024,
        compression: str = "default",
        as_uint8: bool | None = False,
        channel_ids: list[list[int | tuple[int, ...]] | None] | None = None,
    ) -> Path:
        """Write merged OME-TIFF image plane-by-plane to disk.

         RGB images will be de-interleaved with RGB channels written as separate planes.

        Parameters
        ----------
        name: str
             Name to be written WITHOUT the extension, for example, if image_name = "cool_image" the file
             would be "cool_image.ome.tiff"
        reader_names: list of str
            Names added before each channel of a given image to distinguish it.
        output_dir: Path or str
             Directory where the image will be saved
        write_pyramid: bool
             Whether to write the OME-TIFF with sub-resolutions or not
        tile_size: int
             What size to write OME-TIFF tiles to disk
        compression: str
             tifffile string to pass to compression argument, defaults to "deflate" for minisblack
             and "jpeg" for RGB type images
        as_uint8: bool
            Whether to save the image in the 0-255 intensity range, substantially reducing file size at the cost of some
            intensity information.
        channel_ids: list of list
            Channel indices to write to OME-TIFF, if None, all channels are written

        Returns
        -------
         output_file_name: str
             File path to the written OME-TIFF
        """
        merge_dtype_np = self._get_merge_dtype(as_uint8=as_uint8)
        merge_dtype_sitk = self._get_merge_sitk_dtype(merge_dtype_np)

        channel_ids_fixed: list[list[int]] = self._check_channel_ids(channel_ids)
        self._check_transforms_and_readers()
        channel_names = self._get_channel_names(reader_names)
        self._check_transforms_sizes_and_resolutions()
        assert isinstance(channel_ids_fixed, list), "channel_ids must be a list of lists"

        # make sure user did not provide filename with OME-TIFF
        name, output_file_name, tmp_output_file_name = self._get_output_paths(name, output_dir)
        logger.info(f"Saving to '{output_file_name}'")
        transformer = self.transformers[0] if self.transformers else None
        self._prepare_image_info(
            self.merge.readers[0],
            name,
            merge_dtype_np,
            channel_names,
            channel_ids=channel_ids_fixed,
            transformer=transformer,
            write_pyramid=write_pyramid,
            tile_size=tile_size,
            compression=compression,
        )

        if as_uint8:
            logger.trace("Writing image data in 0-255 range as uint8")
        logger.info(f"Writing channels: {channel_ids_fixed}")
        logger.info(f"Writing channel names: {channel_names}")

        options = {
            "tile": (tile_size, tile_size),
            "compression": self.compression,
            "photometric": "minisblack",
            "metadata": None,
        }
        logger.trace(f"TIFF options: {options}")
        logger.trace(f"Pyramid levels: {self.pyr_levels} ({self.n_pyr_levels})")

        ome_set = False
        description = None
        with TiffWriter(tmp_output_file_name, bigtiff=True) as tif, MeasureTimer() as main_timer:
            for reader_index, reader in enumerate(tqdm(self.merge.readers, desc="Writing modality...")):
                channel_ids_ = channel_ids_fixed[reader_index]
                if channel_ids_ is None:
                    channel_ids_ = list(range(reader.n_channels))
                for channel_index in tqdm(
                    channel_ids_, leave=False, desc=f"Exporting images for '{reader_names[reader_index]}'"
                ):
                    channel_name = channel_names[reader_index][channel_index]
                    if channel_index not in channel_ids_:
                        logger.trace(f"Skipped channel: {channel_name} ({channel_index})")
                        continue

                    # retrieve channel data
                    # if channel_index is int, then it's simple, otherwise, let's get maximum intensity projection
                    if isinstance(channel_index, int):
                        image: sitk.Image = np.squeeze(reader.get_channel(channel_index))  # type: ignore[assignment]
                    else:
                        images: list[sitk.Image] = [np.squeeze(reader.get_channel(i)) for i in channel_index]
                        images = np.dstack(images)  # type: ignore[assignment]
                        image = np.max(images, axis=2)  # type: ignore[assignment]
                    image: sitk.Image = sitk.GetImageFromArray(image)  # type: ignore[no-redef]
                    image.SetSpacing((reader.resolution, reader.resolution))  # type: ignore[attr-defined]

                    # transform
                    if self.transformers and callable(self.transformers[reader_index]):
                        with MeasureTimer() as timer:
                            image = self.transformers[reader_index](image)  # type: ignore[assignment,arg-type,misc]
                        logger.trace(
                            f"Transformed image shape: {image.GetSize()[::-1]} in {timer()}",  # type: ignore[attr-defined]
                        )

                    # change dtype
                    if as_uint8:
                        image = sitk.RescaleIntensity(image, 0, 255)  # type: ignore[no-untyped-call]
                        image = sitk.Cast(image, sitk.sitkUInt8)  # type: ignore[no-untyped-call]
                    elif image.GetPixelIDValue() != merge_dtype_sitk:  # type: ignore[attr-defined]
                        image = sitk.Cast(image, merge_dtype_sitk)  # type: ignore[no-untyped-call]

                    # make sure we have numpy array
                    if isinstance(image, sitk.Image):
                        image = sitk.GetArrayFromImage(image)

                    # apply crop mask
                    if self.crop_mask is not None:
                        image = self.crop_mask * image
                    elif self.crop_bbox is not None:
                        x, y, width, height = self.crop_bbox
                        image = image[y : y + height, x : x + width]

                    # write OME-XML to the ImageDescription tag of the first page
                    if not ome_set:
                        description = self.omexml
                        ome_set = True

                    # write channel data
                    msg = (
                        f"Writing image for reader={reader_names[reader_index]} ({reader_index})"
                        f" channel={channel_name} ({channel_index})"
                    )
                    past_msg = msg.replace("Writing", "Wrote")
                    logger.trace(f"{msg} - {image.shape}...")
                    with MeasureTimer() as write_timer:
                        tif.write(image, subifds=self.subifds, description=description, **options)
                        logger.trace(f"{past_msg} pyramid index 0 in {write_timer()}")
                        if write_pyramid:
                            for pyramid_index in range(1, self.n_pyr_levels):
                                resize_shape = (self.pyr_levels[pyramid_index][0], self.pyr_levels[pyramid_index][1])
                                image = cv2.resize(image, resize_shape, cv2.INTER_LINEAR)
                                logger.trace(f"{msg} pyramid index {pyramid_index} - {image.shape}...")
                                tif.write(image, **options, subfiletype=1)
                                logger.trace(
                                    f"{past_msg} pyramid index {pyramid_index} in {write_timer(since_last=True)}"
                                )
        logger.trace(f"Exported OME-TIFF in {main_timer()}")
        # rename temporary file to final file
        return self._finalize_output(tmp_output_file_name, output_file_name)

    def write(
        self,
        name: str,
        reader_names: list[str],
        output_dir: Path,
        tile_size: int = 1024,
        as_uint8: bool = False,
        channel_ids: list[list[int] | None] | None = None,
    ) -> Path:
        """Write image."""
        return self.merge_write_image_by_plane(
            name, reader_names, output_dir, tile_size=tile_size, as_uint8=as_uint8, channel_ids=channel_ids
        )
