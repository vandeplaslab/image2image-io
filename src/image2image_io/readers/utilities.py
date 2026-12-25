"""Tiff file utilities."""

from __future__ import annotations

import typing as ty
from pathlib import Path

import dask.array as da
import numpy as np
import SimpleITK as sitk
import zarr
from koyo.timer import MeasureTimer
from loguru import logger
from tifffile import TiffFile, imread, xml2dict

from image2image_io._zarr import Array, Group, WholeValueStore, ensure_zarr_store
from image2image_io.utils.utilities import grayscale, guess_rgb

logger = logger.bind(src="Tiff")


def _open_tifffile_zarr(image_filepath: str | Path, series_index: int) -> Array[ty.Any] | Group:
    """Open a tifffile Zarr store through the Zarr 3 API."""
    store = ty.cast(ty.Any, imread(image_filepath, aszarr=True, series=series_index))
    return zarr.open(WholeValueStore(ensure_zarr_store(store)), mode="r")


def tifffile_to_dask(im_fp: str | Path, largest_series: int) -> list[da.Array]:
    """Convert a tifffile to a dask array."""
    with MeasureTimer() as timer:
        imdata = _open_tifffile_zarr(im_fp, largest_series)
    logger.trace(f"Loaded OME-TIFF data in {timer()}")
    return tifffile_zarr_to_dask(imdata)


def tifffile_zarr_to_dask(imdata: Array[ty.Any] | Group) -> list[da.Array]:
    """Convert a tifffile Zarr array or group (from `_open_tifffile_zarr`) to a list of dask arrays, one per level."""
    with MeasureTimer() as timer:
        if isinstance(imdata, Group):
            # zarr does not guarantee key order, so sort levels numerically (0 = full resolution)
            arrays = [da.from_zarr(imdata[z]) for z in sorted(imdata.array_keys(), key=int)]  # type: ignore[no-untyped-call]
        else:
            arrays = [da.from_zarr(imdata)]  # type: ignore[no-untyped-call]
    logger.trace(f"Converted OME-TIFF data to dask in {timer()}")
    return arrays


def get_largest_pyramid_series_tiff(image_filepath: str | Path) -> int:
    """Determine the largest series for .scn files by examining metadata.

    For other multi-series files, find the one with the most pixels.

    Parameters
    ----------
    image_filepath: str
        path to the image file

    Returns
    -------
    largest_series:int
        index of the largest series in the image data
    """
    fp_ext = Path(image_filepath).suffix.lower()
    tf_im = TiffFile(image_filepath)
    if fp_ext == ".scn":
        assert tf_im.scn_metadata is not None, "Missing SCN metadata"
        scn_meta: ty.Any = xml2dict(tf_im.scn_metadata)
        image_meta = scn_meta.get("scn").get("collection").get("image")
        largest_series = np.argmax(
            [im.get("scanSettings").get("objectiveSettings").get("objective") for im in image_meta]
        )
    else:
        largest_series = np.argmax([np.prod(np.asarray(series.shape), dtype=np.int64) for series in tf_im.series])
    tf_im.close()
    tf_im.filehandle.close()
    del tf_im
    return int(largest_series)


def tifffile_zarr_backend(
    image_filepath: str | Path, largest_series: int, preprocessing: ty.Any, force_rgb: bool | None = None
) -> sitk.Image:
    """
    Read image with tifffile and use zarr to read data into memory.

    Parameters
    ----------
    image_filepath: str
        path to the image file
    largest_series: int
        index of the largest series in the image
    preprocessing:
        whether to do some read-time pre-processing
        - greyscale conversion (at the tile level)
        - read individual or range of channels (at the tile level)
    force_rgb: bool
        whether to force the image to be read as rgb

    Returns
    -------
    image: sitk.Image
        image ready for another registration pre-processing

    """
    zarr_store = _open_tifffile_zarr(image_filepath, largest_series)
    zarr_im = zarr_get_base_pyr_layer(zarr_store)
    return read_preprocess_array(zarr_im, preprocessing=preprocessing, force_rgb=force_rgb)


def tifffile_dask_backend(
    image_filepath: str | Path, largest_series: int, preprocessing: ty.Any, force_rgb: bool | None = None
) -> sitk.Image:
    """
    Read image with tifffile and use dask to read data into memory.

    Parameters
    ----------
    image_filepath: str
        path to the image file
    largest_series: int
        index of the largest series in the image
    preprocessing:
        whether to do some read-time pre-processing
        - greyscale conversion (at the tile level)
        - read individual or range of channels (at the tile level)
    force_rgb: bool
        whether to force the image to be read as rgb

    Returns
    -------
    image: sitk.Image
        image ready for other registration pre-processing

    """
    zarr_store = _open_tifffile_zarr(image_filepath, largest_series)
    dask_im = da.squeeze(da.from_zarr(zarr_get_base_pyr_layer(zarr_store)))  # type: ignore[no-untyped-call]
    return read_preprocess_array(dask_im, preprocessing=preprocessing, force_rgb=force_rgb)


def zarr_get_base_pyr_layer(zarr_store: ty.Any) -> Array[ty.Any]:
    """
    Find the base pyramid layer of a zarr store.

    Parameters
    ----------
    zarr_store
        zarr store

    Returns
    -------
    zarr_im: zarr.core.Array
        zarr array of base layer
    """
    if isinstance(zarr_store, Group):
        zarr_im = ty.cast(Array[ty.Any], zarr_store[str(0)])
    elif isinstance(zarr_store, Array):
        zarr_im = zarr_store
    else:
        raise ValueError("Could not find base pyramid layer.")
    return zarr_im


def read_preprocess_array(array: ty.Any, preprocessing: ty.Any, force_rgb: bool | None = None) -> sitk.Image:
    """Read np.array, zarr.Array, or dask.array image into memory with preprocessing for registration."""
    is_interleaved = guess_rgb(array.shape)
    is_rgb = force_rgb or is_interleaved

    if is_rgb:
        if preprocessing:
            image_out = sitk.GetImageFromArray(np.asarray(grayscale(array, is_interleaved=is_interleaved)))
        else:
            rgb_array = np.asarray(array)
            if not is_interleaved:
                rgb_array = np.rollaxis(rgb_array, 0, 3)
            image_out = sitk.GetImageFromArray(rgb_array, isVector=True)

    elif len(array.shape) == 2:
        image_out = sitk.GetImageFromArray(np.asarray(array))

    else:
        if preprocessing and preprocessing.ch_indices and len(array.shape) > 2:
            chs = list(preprocessing.ch_indices)
            array = array[chs, :, :]

        image_out = sitk.GetImageFromArray(np.squeeze(np.asarray(array)))

    return image_out


def get_tifffile_info(
    image_filepath: str | Path, series_index: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.dtype, int]:
    """Get tiff file information."""
    if series_index is None:
        series_index = get_largest_pyramid_series_tiff(image_filepath)
    zarr_im = _open_tifffile_zarr(image_filepath, series_index)
    zarr_im = zarr_get_base_pyr_layer(zarr_im)
    image_shape = image_shape_ = np.squeeze(zarr_im.shape)
    if len(image_shape_) == 2:
        image_shape_ = np.concatenate([[1], image_shape_])
    return image_shape, image_shape_, zarr_im.dtype, series_index


def tf_zarr_read_single_ch(image_filepath, channel_idx, is_rgb, is_rgb_interleaved=True):
    """
    Reads a single channel using zarr or dask in combination with tifffile.

    Parameters
    ----------
    image_filepath:str
        file path to image
    channel_idx:int
        index of the channel to be read
    is_rgb:bool
        whether image is rgb interleaved
    is_rgb_interleaved:bool
        whether image is rgb interleaved

    Returns
    -------
    im:np.ndarray
        image as a np.ndarray
    """
    largest_series = get_largest_pyramid_series_tiff(image_filepath)
    zarr_im = _open_tifffile_zarr(image_filepath, largest_series)
    zarr_im = zarr_get_base_pyr_layer(zarr_im)
    try:
        im = da.squeeze(da.from_zarr(zarr_im))  # type: ignore[no-untyped-call]
        if is_rgb and is_rgb_interleaved:
            im = im[:, :, channel_idx].compute()
        elif len(im.shape) > 2:
            im = im[channel_idx, :, :].compute()
        else:
            im = im.compute()

    except ValueError:
        # zarr arrays have no `compute`: indexing them already returns numpy data
        if is_rgb is True and is_rgb_interleaved:
            im = zarr_im[:, :, channel_idx]
        elif len(zarr_im.shape) > 2:
            im = zarr_im[channel_idx, :, :]
        else:
            im = zarr_im[:]
    return im


def yield_tiles(z, tile_size, is_rgb):
    """Return tiles."""
    for y in range(0, z.shape[0], tile_size):
        for x in range(0, z.shape[1], tile_size):
            if is_rgb:
                yield z[y : y + tile_size, x : x + tile_size, :].compute()


def compute_sub_res(zarray: da.Array, ds_factor: int, tile_size: int, is_rgb: bool, im_dtype: ty.Any) -> da.Array:
    """Compute sub-resolution image."""
    if is_rgb:
        resampling_axis = {0: 2**ds_factor, 1: 2**ds_factor, 2: 1}
        tiling = (tile_size, tile_size, 3)
    else:
        resampling_axis = {0: 1, 1: 2**ds_factor, 2: 2**ds_factor}
        tiling = (1, tile_size, tile_size)

    resampled_zarray_subres = da.coarsen(np.mean, zarray, resampling_axis, trim_excess=True)
    resampled_zarray_subres = resampled_zarray_subres.astype(im_dtype)
    return ty.cast(da.Array, resampled_zarray_subres.rechunk(tiling))


def prepare_ome_xml_str(
    y_size: int, x_size: int, n_ch: int, im_dtype: np.dtype[ty.Any], is_rgb: bool, **ome_metadata: ty.Any
) -> bytes:
    """Prepare OME-XML metadata."""
    from tifffile import OmeXml

    omexml = OmeXml()
    if is_rgb:
        stored_shape = (1, 1, 1, y_size, x_size, n_ch)
        im_shape = (y_size, x_size, n_ch)
    else:
        stored_shape = (n_ch, 1, 1, y_size, x_size, 1)
        im_shape = (n_ch, y_size, x_size)

    omexml.addimage(
        dtype=im_dtype,
        shape=im_shape,
        # specify how the image is stored in the TIFF file
        storedshape=stored_shape,
        **ome_metadata,
    )

    return omexml.tostring().encode("utf8")
