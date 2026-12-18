"""Whole-slide image reader backed by the optional `fastslide` library.

fastslide (https://github.com/NKI-AI/fastslide) decodes tiles in C++ with the GIL released, which makes region reads of
JPEG-compressed brightfield slides (e.g. Aperio .svs) several times faster than tifffile. It also reads formats that
the other readers do not support (e.g. .mrxs, .vsi, .bif, .isyntax).

Only the first focal plane and time point (z=0, t=0) are read.
"""

from __future__ import annotations

import typing as ty
import warnings
from importlib.util import find_spec

import dask.array as da
import numpy as np
from koyo.typing import PathLike

from image2image_io.config import CONFIG
from image2image_io.readers._base_reader import BaseReader

if ty.TYPE_CHECKING:
    import fastslide

# dask chunk size (pixels); 1024 gave the best mix of crop latency and full-level read time in benchmarks
CHUNK_SIZE = 1024


def is_fastslide_available() -> bool:
    """Return whether the optional `fastslide` dependency is installed."""
    return find_spec("fastslide") is not None


def open_fastslide(path: PathLike) -> fastslide.FastSlide:
    """Open a slide with fastslide, raising a helpful error if it is not installed."""
    try:
        import fastslide
    except ImportError as exc:
        raise ImportError(
            "Reading this file requires the optional 'fastslide' dependency. "
            "Install it with `pip install image2image-io[fastslide]`."
        ) from exc
    return fastslide.FastSlide.from_file_path(str(path))


class FastSlideLevel:
    """Read-only array view of one pyramid level that decodes only the requested window.

    Layout follows the other readers: RGB is (Y, X, 3), multichannel is (C, Y, X) and single channel is (Y, X).
    Intended to be wrapped with `dask.array.from_array`, which only passes slices.
    """

    def __init__(self, slide: fastslide.FastSlide, level: int, scene_index: int | None = None):
        import fastslide

        # a scene view does not keep its parent slide alive, so hold on to the parent
        self._slide = slide
        self._source = slide if scene_index is None else slide.images[scene_index]
        self.level = level
        width, height = self._source.level_dimensions[level]
        probe = self._source.read_region((0, 0), level, (1, 1))
        self.is_rgb = probe.format in (fastslide.ImageFormat.RGB, fastslide.ImageFormat.RGBA)
        n_channels = self._source.num_channels
        if self.is_rgb:
            self.shape: tuple[int, ...] = (height, width, 3)
        elif n_channels > 1:
            self.shape = (n_channels, height, width)
        else:
            self.shape = (height, width)
        self.ndim = len(self.shape)
        self.dtype = np.dtype(slide.dtype)

    def __getitem__(self, key: tuple[slice, ...]) -> np.ndarray:
        """Read the region selected by `key` (a tuple of slices)."""
        key = key + (slice(None),) * (self.ndim - len(key))
        if self.is_rgb:
            y_slice, x_slice, c_slice = key
        elif self.ndim == 3:
            c_slice, y_slice, x_slice = key
        else:
            (y_slice, x_slice), c_slice = key, slice(None)
        height, width = self.shape[:2] if self.is_rgb else self.shape[-2:]
        y0, y1, _ = y_slice.indices(height)
        x0, x1, _ = x_slice.indices(width)
        image = self._source.read_region((x0, y0), self.level, (x1 - x0, y1 - y0))
        if self.is_rgb:
            array = image.to_interleaved().numpy()[..., :3]
            return np.asarray(array[..., c_slice])
        if self.ndim == 3:
            return np.asarray(image.to_separate().numpy()[c_slice])
        return np.asarray(image.numpy()).reshape(y1 - y0, x1 - x0)


class FastSlideImageReader(BaseReader):
    """Whole-slide image reader using fastslide."""

    reader = "fastslide"

    def __init__(
        self,
        path: PathLike,
        key: str | None = None,
        scene_index: int | None = None,
        init_pyramid: bool | None = None,
        auto_pyramid: bool | None = None,
    ):
        super().__init__(
            path,
            key,
            reader_kws={"scene_index": scene_index} if scene_index is not None else None,
            auto_pyramid=auto_pyramid,
        )
        self.fh = open_fastslide(self.path)
        self._scene_index = scene_index
        source = self.fh if scene_index is None else self.fh.images[scene_index]

        level0 = FastSlideLevel(self.fh, 0, scene_index)
        self._is_rgb = level0.is_rgb
        self.shape = level0.shape
        self._array_dtype = level0.dtype
        self.resolution = self._get_resolution(source.mpp)
        self._channel_names = self._get_channel_names(source.channel_metadata)
        CONFIG.trace(
            f"{path}: RGB={self.is_rgb}; dims={self.shape}; px={self.resolution:.3f}; n_ch={len(self._channel_names)}"
        )
        init_pyramid = init_pyramid if init_pyramid is not None else CONFIG.init_pyramid
        if init_pyramid:
            self._pyramid = self.pyramid

    @staticmethod
    def get_n_scenes(path: PathLike) -> int:
        """Return number of scenes (images) in the slide."""
        slide = open_fastslide(path)
        try:
            return int(slide.num_images)
        finally:
            slide.close()

    @staticmethod
    def _get_resolution(mpp: tuple[float, float]) -> float:
        if mpp and mpp[0] > 0:
            return float(mpp[0])
        warnings.warn("Unable to parse pixel resolution information from file defaulting to 1", stacklevel=3)
        return 1.0

    def _get_channel_names(self, channel_metadata: list[dict]) -> list[str]:
        if self.is_rgb:
            return ["R", "G", "B"] if CONFIG.split_rgb else ["RGB"]
        names = [str(meta.get("name") or "") for meta in channel_metadata]
        if len(names) != self.n_channels or not all(names):
            names = [f"C{str(index + 1).zfill(2)}" for index in range(self.n_channels)]
        return names

    @property
    def n_channels(self) -> int:
        """Return number of channels."""
        _, n_channels = self.get_channel_axis_and_n_channels()
        return n_channels

    def get_channel_axis_and_n_channels(self, shape: tuple[int, ...] | None = None) -> tuple[int | None, int]:
        """Return channel axis and number of channels."""
        shape = shape if shape is not None else self.shape
        if len(shape) == 3:
            return (2, shape[2]) if self.is_rgb else (0, shape[0])
        return None, 1

    def get_dask_pyr(self) -> list[da.Array]:
        """Get dask representation of the pyramid; tiles are decoded only when a chunk is computed.

        The pyramid uses its own slide handle, so it stays readable after this reader is closed.
        """
        slide = open_fastslide(self.path)
        source = slide if self._scene_index is None else slide.images[self._scene_index]
        pyramid = []
        for level in range(source.level_count):
            array = FastSlideLevel(slide, level, self._scene_index)
            if array.is_rgb:
                chunks: tuple[int, ...] = (CHUNK_SIZE, CHUNK_SIZE, 3)
            elif array.ndim == 3:
                # fastslide decodes every channel on each read, so keep all channels in one chunk
                chunks = (array.shape[0], CHUNK_SIZE, CHUNK_SIZE)
            else:
                chunks = (CHUNK_SIZE, CHUNK_SIZE)
            pyramid.append(
                da.from_array(array, chunks=chunks, lock=False, asarray=False, fancy=False)  # type: ignore[no-untyped-call]
            )
        return pyramid
