# image2image-io

[![License](https://img.shields.io/pypi/l/image2image-io.svg?color=green)](https://github.com/vandeplaslab/image2image-io/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/image2image-io.svg?color=green)](https://pypi.org/project/image2image-io)
[![Python Version](https://img.shields.io/pypi/pyversions/image2image-io.svg?color=green)](https://python.org)
[![CI](https://github.com/vandeplaslab/image2image-io/actions/workflows/ci.yml/badge.svg)](https://github.com/vandeplaslab/image2image-io/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/vandeplaslab/image2image-io/branch/main/graph/badge.svg)](https://codecov.io/gh/vandeplaslab/image2image-io)

## Overview

This library provides reader/writer interface to several popular image formats. The main goal is to give a unified
interface to access the image data (e.g. for specific channel or pyramid level).

## Getting started

Currently supported formats:
- Standard image formats (.png, .jpg, .jpeg)
- TIFF (.tif, .tiff, .ome.tiff, .scn, .svs, .ndpi, .qptiff, .qptiff.raw, .qptiff.intermediate)
- OME-Zarr (.ome.zarr, .zarr)
- CZI (.czi)
- Bruker (.tsf, .tdf, .d)
- ImzML (.imzML, .ibd)
- HDF5 (.h5, .hdf5) - specific schema required
- Numpy (.npy, .npz) - expects 2D or 3D numpy array
- GeoJSON (.geojson) - expects a dictionary with 'type' and 'features' keys (e.g. from QuPath or GeoPandas)
- Points (.csv, .txt, .parquet) - specific schema required

### GeoJSON coordinates in napari

`ShapesReader` preserves source coordinates for masks, tables, and exports. Its `to_shapes_kwargs()` and
`to_points_kwargs()` methods subtract 0.5 from both axes for recognized QuPath GeoJSON, before napari applies scale
and affine transforms. This aligns QuPath's pixel-corner origin with napari's pixel-center origin.

The default `coordinate_convention="auto"` recognizes files only when every feature has `properties.objectType` or
legacy `properties.object_type` set to `annotation`, `detection`, `cell`, or `tile`. Classification alone, empty collections,
and mixed marked/unmarked collections retain their original coordinates. Detection assumes native pixel coordinates.

```python
from image2image_io.readers import ShapesReader

reader = ShapesReader("annotations.geojson")  # automatic QuPath detection
reader.coordinate_convention = "corner"  # force correction for other pixel-corner files
reader.coordinate_convention = "center"  # preserve already converted or physical coordinates
```

The convention can also be passed to the constructor. Readers created with `ShapesReader.create()` default to `"center"`
for shapes drawn in napari. `read_geojson()`, `parse_data()`, and `to_shapes()` retain source coordinates; use the kwargs
methods for napari display. Writing source GeoJSON requires no additional half-pixel offset.

### Reading and writing images

If you want to open an image, you can use the `get_simple_reader` function. This function will automatically detect the
image format and return the appropriate reader.

```python
from image2image_io.readers import get_simple_reader

# Path to your image
path_to_image = "path/to/image.ome.tiff"

# Get instance of the reader.
reader = get_simple_reader(
    path_to_image, 
    init_pyramid=True  # initialize the pyramid upon loading the image
)

# Retrieve the pyramid stack. In this case 'pyramid' is a list of numpy or dask arrays.
pyramid = reader.pyramid

# Retrieve the first channel of the first pyramid level
channel_first = reader.get_channel(0, 0)  # channel_id, pyramid_level

# Retrieve the first channel of the last pyramid level
channel_last = reader.get_channel(0, -1)  # channel_id, pyramid_level

# Writing to file is relatively easy
reader.to_ome_tiff(
    'path/to/output.ome.tiff',
    as_uint8=True,  # will convert the data to uint8
    tile_size=1024,  # tile size for the output image
    channel_ids=[0, 2],  # channel ids - specify which channels to write
    channel_names=['Channel 1', 'Channel 3'],  # channel names - specify the names of the channels
)
```

Writing a numpy array to an OME-TIFF file is also possible:
    
```python
import numpy as np
from image2image_io.writers import write_ome_tiff_from_array

# Create a numpy array
array = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)  # RGB image  

# Write the numpy array to an OME-TIFF file
write_ome_tiff_from_array(
    "path/to/output.ome.tiff",
    None,
    array,
    tile_size=1024,  # tile size for the output image
    channel_names=["R", "G", "B"],  # for RGB images, this might now have any effect
    resolution=0.5,  # resolution of the image in microns
)
```

Images too large to hold a full channel in memory (e.g. a zarr or dask array of shape (C, Y, X)) can be written tile by
tile, which keeps memory use bounded by a few tiles. The output has the same structure as `write_ome_tiff_from_array`:

```python
import zarr
from image2image_io.writers import write_ome_tiff_from_tiles

array = zarr.open_array("path/to/large.zarr", mode="r")  # e.g. (200, 80000, 60000) float32
write_ome_tiff_from_tiles(
    "path/to/output.ome.tiff",
    array,
    resolution=0.5,  # resolution of the image in microns
    channel_names=[f"C{i}" for i in range(array.shape[0])],
    tile_size=1024,
)
```

Writing and reading OME-Zarr stores is supported through the same reader interface:

OME-Zarr stores written by this package use the Zarr format 3. Existing Zarr format 2 stores remain readable when supported by the Zarr 3 runtime.

```python
from image2image_io.readers import get_simple_reader
from image2image_io.writers import write_ome_zarr_from_array

write_ome_zarr_from_array(
    "path/to/output.ome.zarr",
    None,
    array,
    channel_names=["C0", "C1", "C2"],
    resolution=0.5,
)

reader = get_simple_reader("path/to/output.ome.zarr")
channel_first = reader.get_channel(0, 0)
```

Merging multiple images is alsy fairly easy to do:

```python
from image2image_io.writers import merge_images

# Paths to the images
paths = ["path/to/image1.ome.tiff", "path/to/image2.ome.tiff"]

# Merge the images
merge_images(
    "output.ome.tiff",  # filename
    paths,  # list of paths to the images
    output_dir="path/to/output/dir",  # output directory for the final image
    tile_size=1024,  # tile size for the output image
    metadata={  # metadata for the output image - this specifies which channels to use in the export
        "path/to/image1.ome.tiff": {
            0: {
                "name": "image-1",
                "channel_ids": [0, 2],
                "channel_names": ["Channel 1", "Channel 3"],
                }
        },
        "path/to/image2.ome.tiff": {
            0: {
                "name": "image-2",
                "channel_ids": [0, 1],
                "channel_names": ["Channel 1", "Channel 2"],
                }
        }
    }
)
```

## Command-line interface

A command-line interface (CLI) is provided to perform common tasks without writing code. You can access the CLI using the
`image2image-io` command after installing the package.

```bash
❯ i2io --help
Usage: i2io [OPTIONS] COMMAND [ARGS]...

  Convert, merge, and manipulate image files.

Options:
  --dev          Flat to indicate that CLI should run in development mode and catch all errors.
  --no_color     Flag to enable colored while doing tasks.
  --version      Show the version and exit.
  -v, --verbose  Verbose output. This is additive flag so `-vvv` will print `INFO` messages and -vvvv will print
                 `DEBUG` information.
  -q, --quiet    Minimal output
  --debug        Maximum output
  -h, --help     Show this message and exit.

OME:
  convert  Convert images to pyramidal OME-TIFF or OME-Zarr.
  filter   Keep selected microscopy channels and optionally rename them.
  merge    Export images.

CZI:
  cziinfo   Print information about the CZI file.
  czi2tiff  Convert CZI to OME-TIFF.

Utility:
  thumbnail  Create a thumbnail for image(s).
  transform  Transform command.
```

For instance, the `i2io convert` command let's you convert between a few file formats (e.g. CZI to OME-TIFF) or create
a different representation of the image, for instance with different tiling or data type.

Use `i2io filter` to reduce the channels in 2D microscopy images. Channel IDs are zero-based;
comma-separated IDs and inclusive ranges are written in the supplied order:

```bash
i2io filter -i sample.ome.tiff -o output --channel_ids "0,2,4-6"
i2io filter -i sample.ome.tiff -o output --channel_ids "0,2" \
  --channel_names DAPI --channel_names CD3
i2io filter -i "images/*.ome.tiff" -o output --channel_file channels.csv --fmt ome-zarr
```

Repeat `-i/--image` (or `-p/--path`) for multiple images. The same selection is applied to every
image and CZI scene. Supply either `--channel_ids`, optionally with one `--channel_names` per
selected ID, or `--channel_file`. CSV, TSV, and comma- or tab-delimited TXT tables must have
exactly one data row per input channel. Row position identifies the channel. The required
`include` column accepts case-insensitive `true`/`false` or `1`/`0`. An optional `channel_names`
column renames included channels and must have a nonempty name for each included row:

```csv
include,channel_names
true,DAPI
false,
true,CD3
```

Outputs are named `sample_filtered.ome.tiff` by default or `sample_filtered.ome.zarr` with
`--fmt ome-zarr`. CZI scene names include `_scene=00`, etc., before `_filtered`. Existing
outputs are skipped unless `-W/--overwrite` is supplied. The entire batch is validated before
writing, including channel counts and output name collisions.

Input dtype and pixel values are preserved by default and with `-U/--no_as_uint8/--no_uint8`.
Use `-u/--as_uint8/--uint8` to scale each retained channel to uint8. Use `--tile_size` to control
pyramid tiling. This command supports separate 2D channels; packed RGB, Z stacks, and time
series are rejected. TIFF inputs use the existing default series selection (the largest series
for most formats).

## Contributing

Contributions are always welcome. Please feel free to submit PRs with new features, bug fixes, or documentation improvements.

```bash
git clone https://github.com/vandeplaslab/image2image-io.git

pip install -e .[dev]
```
