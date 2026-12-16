"""Module containing functions and classes to support user help guides, warnings,
and session messages
"""

import pathlib
from typing import Union
from pydantic import BaseModel
from dash import dcc, html


class DataImportTour(BaseModel):
    """
    Contains the steps used for the dash tour component for data import assistance in the `steps` attribute

    :return: None
    """
    steps: list = [{'selector': '[id="upload-image"]',
                    'content': "Option 1: Upload images or spatial datasets (.mcd, .tiff, .h5ad, etc.) using drag and drop. "
                               "Should be used only for datasets < 2GB, or if the app deployment is public/shared, "
                               "as the component creates a temporary copy of the file contents."},
                {'selector': '[id="read-filepath"]',
                'content': "Option 2: For large datasets (> 2GB) on local deployments, "
                           "copy and paste either a filepath or directory and "
                               "read files directly by selecting Import local. Does not duplicate any data."},
                {'selector': '[id="show-dataset-info"]',
                'content': 'View a list of imported datasets and regions of interest (ROIs).'
                           ' Multiple ROIs, files, and/or filetypes can be imported into the same session, '
                           'provided that the biomarker panel is identical across all ROIs.'},
                {'selector': '[id="data-collection"]',
                'content': 'Select an ROI from the dropdown menu to populate the image gallery'
                               ' and begin image analysis'},
                {'selector': '[id="annotation-canvas"]',
                    'content': 'Create a multiplexed image in the canvas by selecting channels/biomarkers\n'
                               ' from the Channel selection dropdown.\n'},
                   {'selector': '[id="rakaia-documentation"]',
                    'content': 'Visit the documentation for a full comprehensive user guide.'}]

class AlertMessage(BaseModel):
    """
    Contains hash containing a simple string alert message display in the `error warning modal in the `warnings` attribute

    :return: None
    """
    warnings: dict = {"invalid_path": "Invalid filepath or directory provided. Please verify the following: \n\n" \
                                        "- That the file path provided is a valid local file. \n" \
                                        "- That the directory provided exists and contains imaging files. \n"
                                        "- If running using Docker or a shared web version, " \
                                        "local file paths will not be available unless explicitly mounted.",
                      "multiple_filetypes": "Warning: Multiple different file types were detected on upload. " \
                                        "This may cause problems during analysis. For best performance, " \
                                        "it is recommended to analyze datasets all from the same file type extension " \
                                        "and ensure that all imported datasets share the same panel.\n\n",
                      "json_update_success": "Blend parameters successfully updated from JSON.",
                      "json_update_error": "Error: the blend parameters uploaded from JSON do not " \
                                        "match the current session panel/channel list. The update did not occur. \n"
                            "Note that different file types (mcd, tiff, etc.) can produce mismatching channel lists.",
                      "json_requires_roi": "Please select an ROI before importing blend parameters from JSON.",
                      "custom_metadata_error": "Could not import custom metadata. Ensure that: \n \n- the dataset " \
                                        "containing the images is uploaded first" \
                                        "\n - a column titled `Channel Label` contains the desired labels to use for"
                                               "session naming"
                                               "\n - the number of rows matches the number of " \
                                        "channels in the current dataset. \n",
                      "metadata_format_error": "Warning: the edited metadata appears to be incorrectly formatted. " \
                                    "Ensure that the number of " \
                                    "channels matches the provided channel labels.",
                      "invalid_annotation_shapes": "There are annotation shapes in the current layout. \n" \
                                "Switch to zoom or pan before removing the annotation shapes.",
                      "invalid_dimensions": "The dimensions of the mask do not agree with the current ROI.",
                      "quantification_missing": "In-app quantification requires the following inputs: \n\n"
                                                "- an ROI with a compatible mask that has been applied to the canvas. \n"
                                                "- at least one channel/biomarker selected for quantification. \n\n"
                                                "Please review the required inputs.",
                      "possible-disk-storage-error": "The imported data could not be read/cached. \n"
                                                     "Check that there is sufficient disk storage to conduct analysis"
                                                     " (typically 2x the size of the imported files), and that the "
                                                     "imported files share the same panel.",
                      "lazy-load-error": "Error when loading data from the imported file. Check that the dataset "
                                         "delimiter does not have any overlapping characters with any of the filenames, "
                                         "or ROI names.",
                      "invalid_query": "Error when generating/exporting ROI query. Ensure that: \n\n"
                                       "1. If querying a random subset, that images have been imported and "
                                       "the current canvas contains at least one marker. \n\n"
                                       "2. If querying from the quantification/UMAP tab: "
                                       "\n"
                                       "\t\n -quantification results are loaded"
                                       "\t\n -the corresponding images for quantified ROIs are loaded, and an image "
                                       "has been generated in the main canvas"
                                       "\t\n -ROI naming in the quantification sheet matches the ROI names in the session.\n\n"
                                       "3. If querying using image similarity, that similarity scores have been computed "
                                       "using a UMAP overlay. Scores can be computed from the UMAP options under "
                                       "the quantification tab.",
                      "no_channel_gallery": "Note: Channel tile gallery not rendered for spatial datasets, "
                                            "ROIs that can't load fully into memory, or when single marker lazy loading is enforced.",
                      "no_umap_gallery": "UMAP gallery not rendered. The UMAP gallery requires outputs "
                                         "from the steinbock snakemake pipeline v0.0.4 or greater. Ensure that: "
                                         "\n - pipeline outputs have been imported from a directory using the local filepath"
                                         "\n - UMAP pngs and CSV coordinates exist in the export -> umap sub-directory",
                      "libvips_missing": "Error: libvips was not found on your system, and is required to view WSIs. "
                                         "Please ensure that libvips is installed for your specific OS from: "
                                         "https://www.libvips.org/install.html",
                      "large-stitch-dim": "Warning: At least one of the stitch image dimensions (width and/or height) is large (>50000 pixels). "
                                        "Creating this stitch could cause performance lag and high memory usage."}


class ToolTips(BaseModel):
    """
    Contains hash containing a tool tip hover text `tooltips` attribute

    :return: None
    """
    tooltips: dict = {"delimiter": "Set a custom delimiter for the string representation of datasets. "
                                "Should be used if imported datasets contain filenames or identifiers with"
                                "string overlap with the current delimiter.",
                      "import-tour": "Click here to get a tour of the components required for dataset import.",
                      "local-dialog": "Browse the local file system using a dialog. "
                                      "IMPORTANT: may not be compatible with the specific OS.",
                      "delete-selection": "Remove the current data collection. (IMPORTANT): cannot be undone.",
                      "roi-refresh": "Refresh the current dataset selection and canvas figure. "
                                    "Can be used if the ROI loading or canvas has become corrupted/malformed.",
                      "channel-mod": "Select a channel in the current blend to \nchange colour, "
                                    "pixel intensity, or apply a filter. Click for more information.",
                      "annot-reimport": "Re-import the current ROI annotations into the quantification "
                                            "results. Annotations must be re-added each time the quantification "
                                            "results are re-generated, or if annotations were generated "
                                            "without quantification results.",
                      "quantify-channels": "Warning: the time required for quantification will grow linearly as "
                                           "both the number of channels, and number of mask objects increases. "
                                           "Improve performance by reducing the number of channels quantified.",
                      "mask-name-autofill": "Matching the mask name to the corresponding ROI name will link the "
                                            "quantification results to region annotations and ROI gating.",
                      "max-viewport": "Modify the maximum viewport width for the main canvas. Use smaller values "
                                      "if the canvas image spills over into the side tabs, or larger values to "
                                      "permit the canvas to fit a larger proportion of the screen. The default is "
                                      "set at 150.",
                      "set-blends": "Save the current canvas channels in a named blend. Blends can be quickly toggled"
                                    " to compare marker expression across the current ROI.",
                      "cluster-proj": "IMPORTANT: Using circles for overlay projection for >1000 mask objects will "
                                      "lead to slow performance.",
                      "image-similarity": "Search for images that are similar to the current ROI. Requires "
                                          "image similarity scores for quantified images using a UMAP overlay.",
                      "spatial-rad": "Set a custom spatial marker radius for spatial data sets. Should not be used "
                                     "for 10X Visium as the spot size is inferred from the data set.",
                      "spatial-mask": "Currently only compatible with 10X Visium spot-based assays.",
                      "quant-limit": "To maintain optimal performance, rakaia does not support in-app quantification "
                                      "for more than 1000 markers. Additionally, if quantifying using a spatial dataset,"
                                     " all markers to quantify need to be loaded into the current canvas.",
                      "umap_min_dist": "From 0 to 1. Smaller distances pack the UMAP points more tightly together, "
                                       "while larger values spread out clusters.",
                      "wsi-scaling-factor": dcc.Markdown("Set the resolution (μm/pixel) for WSIs relative to the canvas, computed as: \n\n"
                                            "canvas resolution (μm/pixel) * WSI resolution (μm/pixel). \n\nE.g. For 10x Xenium, "
                                            "Search `Xenium image scale factors` on the 10x website for scale factors by image level."),
                      "default-scaling": "Reset the lower bound to 0, and the upper bound to the 99th percentile",
                      "region-annotate-all": "By default, only the most recently drawn shape is annotated.",
                      "query-obj-min": "Define a minimum number of objects required per ROI when querying from the UMAP. "
                                       "ROIs without the minimum object number will not be displayed in the gallery.",
                      "download-region-statistics": "Download the region statistic table (CSV)",
                      "clust-h5ad": "If the current ROI is derived from an anndata or zarr store, "
                                    "add cluster projections from the `.obs` slot.",
                      "always-single-marker-load": "If toggled on, for every ROI, channels are loaded into memory only when added to the canvas. "
                                    "Disables the channel gallery and in-app quantification. Improves speed when single ROIs >2-3GB.",
                      "subset-umap": "Set the maximum number of UMAP points to render. Smaller values increase the UMAP"
                                     " speed, but also increase the chance of missing categories and/or mismatch in the true number of objects vs. ones that are visible. "
                                     "For best performance, it's recommended to render <~100,000 UMAP objects; if left blank, all quantified points are rendered.",
                      "wsi-transform": "Select an affine transformation matrix to map the canvas image to the current WSI;"
                                       " if selected, zooming and panning on the blend canvas will apply transformed coordinates to the WSI viewer. "
                                       "Imported matrices are tagged by their import filename; matched names between image and transformation files allow "
                                       "auto-selection on WSI change.",
                      "downsample-roi-thumbnail": "Render down-sampled ROIs in the dataset gallery. Down-sampling may be faster "
                                                  "and could save browser memory at the cost of thumbnail resolution.",
                      "wsi-transform-inv": "Select this option if the matrix selected maps WSI coordinates -> canvas coordinates.",
                      "cur-roi-slide-parse": "If the current ROI is from an MCD or CosMX file, parse to get the corresponding slide dimensions (width, height). "
                                             "Can be used to create a new stitched image corresponding to the underlying slide.",
                      "cur-roi-stitch-parse": "If the current ROI is from an MCD or CosMX file, parse to get the top-left anchor coordinate. Can be used"
                                              " to set the position for adding the canvas blend to a stitched image.",
                      "stitch-coord-min": "This is the top-left coordinate in the stitch to anchor the placement of a new blended image.",
                      "wsi-zoom-level": "0 is fully zoomed out, while 1 is the most zoomed in. Use log scale for "
                                        "zooming proportional to magnification, or disable for equal zoom increments.",
                      "dge": "Show differential expression analysis on the current ROI with the top 25 "
                             "markers per category in the current overlay. Works only on ROIs from an Anndata or zarr store.",
                      "dge-show": "NOTE: only a single marker is added at a time (the cell with a red outline).",
                      "dge-rank": "NOTE: The DGE table will be rendered for an Anndata or zarr ROI when a categorical overlay is applied."
                                  " DGE markers are ordered by a Wilcoxon rank-sum test (group vs. all others).",
                      "intensity-hover": "WARNING: modifying the canvas blend can become much slower with this feature enabled. "
                                 "Highly recommended to turn off before exporting the canvas to HTML.",
                      "wsi-query-tile-number": "Set the number of 224-pixel tiles for the query image. Increasing the tile number may give better query similarity or chat results, "
                                               "but requests may be slower. If left blank, the full-resolution image is used (NOT recommended for large patches).",
                      "wsi-query-host": "Specify a host for hist2query. If using localhost or a local IP address, provide a host port. "
                                        "Otherwise, provide a host URL and leave the port empty.",
                      "nhood-val": "Set the radius or number of neighbours for enrichment analysis. # neighbours is used for "
                                   "data in a grid-like formation, such as Visium spot and HD; all others use spatial radius. Values between "
                                   "5-50 are recommended. Larger values are likely to be slower.",
                      "nprobe-wsi-query": "Increasing nprobe performs a deeper FAISS search to return more results, but is slower "
                                          "and could return more false positives. 1-5 is a suitable range for most cases (1 recommended)."}

HF_MODEL_LINKS = {"UNI2": "https://huggingface.co/MahmoodLab/UNI2-h",
                  "Prism2": "https://huggingface.co/paige-ai/Prism2"}

def hf_model_agreement(model_name: str="UNI2"):
    """
    Define an HTML checklist Span for ussr to agree to hf model terms of use with hist2query
    """
    if model_name not in HF_MODEL_LINKS:
        return html.Span([f"Error: model name not one of {list(HF_MODEL_LINKS.keys())}"])
    return html.Span([" I attest to having a registered Hugging Face account and agreeing to the ",
            html.A(f"{model_name} terms of use.", href=f"{HF_MODEL_LINKS[model_name]}", target="_blank", style={"color": "#0f4d92"}),
            " I agree to use this feature strictly for academic, non-commercial, and non-diagnostic purposes "
            "in accordance with the model license and terms. I understand that Rakaia does not verify individual user access status."])

class PanelMismatchError(Exception):
    """
    Raise this exception when datasets with different panel lengths are uploaded into the same session
    """

class DataImportError(Exception):
    """
    Raise when imported data cannot be read fully into the session, likely due to a disk storage error
    """

class LazyLoadError(Exception):
    """
    Raise when the lazy loading feature of the `FileParser` class doesn't produce an ROI dictionary
    containing channel arrays
    """

def file_import_message(imported_files: list):
    """
    Generate the import alert for files read into the session
    """
    unique_suffixes = []
    message = "Read in the following files:\n"
    for upload in imported_files:
        suffix = pathlib.Path(upload).suffix
        message = message + f"{upload}\n"
        if suffix not in unique_suffixes:
            unique_suffixes.append(suffix)
    message = message + "\n Make a selection under `View/Select ROIs` to begin analysis."
    return message, unique_suffixes


def add_warning_to_error_config(error_config: Union[dict, None], alert: Union[str, None]) -> dict:
    """
    Parse an existing error/message/warning dictionary and add the current session warning
    """
    error_config = {"error": None} if (error_config is None or (isinstance(error_config, dict) and
                                        "error" not in error_config)) else error_config
    error_config["error"] = alert if alert else ""
    return error_config
