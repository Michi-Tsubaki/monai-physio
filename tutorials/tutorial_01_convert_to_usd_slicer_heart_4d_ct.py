"""
Tutorial 1 (Slicer Heart): Heart-Gated CT to Animated USD

Purpose
-------
Convert a 4D cardiac CT scan (multiple gated time frames) into an animated USD
model suitable for visualization in NVIDIA Omniverse. The workflow segments the
heart and surrounding anatomy from a reference frame, registers all other frames
to that reference using deep learning or classical registration, and assembles
the resulting time-varying surface meshes into a single USD file with anatomical
materials applied.

Inputs
------
- A set of 3D CT volumes (``slice_???.mha``) representing successive cardiac
  phases.
  Expected location: ``data/Slicer-Heart-CT/slice_???.mha``
  (``data/test/slicer_heart_small/`` under ``ProcessTests.running_as_test``).
- One of those phases (``reference_image``) is the segmentation and
  registration reference.

Outputs
-------
Under ``tutorials/output/tutorial_01_convert_to_usd_slicer_heart_4d_ct/``:

- The animated USD named after ``usd_project_name`` (``cardiac_model``); the
  workflow returns the dynamic variant when one was produced, otherwise the
  combined one.
- With ``--heart-only``, an additional ``cardiac_model_heart.usd`` showing
  the heart and contrast-enhanced blood.
- ``--fps`` sets the playback rate of these surface models (default 1.0).
  The CT copy below keeps its nominal one-second cardiac cycle.
- ``cardiac_model_with_ct.usd`` - a copy of that USD that also holds the CT phases
  themselves, whole and lossless, in step with the model (about 1 GB of voxels);
  ``monai-physio-view`` shows their slices among the surfaces
- Unless ``--no-save-assets`` is set, ``slice_<n>_all_registered.mha`` for each
  registered phase and ``reference_labelmap.mha`` for the reference segmentation.
- Screenshots (PNG) for documentation and regression testing:
  - ``slice_<n>_registered_test.png`` - the phase 70% through the series,
    registered (when saved)
  - ``cardiac_model_test.png`` - the assembled contours

Strengths
---------
- Single call (``WorkflowConvertImageToUSD.process()``) runs the full pipeline.
- Uses Greedy by default. ``--registration-method ICON`` selects GPU registration
  with pretrained weights.
- Automatically detects contrast enhancement and adjusts segmentation thresholds.
- Output is Omniverse-ready with anatomical materials (ProcessUSDAnatomy).

Weaknesses / Limitations
------------------------
- Segmentation quality depends on TotalSegmentator's training distribution;
  unusual pathologies or pediatric anatomy may degrade results.
- Large 4D datasets (>20 phases, high resolution) can require 32 GB+ RAM.

Classes Used
------------
- WorkflowConvertImageToUSD (workflow_convert_image_to_usd.py):
    Orchestrates the full pipeline: CT phases -> segmentation -> registration
    -> contour extraction -> USD export.
- SegmentChestTotalSegmentatorWithContrast
  (segment_chest_total_segmentator_with_contrast.py):
    Deep-learning anatomy segmentation (``SLICER_HEART_4D_CT.segmenter``).
- RegisterImagesGreedy (register_images_greedy.py):
    Frame-to-frame image registration (``SLICER_HEART_4D_CT.registrar``).
- ProcessSurfaceMesh (process_surface_mesh.py):
    Extracts and transforms surface meshes from segmentation masks (used internally).
- ProcessUSDAnatomy (process_usd_anatomy.py):
    Applies clinical material colours to USD prims (used internally).
- ConvertImageToUSD (convert_image_to_usd.py):
    Adds the CT phases to the USD (``SLICER_HEART_4D_CT.add_heart_ct``).

Data Required
-------------
See data/README.md for download instructions and dataset licensing.
Dataset: Slicer-Heart-CT - https://github.com/SlicerHeart/SlicerHeart
This script expects the ``slice_???.mha`` phase volumes to already exist under
``data/Slicer-Heart-CT/``; ``monai-physio-download-data Slicer-Heart-CT``
downloads the 4D sequence and splits it into those volumes.

To export an additional heart model at 24 frames per second::

    python tutorials/tutorial_01_convert_to_usd_slicer_heart_4d_ct.py \\
        --registration-method ICON --fps 24 --heart-only --no-save-assets
"""

# Imports
from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from typing import Optional

import itk
from parameters_slicer_heart_4d_ct import SLICER_HEART_4D_CT

from monai_physio import (
    ProcessTests,
    RegisterImagesICON,
    WorkflowConvertImageToUSD,
    WorkflowConvertVTKToUSD,
)


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Slicer Heart CT to animated USD."
    )
    parser.add_argument(
        "--registration-method", choices=["Greedy", "ICON"], default="Greedy"
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Surface playback frames per second (default: %(default)s)",
    )
    parser.add_argument(
        "--heart-only",
        action="store_true",
        help="Also export the heart and contrast-enhanced blood as a separate USD",
    )
    parser.add_argument(
        "--no-save-assets",
        action="store_true",
        help="Skip intermediate registered images and labelmaps",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be finite and greater than zero")
    return args


# Only run if this script is not imported as a module

# nnUNetv2 (used by TotalSegmentator inside WorkflowConvertImageToUSD)
# spawns a multiprocessing.Pool. On Windows the spawn start method re-imports
# this script in each child; without the __name__ == "__main__" guard around
# the top-level work, that re-import fires workflow.process() again and
# Python's spawn-cascade detector raises RuntimeError.
if __name__ == "__main__":
    # Data directory specification

    class_name = "tutorial_01_convert_to_usd_slicer_heart_4d_ct"

    test_mode = ProcessTests.running_as_test()
    args = _parse_args([] if test_mode else None)

    output_dir = (
        SLICER_HEART_4D_CT.output_directory(test_mode)
        / "tutorial_01_convert_to_usd_slicer_heart_4d_ct"
    )

    data_dir = SLICER_HEART_4D_CT.input_directory(test_mode)

    if test_mode:
        frame_files = sorted(data_dir.glob("slice_???.mha"))[0:2]
    else:
        frame_files = sorted(data_dir.glob("slice_???.mha"))

    log_level = logging.INFO

    registration_method = (
        RegisterImagesICON(log_level=log_level)
        if args.registration_method == "ICON"
        else SLICER_HEART_4D_CT.registrar(test_mode, log_level=log_level)
    )
    segmentation_method = SLICER_HEART_4D_CT.segmenter(test_mode, log_level=log_level)

    # Directory setup and data reading

    output_dir.mkdir(parents=True, exist_ok=True)

    input_filenames = [str(path) for path in frame_files]
    if not input_filenames:
        raise FileNotFoundError(
            "Slicer-Heart-CT data not found. Checked:\n"
            + f"  - {data_dir}"
            + "\n"
            + "See data/README.md for download instructions."
        )

    time_series_images = [itk.imread(str(path)) for path in input_filenames]
    # Frame 7 of the full series; test mode loads fewer frames than that.
    reference_image = time_series_images[min(7, len(time_series_images) - 1)]

    print("Number of time-series images:", len(time_series_images))

    # Workflow initialization

    workflow = WorkflowConvertImageToUSD(
        registration_method=registration_method,
        segmentation_method=segmentation_method,
        log_level=log_level,
    )
    workflow.set_surface_reduction_rate(SLICER_HEART_4D_CT.surface_reduction_rate)
    workflow.set_distance_sigma_mm(SLICER_HEART_4D_CT.surface_distance_sigma_mm)
    workflow.set_frames_per_second(args.fps)
    workflow.set_save_assets(not args.no_save_assets)
    workflow.set_save_transforms(False)

    # Workflow execution
    workflow_results = workflow.process(
        time_series_images=time_series_images,
        reference_image=reference_image,
        output_directory=str(output_dir),
        usd_project_name="cardiac_model",
    )

    # if dynamic_labelmap_ids is not None, there are two USD files
    if len(workflow.dynamic_labelmap_ids) > 0:
        usd_file = output_dir / workflow_results["dynamic"]
    else:
        usd_file = output_dir / workflow_results["all"]

    ct_usd_file = output_dir / "cardiac_model_with_ct.usd"
    SLICER_HEART_4D_CT.add_heart_ct(usd_file, ct_usd_file, frame_files)

    if args.heart_only:
        taxonomy = segmentation_method.taxonomy
        heart_workflow = WorkflowConvertVTKToUSD(
            segmenter=segmentation_method, log_level=log_level
        )
        heart_workflow.set_label_names(
            taxonomy.labels_in_group("heart") | taxonomy.labels_in_group("contrast")
        )
        heart_workflow.set_appearance("anatomy")
        heart_workflow.set_separate_by_connectivity(False)
        heart_workflow.set_frames_per_second(args.fps)
        heart_results = heart_workflow.process(
            input_meshes=workflow.transformed_contours["all"],
            usd_project_name="cardiac_model_heart",
            output_directory=output_dir,
        )
        usd_file = Path(heart_results["usd_file"])

    print("Open in Omniverse:", usd_file)
    print("Select /World/Camera, enable timeline looping, and press Play.")

    # Result saving
    tt = ProcessTests(
        class_name=class_name,
        results_dir=output_dir,
        log_level=log_level,
    )

    screenshots: list[Path] = []

    test_image_num = int(0.7 * len(input_filenames))
    test_image_path = output_dir / f"slice_{test_image_num:03d}_all_registered.mha"
    if not args.no_save_assets and test_image_path.exists():
        test_image = itk.imread(str(test_image_path))
        screenshots.append(
            tt.save_screenshot_image_slice(
                test_image,
                f"slice_{test_image_num:03d}_registered_test.png",
                axis=0,
                slice_fraction=0.5,
                colormap="gray",
                vmin=-200,
                vmax=600,
            )
        )

    if usd_file.exists():
        screenshots.append(
            tt.save_screenshot_openusd(
                usd_file,
                "cardiac_model_test.png",
            )
        )

    tutorial_results = {
        "usd_file": str(usd_file),
        "ct_usd_file": str(ct_usd_file),
        "screenshots": screenshots,
    }
