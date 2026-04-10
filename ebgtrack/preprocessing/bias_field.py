import os
import traceback
from pathlib import Path
from typing import List, Optional, Any, Tuple

from ..utils.print_utils import (
    print_warning,
    print_success,
    print_progress,
    print_file,
)
from ..utils.ebgt_logging import get_log_manager
from ..utils.io import ensure_dir_exists


def correct_bias_field(
    input_stacks: List[str],
    output_dir: str,
    stack_masks: Optional[List[str]] = None,
    volume_mask: Optional[str] = None,
    n_proc_n4: int = 8,
    verbose: int = 0,
    **kwargs: Any
) -> Tuple[bool, Optional[List[str]]]:
    """
    N4 bias field correction using ANTsPyX (`ants.n4_bias_field_correction`).

    Args:
        input_stacks: List of paths to input stack NIfTI files.
        output_dir: Directory to save the corrected stacks.
        stack_masks: Optional list of masks (one per stack). If provided, each mask is
            resampled to the corresponding image and used as `mask`.
        volume_mask: Optional single mask applied to all stacks.
        n_proc_n4: Number of threads to use (best-effort).
        verbose: Verbosity (0/1) passed to ANTsPyX as boolean.
        kwargs: Forwarded to `ants.n4_bias_field_correction` when applicable.
            Supported keys include: rescale_intensities, shrink_factor,
            convergence, spline_param, return_bias_field, verbose, weight_mask.

    Returns:
        Tuple of (success, list_of_output_paths)
    """
    ensure_dir_exists(output_dir)
    ensure_dir_exists(os.path.join(output_dir, "logs"))

    logger = get_log_manager(output_dir)
    log_name = "bias_field_correction"
    
    logger.create_log(log_name, "preprocessing", "Bias field correction using ANTsPyX N4",
                      metadata={
                          "input_stacks": input_stacks,
                          "stack_masks": stack_masks,
                          "volume_mask": volume_mask,
                          "n_proc_n4": n_proc_n4,
                          "verbose": verbose,
                          "additional_params": kwargs
                      })
    
    try:
        logger.log_message(log_name, "Starting ANTsPyX N4 bias field correction...")

        abs_input_stacks = [os.path.abspath(f) for f in input_stacks]
        abs_output_dir = os.path.abspath(output_dir)
        expected_outputs = [
            os.path.join(abs_output_dir, f"{Path(Path(f).stem).stem}_bfc.nii.gz")
            for f in abs_input_stacks
        ]

        # Best-effort threading control
        if n_proc_n4 and isinstance(n_proc_n4, int) and n_proc_n4 > 0:
            os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", str(n_proc_n4))
            try:
                import ants  # type: ignore

                if hasattr(ants, "set_num_threads"):
                    ants.set_num_threads(n_proc_n4)
            except Exception:
                pass

        import ants  # type: ignore

        # Prepare masks
        volume_mask_img = None
        if volume_mask:
            volume_mask_img = ants.image_read(os.path.abspath(volume_mask))

        use_stack_masks = bool(stack_masks) and len(stack_masks or []) == len(abs_input_stacks)
        if stack_masks and not use_stack_masks:
            print_warning(
                f"stack_masks provided but length mismatch (stacks={len(abs_input_stacks)} masks={len(stack_masks)}); ignoring stack_masks."
            )

        rescale_intensities = bool(kwargs.pop("rescale_intensities", False))
        shrink_factor = int(kwargs.pop("shrink_factor", 2))
        convergence = kwargs.pop("convergence", {"iters": [50, 50, 50, 50], "tol": 1e-7})
        spline_param = kwargs.pop("spline_param", None)
        return_bias_field = bool(kwargs.pop("return_bias_field", False))
        ants_verbose = bool(kwargs.pop("verbose", bool(verbose)))
        weight_mask_path = kwargs.pop("weight_mask", None)

        corrected_files: List[str] = []
        for i, in_path in enumerate(abs_input_stacks):
            base_name = Path(Path(in_path).stem).stem
            out_path = expected_outputs[i]
            print_progress(f"N4 bias correction: {base_name}")

            img = ants.image_read(in_path)

            mask_img = None
            if use_stack_masks:
                mask_img = ants.image_read(os.path.abspath(stack_masks[i]))
            elif volume_mask_img is not None:
                mask_img = volume_mask_img

            if mask_img is not None:
                # Ensure mask matches the image grid
                try:
                    mask_img = ants.resample_image_to_target(mask_img, img, interp_type="nearestNeighbor")
                except Exception:
                    pass

            weight_mask_img = None
            if weight_mask_path is not None:
                weight_mask_img = ants.image_read(os.path.abspath(weight_mask_path))
                try:
                    weight_mask_img = ants.resample_image_to_target(weight_mask_img, img, interp_type="nearestNeighbor")
                except Exception:
                    pass

            corrected = ants.n4_bias_field_correction(
                image=img,
                mask=mask_img,
                rescale_intensities=rescale_intensities,
                shrink_factor=shrink_factor,
                convergence=convergence,
                spline_param=spline_param,
                return_bias_field=return_bias_field,
                verbose=ants_verbose,
                weight_mask=weight_mask_img,
            )

            ants.image_write(corrected, out_path)
            print_file(f"Saved bias-corrected volume to {out_path}")
            corrected_files.append(out_path)

        logger.update_metadata(log_name, {
            "output_files": corrected_files,
            "output_count": len(corrected_files),
            "ants_parameters": {
                "rescale_intensities": rescale_intensities,
                "shrink_factor": shrink_factor,
                "convergence": convergence,
                "spline_param": spline_param,
                "return_bias_field": return_bias_field,
                "verbose": ants_verbose,
            }
        })
        logger.finalize_log(log_name, True, {"output_files": corrected_files})
        print_success("ANTsPyX N4 bias field correction completed successfully.")
        return True, corrected_files

    except Exception as e:
        logger.log_message(log_name, f"An error occurred during bias field correction: {str(e)}", level="error")
        logger.log_message(log_name, traceback.format_exc(), level="debug")
        logger.finalize_log(log_name, False, {"exception": str(e), "traceback": traceback.format_exc()})
        return False, None