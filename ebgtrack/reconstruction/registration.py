"""
Registration module for the brain analysis package.
Handles registration of MRI data.
"""

import os
import traceback
from typing import Optional
from termcolor import colored
import SimpleITK as sitk
from ..utils.ebgt_logging import get_log_manager, log_step

@log_step("image_registration", "registration", "Image registration using SimpleITK")
def register_images(
    fixed_path: str,
    moving_path: str,
    output_path: str,
    **kwargs
) -> bool:
    """
    Register a moving image to a fixed image.
    
    Args:
        fixed_path: Path to the fixed image
        moving_path: Path to the moving image
        output_path: Path to save the registered image
        **kwargs: Additional arguments
        
    Returns:
        True if successful, False otherwise
    """
    # Determine output directory for logging
    import os
    output_dir = os.path.dirname(output_path)
    logger = get_log_manager(output_dir)
    log_name = "image_registration"
    
    logger.create_log(log_name, "registration", "Image registration using SimpleITK",
                      metadata={
                          "fixed_path": fixed_path,
                          "moving_path": moving_path,
                          "output_path": output_path,
                          "kwargs": kwargs
                      })
    
    logger.log_message(log_name, f"Registering {moving_path} to {fixed_path}")
    
    try:
        # Perform registration using SimpleITK
        logger.log_message(log_name, "Loading fixed and moving images...")
        fixed_image = sitk.ReadImage(fixed_path)
        moving_image = sitk.ReadImage(moving_path)
        
        # Log image info
        logger.update_metadata(log_name, {
            "fixed_image_info": {
                "size": fixed_image.GetSize(),
                "spacing": fixed_image.GetSpacing(),
                "origin": fixed_image.GetOrigin()
            },
            "moving_image_info": {
                "size": moving_image.GetSize(),
                "spacing": moving_image.GetSpacing(),
                "origin": moving_image.GetOrigin()
            }
        })
        
        # Initialize registration method
        logger.log_message(log_name, "Initializing registration method...")
        registration_method = sitk.ImageRegistrationMethod()
        
        # Set up registration parameters
        registration_method.SetMetricAsMeanSquares()
        registration_method.SetOptimizerAsGradientDescent(learningRate=1.0, 
                                                        numberOfIterations=100)
        registration_method.SetInitialTransform(sitk.TranslationTransform(fixed_image.GetDimension()))
        registration_method.SetInterpolator(sitk.sitkLinear)
        
        # Log registration parameters
        logger.update_metadata(log_name, {
            "registration_parameters": {
                "metric": "MeanSquares",
                "optimizer": "GradientDescent",
                "learning_rate": 1.0,
                "iterations": 100,
                "interpolator": "Linear"
            }
        })
        
        # Perform registration
        import time
        start_time = time.time()
        logger.log_message(log_name, "Executing registration...")
        transform = registration_method.Execute(fixed_image, moving_image)
        registration_time = time.time() - start_time
        
        logger.update_metadata(log_name, {
            "registration_results": {
                "registration_time_seconds": registration_time,
                "final_metric_value": registration_method.GetMetricValue(),
                "optimizer_stop_condition": registration_method.GetOptimizerStopConditionDescription()
            }
        })
        
        # Apply transform
        logger.log_message(log_name, "Applying transform and resampling...")
        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(fixed_image)
        resampler.SetInterpolator(sitk.sitkLinear)
        resampler.SetTransform(transform)
        
        # Write output
        registered_image = resampler.Execute(moving_image)
        sitk.WriteImage(registered_image, output_path)
        
        logger.log_message(log_name, f"Registration completed successfully. Output saved to: {output_path}", level="success")
        
        results = {
            "output_path": output_path,
            "registered_image_size": registered_image.GetSize(),
            "registration_time_seconds": registration_time
        }
        
        logger.update_metadata(log_name, {"final_results": results})
        logger.finalize_log(log_name, True, results)
        
        return True
        
    except Exception as e:
        logger.log_message(log_name, f"Error in registration: {str(e)}", level="error")
        logger.log_message(log_name, traceback.format_exc(), level="debug")
        
        error_results = {
            "error": str(e),
            "output_path": output_path
        }
        
        logger.finalize_log(log_name, False, error_results)
        return False

def register_t1_to_t2(
    t2_path: str,
    t1_path: str,
    output_path: str,
    **kwargs
) -> bool:
    """
    Register a T1-weighted image to a T2-weighted image.
    
    Args:
        t2_path: Path to the T2-weighted image (fixed)
        t1_path: Path to the T1-weighted image (moving)
        output_path: Path to save the registered T1 image
        **kwargs: Additional arguments
        
    Returns:
        True if successful, False otherwise
    """
    import os
    output_dir = os.path.dirname(output_path)
    logger = get_log_manager(output_dir)
    
    logger.log_message("image_registration", f"T1-to-T2 registration: {t1_path} -> {t2_path}")
    
    # Call the main registration function with additional metadata
    result = register_images(
        fixed_path=t2_path,
        moving_path=t1_path,
        output_path=output_path,
        **kwargs
    )


def register_to_atlas(
    moving_path: str,
    atlas_dir: str,
    target_age_weeks: float,
    output_dir: str,
    transform_type: str = "SyN",
    mask_path: Optional[str] = None,
    warp_moving_path: Optional[str] = None,
    mask_warp_path: Optional[str] = None,
    output_base_name: Optional[str] = None,
    aff_metric: str = "mattes",
    use_laplacian_boundary: bool = True,
    **kwargs
):
    """
    Register a reconstructed brain volume to the atlas template closest to its age.

    Args:
        moving_path: Moving image used to **estimate** the transform (often masked SRR).
        warp_moving_path: Image warped into atlas space for the saved output. Defaults to
            ``moving_path``. Pass the full unmasked SRR here to keep extracranial signal
            in ``*_atlas.nii.gz`` while registering from a masked volume.
        mask_path: Optional mask (moving space) restricting the registration metric.
        mask_warp_path: Mask warped to atlas for ``*_atlas_mask.nii.gz``. Defaults to
            ``mask_path`` when omitted.
        output_base_name: Basename for outputs (without extension). Defaults to the
            basename of ``warp_moving_path`` or ``moving_path``.
        atlas_dir: Directory containing one atlas template per age (see
            ``ebgtrack.reconstruction.atlas.find_nearest_atlas``).
        target_age_weeks: Age (in weeks) of the scan being registered, used to
            select the closest available atlas template.
        output_dir: Directory to save the registered volume to.
        transform_type: ANTs transform type ('Rigid', 'Affine', 'SyN', ...).
        mask_path: Optional mask (in moving image space) restricting the registration metric.
        aff_metric: ANTs affine metric. Use ``mattes`` for modality-invariant (MI) registration.
        use_laplacian_boundary: If True, refine the MI alignment with a second Affine
            stage on Laplacian images (second-derivative emphasis on brain boundaries).
            Laplacian refinement always runs **after** the MI stage, never before.
        **kwargs: Additional arguments forwarded to ``ants.registration``.

    Returns:
        Tuple of (success, output_path, atlas_age_weeks) on success, or
        (False, None, None) on failure.
    """
    import ants  # type: ignore
    from .atlas import find_nearest_atlas

    output_dir = os.path.abspath(output_dir)
    logger = get_log_manager(output_dir)
    log_name = "atlas_registration"

    os.makedirs(output_dir, exist_ok=True)

    atlas_path, atlas_age_weeks = find_nearest_atlas(atlas_dir, target_age_weeks)
    age_delta_weeks = abs(atlas_age_weeks - target_age_weeks)

    warp_path = warp_moving_path or moving_path
    name_source = output_base_name or os.path.basename(warp_path)
    base_name = name_source
    for ext in (".nii.gz", ".nii"):
        if base_name.endswith(ext):
            base_name = base_name[: -len(ext)]
            break
    output_path = os.path.join(output_dir, f"{base_name}_atlas.nii.gz")

    logger.create_log(log_name, "registration", "Registration of a reconstructed volume to an age-matched atlas",
                       metadata={
                           "moving_path": moving_path,
                           "warp_moving_path": warp_path,
                           "atlas_dir": atlas_dir,
                           "atlas_path": atlas_path,
                           "target_age_weeks": target_age_weeks,
                           "atlas_age_weeks": atlas_age_weeks,
                           "age_delta_weeks": age_delta_weeks,
                           "transform_type": transform_type,
                           "aff_metric": aff_metric,
                           "use_laplacian_boundary": use_laplacian_boundary,
                           "output_path": output_path,
                       })

    if age_delta_weeks > 2:
        logger.log_message(
            log_name,
            f"Nearest atlas template is {age_delta_weeks:.1f} weeks away from the scan's age "
            f"({target_age_weeks:.1f}w); registration quality may be degraded.",
            level="warning"
        )

    try:
        logger.log_message(log_name, f"Registering {moving_path} to atlas {atlas_path} ({atlas_age_weeks}w)")
        if warp_path != moving_path:
            logger.log_message(
                log_name,
                f"Transform will be applied to unmasked volume: {warp_path}",
            )

        fixed_image = ants.image_read(atlas_path)
        moving_image = ants.image_read(moving_path)
        warp_image = ants.image_read(warp_path)

        mask_image = None
        if mask_path:
            mask_image = ants.image_read(mask_path)

        registration_kwargs = dict(kwargs)
        registration_kwargs.pop("initial_transform", None)

        logger.log_message(
            log_name,
            f"Aligning with {aff_metric} on intensity (modality-invariant metric)...",
        )
        registration_result = ants.registration(
            fixed=fixed_image,
            moving=moving_image,
            type_of_transform=transform_type,
            aff_metric=aff_metric,
            syn_metric=aff_metric,
            mask=mask_image,
            **registration_kwargs,
        )

        if use_laplacian_boundary:
            boundary_transform = transform_type
            if boundary_transform not in {"Rigid", "Affine", "Similarity"}:
                boundary_transform = "Affine"
            logger.log_message(
                log_name,
                f"Refining brain boundaries with Laplacian images ({boundary_transform}, MeanSquares)...",
            )
            lap_fixed = ants.iMath(fixed_image, "Laplacian")
            lap_moving = ants.iMath(moving_image, "Laplacian")
            refine_kwargs = dict(registration_kwargs)
            refine_kwargs["aff_iterations"] = refine_kwargs.get(
                "laplacian_aff_iterations", (200, 100, 50, 0)
            )
            registration_result = ants.registration(
                fixed=lap_fixed,
                moving=lap_moving,
                type_of_transform=boundary_transform,
                aff_metric="meansquares",
                mask=mask_image,
                initial_transform=registration_result.get("fwdtransforms"),
                **refine_kwargs,
            )

        warped_image = ants.apply_transforms(
            fixed=fixed_image,
            moving=warp_image,
            transformlist=registration_result["fwdtransforms"],
            interpolator="linear",
        )
        ants.image_write(warped_image, output_path)

        mask_output_path = os.path.join(output_dir, f"{base_name}_atlas_mask.nii.gz")
        path_to_warp_mask = mask_warp_path or mask_path
        if path_to_warp_mask:
            moving_mask = ants.image_read(path_to_warp_mask)
            warped_mask = ants.apply_transforms(
                fixed=fixed_image,
                moving=moving_mask,
                transformlist=registration_result["fwdtransforms"],
                interpolator="nearestNeighbor",
            )
            ants.image_write(warped_mask, mask_output_path)
            logger.log_message(log_name, f"Warped brain mask saved to: {mask_output_path}")
        else:
            mask_output_path = None

        logger.update_metadata(log_name, {
            "fwdtransforms": registration_result.get("fwdtransforms"),
            "invtransforms": registration_result.get("invtransforms"),
            "mask_output_path": mask_output_path,
        })
        logger.log_message(log_name, f"Atlas registration completed successfully. Output saved to: {output_path}", level="success")
        logger.finalize_log(log_name, True, {"output_path": output_path, "atlas_age_weeks": atlas_age_weeks})

        return True, output_path, atlas_age_weeks

    except Exception as e:
        logger.log_message(log_name, f"Error in atlas registration: {str(e)}", level="error")
        logger.log_message(log_name, traceback.format_exc(), level="debug")
        logger.finalize_log(log_name, False, {"error": str(e)})
        return False, None, None