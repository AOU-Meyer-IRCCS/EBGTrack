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