# """
# Transcerebellar Diameter (TCD) Regressor module.
# Predicts the transcerebellar diameter using deep learning models.
# """

# import os
# import time
# import traceback
# import numpy as np
# import torch
# from typing import Dict, List, Optional, Union, Tuple
# from termcolor import colored
# from monai.transforms import (
#     Compose, LoadImaged, EnsureTyped, EnsureChannelFirstd, 
#     ScaleIntensityRangePercentilesd
# )
# from monai.data import CacheDataset
# from torch.utils.data import DataLoader
# from ...utils.ebgt_logging import get_log_manager


# class SwinUNETRSoftArgmax(torch.nn.Module):
#     """Backbone SwinUNETR (out=48) + heat-map head + soft-argmax."""

#     def __init__(self, img_size, n_pts: int = 2, T: float = 0.2):
#         super().__init__()
#         from monai.networks.nets import SwinUNETR  # lazy import

#         self.backbone = SwinUNETR(
#             img_size=img_size, in_channels=1, out_channels=48,
#             feature_size=48, use_v2=True, spatial_dims=3, use_checkpoint=True,
#         )
#         self.hm_head = HMHead3D(48, n_pts)
#         self.T = T

#     def set_T(self, T: float):
#         self.T = T

#     def forward(self, x, return_hm: bool = False):
#         h = self.hm_head(self.backbone(x))          # B×n_pts×D×H×W logits
#         coords = soft_argmax3d(h, self.T)           # B×(n_pts*3) coordinates
#         return (coords, h) if return_hm else coords


# class HMHead3D(torch.nn.Sequential):
#     """Small convolutional head: conv-norm-GELU-dropout-conv."""
#     def __init__(self, in_ch: int, n_pts: int):
#         super().__init__(
#             torch.nn.Conv3d(in_ch, 32, 1, bias=False),
#             torch.nn.GroupNorm(8, 32), torch.nn.GELU(),
#             torch.nn.Conv3d(32, 32, 3, padding=1, bias=False),
#             torch.nn.GroupNorm(8, 32), torch.nn.GELU(),
#             torch.nn.Dropout3d(0.1),
#             torch.nn.Conv3d(32, n_pts, 1),
#         )


# def soft_argmax3d(hm: torch.Tensor, T: float = 0.05) -> torch.Tensor:
#     """
#     Differentiable arg-max on 3D heat-maps.
    
#     Args:
#         hm: [B, C, D, H, W] heat-map (arbitrary values).
#         T: temperature >0. Lower => output closer to hard argmax.
        
#     Returns:
#         coords: [B, C*3] = (x, y, z) normalized on voxel coordinates.
#     """
#     B, C, D, H, W = hm.shape
#     # numerically stable softmax
#     hm = (hm / T).flatten(2)
#     hm = torch.nn.functional.softmax(hm, dim=-1).view(B, C, D, H, W)

#     # coordinate grid
#     z = torch.linspace(0, D - 1, D, dtype=hm.dtype, device=hm.device)
#     y = torch.linspace(0, H - 1, H, dtype=hm.dtype, device=hm.device)
#     x = torch.linspace(0, W - 1, W, dtype=hm.dtype, device=hm.device)
#     zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")

#     # expectations
#     xx = (hm * xx).sum(dim=(2, 3, 4))
#     yy = (hm * yy).sum(dim=(2, 3, 4))
#     zz = (hm * zz).sum(dim=(2, 3, 4))

#     return torch.stack([xx, yy, zz], dim=-1).flatten(1)


# class DivisiblePadd(torch.nn.Module):
#     """
#     Pads image so that D,H,W are divisible by `divisor`.
#     Updates coords and can be perfectly inverted.
#     """
#     def __init__(self, keys_img="image", key_coord="coord",
#                  divisor=32, mode="constant", cval=0.0):
#         super().__init__()
#         self.img_keys = [keys_img] if isinstance(keys_img, str) else keys_img
#         self.coord_key = key_coord
#         self.divisor = divisor
#         self.mode, self.cval = mode, cval
#         self._inverse_info = None

#     # helper
#     def _pad_pair(self, n: int):
#         tot = (-n) % self.divisor
#         l = tot // 2
#         return l, tot - l  # (left, right)

#     # forward
#     def forward(self, data: Dict):
#         d = dict(data)
#         pads_xyz = None

#         for k in self.img_keys:
#             x = d[k]
#             D, H, W = x.shape[-3:]
#             pz, py, px = map(self._pad_pair, (D, H, W))
#             pad = (px[0], px[1], py[0], py[1], pz[0], pz[1])
#             d[k] = torch.nn.functional.pad(x, pad, mode=self.mode, value=self.cval)
#             pads_xyz = (px, py, pz)

#         if self.coord_key in d:
#             px, py, pz = pads_xyz
#             c = d[self.coord_key].view(-1, 3)
#             c[:, 0] += px[0]
#             c[:, 1] += py[0]
#             c[:, 2] += pz[0]
#             d[self.coord_key] = c.view_as(d[self.coord_key])

#         # track for inverse
#         self._inverse_info = {"pads": pads_xyz}
#         return d

#     # inverse
#     def inverse(self, data: Dict):
#         if not self._inverse_info:
#             return data
            
#         d = dict(data)
#         px, py, pz = self._inverse_info["pads"]

#         for k in self.img_keys:
#             x = d[k]
#             slc = (
#                 slice(None), slice(None),
#                 slice(pz[0], -pz[1] if pz[1] > 0 else None),
#                 slice(py[0], -py[1] if py[1] > 0 else None),
#                 slice(px[0], -px[1] if px[1] > 0 else None),
#             )
#             d[k] = x[slc] if x.ndim > 3 else x[slc[2:]]

#         if self.coord_key in d:
#             c = d[self.coord_key].view(-1, 3)
#             c[:, 0] -= px[0]
#             c[:, 1] -= py[0]
#             c[:, 2] -= pz[0]
#             d[self.coord_key] = c.view_as(d[self.coord_key])
            
#         return d


# class CropForegroundShiftd(torch.nn.Module):
#     """
#     Crops bounding-box of foreground voxels (> thresh) with margin,
#     shifts coords accordingly; perfectly invertible.
#     """
#     def __init__(self, keys_img="image", key_coord="coord",
#                  thresh=0.0, margin=2):
#         super().__init__()
#         self.k_img, self.k_coord = keys_img, key_coord
#         self.thresh = thresh
#         self.mz, self.my, self.mx = (margin,)*3 if isinstance(margin, int) else margin
#         self._inverse_info = None

#     def forward(self, data: Dict):
#         d = dict(data)
#         img = d[self.k_img]
#         add_c = img.ndim == 3
#         if add_c: 
#             img = img[None]

#         mask = (img > self.thresh).any(0)
#         if not mask.any():
#             return d

#         nz = mask.nonzero()
#         z0, y0, x0 = (nz.min(0).values - torch.tensor([self.mz, self.my, self.mx], device=nz.device))
#         z1, y1, x1 = (nz.max(0).values + 1 + torch.tensor([self.mz, self.my, self.mx], device=nz.device))
#         D, H, W = img.shape[-3:]
#         z0 = z0.clamp(0, D); z1 = z1.clamp(0, D)
#         y0 = y0.clamp(0, H); y1 = y1.clamp(0, H)
#         x0 = x0.clamp(0, W); x1 = x1.clamp(0, W)

#         img_crop = img[..., z0:z1, y0:y1, x0:x1]
#         if add_c: 
#             img_crop = img_crop.squeeze(0)

#         # shift coords
#         shift = torch.tensor([x0, y0, z0], dtype=d[self.k_coord].dtype, device=d[self.k_coord].device)
#         c = d[self.k_coord].view(-1, 3)
#         c.sub_(shift)
#         d[self.k_coord] = c.view_as(d[self.k_coord])

#         d[self.k_img] = img_crop
#         self._inverse_info = {"shift": shift, "orig_shape": torch.tensor([D, H, W])}
#         return d

#     def inverse(self, data: Dict):
#         if not self._inverse_info:
#             return data
            
#         d = dict(data)
#         shift = self._inverse_info["shift"]
#         orig_shape = self._inverse_info["orig_shape"]
#         D, H, W = orig_shape[0].item(), orig_shape[1].item(), orig_shape[2].item()
        
#         img = d[self.k_img]
#         full = torch.zeros((*img.shape[:-3], D, H, W), dtype=img.dtype, device=img.device)
#         z0, y0, x0 = shift[2].item(), shift[1].item(), shift[0].item()
#         full[..., z0:z0+img.shape[-3], y0:y0+img.shape[-2], x0:x0+img.shape[-1]] = img
#         d[self.k_img] = full

#         c = d[self.k_coord].view(-1, 3)
#         c.add_(shift)
#         d[self.k_coord] = c.view_as(d[self.k_coord])
#         return d


# class ResampleAndScaleCoord(torch.nn.Module):
#     """
#     Resample image to dst_spacing mm/voxel using torch interpolation and scale coordinates.
#     """
#     def __init__(self, keys_img="image", key_coord="coord",
#                  dst_spacing=(1.2, 1.2, 1.2)):
#         super().__init__()
#         self.k_img = keys_img
#         self.k_coord = key_coord
#         self.dst_spacing = torch.tensor(dst_spacing)
#         self._inverse_info = None

#     def forward(self, data: Dict):
#         d = dict(data)
#         img = d[self.k_img]
        
#         # Get source spacing from metadata
#         if "orig_spacing" in d:
#             src_spacing = torch.tensor(d["orig_spacing"], device=img.device)
#         else:
#             # Default to identity if no spacing information
#             src_spacing = torch.ones(3, device=img.device)
            
#         dst_spacing = self.dst_spacing.to(img.device)
        
#         # Calculate scaling factors
#         scale_factors = src_spacing / dst_spacing
        
#         # Resample image
#         img_shape = img.shape[-3:]
#         new_shape = (torch.tensor(img_shape) * scale_factors).round().long()
        
#         # Handle channel dimension
#         if img.ndim == 3:
#             img = img.unsqueeze(0)  # Add channel dimension
            
#         if img.ndim == 4:
#             img = img.unsqueeze(0)  # Add batch dimension
            
#         # Resample using torch interpolation
#         resampled = torch.nn.functional.interpolate(
#             img, size=tuple(new_shape), mode='trilinear', 
#             align_corners=False
#         )
        
#         # Remove batch dimension if added
#         if img.ndim == 5 and img.shape[0] == 1:
#             resampled = resampled.squeeze(0)
            
#         # Scale coordinates
#         if self.k_coord in d:
#             coords = d[self.k_coord].view(-1, 3)
#             coords = coords * scale_factors
#             d[self.k_coord] = coords.view_as(d[self.k_coord])
            
#         d[self.k_img] = resampled
        
#         # Save for inverse transform
#         self._inverse_info = {
#             "src_spacing": src_spacing, 
#             "dst_spacing": dst_spacing,
#             "orig_shape": torch.tensor(img_shape)
#         }
        
#         return d

#     def inverse(self, data: Dict):
#         if not self._inverse_info:
#             return data
            
#         d = dict(data)
#         img = d[self.k_img]
        
#         src_spacing = self._inverse_info["src_spacing"]
#         dst_spacing = self._inverse_info["dst_spacing"]
#         orig_shape = self._inverse_info["orig_shape"]
        
#         # Calculate scaling factors for inverse
#         scale_factors = dst_spacing / src_spacing
        
#         # Handle channel dimension
#         if img.ndim == 3:
#             img = img.unsqueeze(0)  # Add channel dimension
            
#         if img.ndim == 4:
#             img = img.unsqueeze(0)  # Add batch dimension
            
#         # Resample back to original shape
#         resampled = torch.nn.functional.interpolate(
#             img, size=tuple(orig_shape), mode='trilinear', 
#             align_corners=False
#         )
        
#         # Remove batch dimension if added
#         if img.ndim == 5 and img.shape[0] == 1:
#             resampled = resampled.squeeze(0)
            
#         # Scale coordinates back
#         if self.k_coord in d:
#             coords = d[self.k_coord].view(-1, 3)
#             coords = coords * scale_factors
#             d[self.k_coord] = coords.view_as(d[self.k_coord])
            
#         d[self.k_img] = resampled
#         return d


# def compute_fiducials_ras(pts: torch.Tensor, aff: np.ndarray) -> Tuple[np.ndarray, float]:
#     """
#     Convert predicted fiducial points to physical RAS coordinates and calculate TCD.
    
#     Args:
#         pts: Predicted fiducial points as tensor
#         aff: Affine transformation matrix from voxel to RAS coordinates
        
#     Returns:
#         Tuple containing:
#         - Physical coordinates of fiducials in RAS space
#         - TCD measurement (mm)
#     """
#     # Convert fiducial points to numpy array
#     vox_pts = pts.view(-1, 3).cpu().numpy()
    
#     # Permutate the axes from (x, y, z) to (i, j, k) by swapping the order to (z, y, x)
#     vox_center_ijk = np.round(vox_pts[:, [2, 1, 0]]).astype(int)
    
#     # Compute physical coordinates in RAS space
#     phys_ras = nib.affines.apply_affine(aff, vox_center_ijk)
    
#     # Calculate the euclidean distance between the first two fiducials (TCD)
#     tcd = np.linalg.norm(phys_ras[0] - phys_ras[1])
    
#     return phys_ras, tcd


# def save_fiducials_fcsv(
#     phys_coords: np.ndarray, 
#     fcsv_file: str = "fiducials.fcsv",
#     coord_system: str = "RAS"
# ) -> None:
#     """
#     Save fiducials to a .fcsv file.
    
#     Args:
#         phys_coords: Physical coordinates of fiducials
#         fcsv_file: Output file path
#         coord_system: Coordinate system (default: RAS)
#     """
#     from ....utils.io import ensure_dir_exists
#     ensure_dir_exists(os.path.dirname(fcsv_file))
#     with open(fcsv_file, "w") as f:
#         f.write(f"# Markups fiducial file version = 4.11\n")
#         f.write(f"# CoordinateSystem = {coord_system}\n")
#         f.write("# columns = id,x,y,z,sel,vis,lock,label,desc,associatedNodeID\n")
#         for i, (x, y, z) in enumerate(phys_coords, start=1):
#             f.write(f"Fiducial{i}, {x:.4f}, {y:.4f}, {z:.4f}, 1,1,0,Point{i},,\n")


# def predict_tcd_fetal(
#     nifti_file: str,
#     output_file: Optional[str] = None,
#     save_fiducials: bool = True,
#     model_path: Optional[str] = None,
#     **kwargs
# ) -> float:
#     """
#     Predict Transcerebellar Diameter (TCD) for fetal brain MRI.
    
#     Args:
#         nifti_file: Path to input NIfTI file
#         output_file: Path to save results
#         save_fiducials: Whether to save fiducials to .fcsv file
#         model_path: Path to model weights (if None, uses default)
#         **kwargs: Additional arguments
        
#     Returns:
#         TCD measurement in mm
#     """
#     # Determine output directory for logging
#     output_dir = os.path.dirname(output_file) if output_file else os.path.dirname(nifti_file)
#     logger = get_log_manager(output_dir)
#     log_name = "tcd_prediction"
    
#     # Initialize log
#     logger.create_log(log_name, "features", "Transcerebellar Diameter (TCD) prediction for fetal brain",
#                       metadata={
#                           "input_file": nifti_file,
#                           "output_file": output_file,
#                           "save_fiducials": save_fiducials,
#                           "model_path": model_path,
#                           "additional_params": kwargs
#                       })
    
#     try:
#         logger.log_message(log_name, "Predicting Transcerebellar Diameter (TCD) for fetal brain")
        
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         logger.update_metadata(log_name, {"device": str(device)})
        
#         # Get spacings from NIfTI header
#         from ....utils.io import load_nifti
#         data, img = load_nifti(nifti_file)
#         spacings = img.header.get_zooms()[:3]
        
#         # Initialize model
#         model = SwinUNETRSoftArgmax(img_size=(96, 96, 96), n_pts=2, T=0.01).to(device)
        
#         # Load model weights
#         if model_path is None:
#             from importlib.resources import files
#             try:
#                 model_path = files("brain_analysis.models").joinpath("swinunetr_tcd.pth")
#             except (ImportError, AttributeError):
#                 raise ValueError("Default model not found. Please provide model_path.")
        
#         print(colored(f"Loading model from: {model_path}", "cyan"))
#         model.load_state_dict(torch.load(model_path, map_location=device))
#         model.eval()
        
#         # Create dummy coordinates tensor
#         dummy_coords = torch.zeros(1, 6, dtype=torch.float32)  # (x,y,z,x,y,z)
        
#         # Define preprocessing transforms
#         transforms = Compose([
#             LoadImaged("image"),
#             EnsureTyped(keys=("image",), track_meta=True),
#             ScaleIntensityRangePercentilesd("image", 0.1, 99.9, b_min=0.0, b_max=1.0),
#             EnsureChannelFirstd("image"),
#         ])
        
#         # Additional processing transforms
#         resample_transform = ResampleAndScaleCoord("image", "coord", dst_spacing=(1.2, 1.2, 1.2))
#         crop_transform = CropForegroundShiftd("image", "coord", thresh=0, margin=2)
#         pad_transform = DivisiblePadd(keys_img="image", key_coord="coord", divisor=32)
        
#         # Create dataset and dataloader
#         ds = CacheDataset(
#             [{"image": nifti_file, "coord": dummy_coords, "orig_spacing": spacings}],
#             transform=transforms,
#             cache_rate=1.0,
#             num_workers=4,
#         )
#         dl = DataLoader(ds, batch_size=1)
        
#         # Get canonical image for affine
#         img_canonical = nib.as_closest_canonical(img)
#         affine = img_canonical.affine
        
#         # Process the image and predict TCD
#         with torch.no_grad():
#             for batch in dl:
#                 # Apply additional transforms
#                 batch = resample_transform(batch)
#                 batch = crop_transform(batch)
#                 batch = pad_transform(batch)
                
#                 img_data = batch["image"].to(device)
                
#                 # Get prediction
#                 coords_pred, _ = model(img_data, return_hm=True)
                
#                 # Update coordinates in batch
#                 batch["coord"] = coords_pred.cpu()
                
#                 # Invert transforms
#                 batch = pad_transform.inverse(batch)
#                 batch = crop_transform.inverse(batch)
#                 batch = resample_transform.inverse(batch)
        
#         # Compute fiducial points and TCD
#         logger.log_message(log_name, "Computing fiducial points and TCD measurement")
#         fiducial_coords, tcd = compute_fiducials_ras(batch["coord"], affine)
        
#         result_data = {
#             "tcd_mm": float(tcd),
#             "fiducial_coords_ras": fiducial_coords.tolist()
#         }
        
#         # Save fiducials if requested
#         if save_fiducials and output_file:
#             fiducials_file = os.path.splitext(output_file)[0] + "_fiducials.fcsv"
#             save_fiducials_fcsv(fiducial_coords, fiducials_file)
#             logger.log_message(log_name, f"Saved fiducials to: {fiducials_file}")
            
#             result_data["fiducials_file"] = fiducials_file
        
#         # Save results
#         if output_file:
#             from ..utils.io import save_json
#             results = result_data.copy()
#             save_json(results, output_file)
#             logger.log_message(log_name, f"Results saved to: {output_file}")
        
#         logger.log_message(log_name, f"Transcerebellar Diameter: {tcd:.2f} mm", level="success")
        
#         # Update log with final results and finalize
#         logger.update_metadata(log_name, {
#             "final_results": {
#                 "success": True,
#                 "tcd_mm": float(tcd),
#                 "processing_complete": True
#             }
#         })
        
#         logger.finalize_log(log_name, True, result_data)
        
#         return float(tcd)
        
#     except Exception as e:
#         logger.log_message(log_name, f"Error predicting TCD: {str(e)}", level="error")
#         logger.log_message(log_name, traceback.format_exc(), level="debug")
        
#         error_data = {
#             "error": str(e),
#             "success": False,
#             "processing_complete": False
#         }
        
#         logger.finalize_log(log_name, False, error_data)
#         return 0.0


# def predict_tcd_neonatal(
#     nifti_file: str,
#     output_file: Optional[str] = None,
#     save_fiducials: bool = True,
#     model_path: Optional[str] = None,
#     **kwargs
# ) -> float:
#     """
#     Predict Transcerebellar Diameter (TCD) for neonatal brain MRI.
    
#     Note: This function currently uses the same model as fetal TCD prediction,
#     but can be extended with a neonatal-specific model in the future.
    
#     Args:
#         nifti_file: Path to input NIfTI file
#         output_file: Path to save results
#         save_fiducials: Whether to save fiducials to .fcsv file
#         model_path: Path to model weights (if None, uses default)
#         **kwargs: Additional arguments
        
#     Returns:
#         TCD measurement in mm
#     """
#     # Currently using the same implementation as fetal
#     # This can be extended with a neonatal-specific model in the future
#     print(colored("Using fetal TCD model for neonatal brain (specialized neonatal model can be added later)", "yellow"))
#     return predict_tcd_fetal(nifti_file, output_file, save_fiducials, model_path, **kwargs) 