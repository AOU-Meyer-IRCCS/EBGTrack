import os
from glob import glob

import numpy as np
import argparse

import torch

import monai.transforms as tr
from monai.data import decollate_batch, Dataset, DataLoader
from monai.inferers import SliceInferer
from monai.networks.nets import AttentionUnet
from monai.transforms import SaveImaged, MapTransform
from monai.utils import set_determinism
from tqdm import tqdm


class SliceWiseNormalizeIntensityd(MapTransform):
    def __init__(self, keys, subtrahend=0.0, divisor=None, nonzero=True):
        super().__init__(keys)
        self.subtrahend = subtrahend
        self.divisor = divisor
        self.nonzero = nonzero

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            image = d[key]
            for i in range(image.shape[-1]):
                slice_ = image[..., i]
                if self.nonzero:
                    mask = slice_ > 0
                    if np.any(mask):
                        if self.subtrahend is None:
                            slice_[mask] = slice_[mask] - slice_[mask].mean()
                        else:
                            slice_[mask] = slice_[mask] - self.subtrahend

                        if self.divisor is None:
                            slice_[mask] /= slice_[mask].std()
                        else:
                            slice_[mask] /= self.divisor

                else:
                    if self.subtrahend is None:
                        slice_ = slice_ - slice_.mean()
                    else:
                        slice_ = slice_ - self.subtrahend

                    if self.divisor is None:
                        slice_ /= slice_.std()
                    else:
                        slice_ /= self.divisor

                image[..., i] = slice_
            d[key] = image
        return d


class FetalTestData:
    def __init__(self, test_data_paths, img_size=256):
        self.test_data_paths = test_data_paths
        self.img_size = img_size

    def transformations(self):
        test_transforms_list = [
            tr.LoadImaged(keys=["image"]),
            tr.EnsureChannelFirstd(keys=["image"]),
            tr.Spacingd(keys="image", pixdim=(1.0, 1.0, -1.0), mode="bilinear", padding_mode="zeros"),
            SliceWiseNormalizeIntensityd(keys=["image"], subtrahend=0.0, divisor=None, nonzero=True),
        ]
        return test_transforms_list

    def load_data(self):
        test_transforms_list = self.transformations()
        test_images = sorted(glob(os.path.join(self.test_data_paths, "*.nii.gz")))

        test_files = [{"image": image_name} for image_name in test_images]

        test_dataset = Dataset(data=test_files, transform=tr.Compose(test_transforms_list))
        test_dataloader = DataLoader(test_dataset,
                                     batch_size=1,
                                     num_workers=0)

        return test_dataloader, test_transforms_list


def _load_model_weights(model, saved_model_path, device, n_gpu):
    """Load Fetal-BET weights saved with or without DataParallel wrapping."""
    state_dict = torch.load(saved_model_path, map_location=device)

    if n_gpu > 1:
        model = torch.nn.DataParallel(model)
        model.to(device)
    else:
        model.to(device)
        # Checkpoints from multi-GPU training use a leading 'module.' prefix.
        if any(key.startswith("module.") for key in state_dict):
            state_dict = {key[len("module."):]: value for key, value in state_dict.items()}

    model.load_state_dict(state_dict)
    return model


def inference(args):
    model = AttentionUnet(
        spatial_dims=2,
        in_channels=1,
        out_channels=2,
        channels=(64, 128, 256, 512, 1024),
        strides=(2, 2, 2, 2),
        kernel_size=3,
        up_kernel_size=3,
        dropout=0.15,
    )

    device = args.device
    model = _load_model_weights(model, args.saved_model_path, device, args.n_gpu)
    model.eval()

    fetal_test_data = FetalTestData(args.data_path)
    test_dataloader, test_org_transforms_list = fetal_test_data.load_data()

    inferer = SliceInferer(
        roi_size=(256, 256),
        spatial_dim=2,
        sw_batch_size=4,
        overlap=0.50,
        progress=False
    )

    # Use threshold instead of argmax if provided
    if args.threshold is not None:
        # Custom transform to select brain class (channel 1) after threshold
        class SelectBrainChannel(tr.MapTransform):
            def __call__(self, data):
                d = dict(data)
                for key in self.keys:
                    # After threshold, shape is [B, 2, H, W, D] or [2, H, W, D]
                    # We want only the brain class (index 1)
                    if d[key].shape[0] == 2:  # [2, H, W, D]
                        d[key] = d[key][1:2]  # Keep dims: [1, H, W, D]
                    elif len(d[key].shape) == 5 and d[key].shape[1] == 2:  # [B, 2, H, W, D]
                        d[key] = d[key][:, 1:2]  # [B, 1, H, W, D]
                return d
        
        post_transforms = tr.Compose([
            tr.Invertd(
                keys="pred",
                transform=tr.Compose(test_org_transforms_list),
                orig_keys="image",
                meta_keys="pred_meta_dict",
                orig_meta_keys="image_meta_dict",
                meta_key_postfix="meta_dict",
                nearest_interp=False,
                to_tensor=True,
            ),
            tr.Activationsd(keys="pred", softmax=True),
            tr.AsDiscreted(keys="pred", threshold=args.threshold, to_onehot=None),
            SelectBrainChannel(keys=["pred"]),
            SaveImaged(keys="pred", meta_keys="pred_meta_dict", output_dir=args.save_path, print_log=False,
                       separate_folder=False, output_postfix="predicted_mask", resample=False),
        ]
        )
    else:
        post_transforms = tr.Compose([
            tr.Invertd(
                keys="pred",
                transform=tr.Compose(test_org_transforms_list),
                orig_keys="image",
                meta_keys="pred_meta_dict",
                orig_meta_keys="image_meta_dict",
                meta_key_postfix="meta_dict",
                nearest_interp=False,
                to_tensor=True,
            ),
            tr.Activationsd(keys="pred", softmax=True),
            tr.AsDiscreted(keys="pred", argmax=True, to_onehot=None),
            SaveImaged(keys="pred", meta_keys="pred_meta_dict", output_dir=args.save_path, print_log=False,
                       separate_folder=False, output_postfix="predicted_mask", resample=False),
        ]
        )
    print('here1')
    print(len(test_dataloader))
    print(args.data_path)
    with torch.no_grad():
        for i, test_data in enumerate(tqdm(test_dataloader, desc="Inference")):
            test_inputs = test_data["image"].to(device)
            test_data["pred"] = inferer(test_inputs, model)
            test_data = [post_transforms(i) for i in decollate_batch(test_data)]

    print('Process completed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--n_gpu',
                        type=int,
                        default=2,
                        help='total gpu')

    parser.add_argument('--deterministic',
                        type=int,
                        default=1,
                        help='whether use deterministic training')

    parser.add_argument('--seed',
                        type=int,
                        default=1234,
                        help='random seed')

    parser.add_argument('--device',
                        type=str,
                        default=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                        help='what device to use')

    parser.add_argument('--saved_model_path',
                        type=str,
                        default="/path/in/container/src/saved_models/AttUNet.pth",
                        help='path to the saved model')

    parser.add_argument('--data_path',
                        type=str,
                        default="../../dataset/f0832s1/",
                        help='path to the test data')

    parser.add_argument('--save_path',
                        type=str,
                        default='../../dataset/f0832s1/prediction',
                        help='path to save the out')

    parser.add_argument('--threshold',
                        type=float,
                        default=None,
                        help='probability threshold for brain class (default: None, uses argmax). Lower values (e.g., 0.3) include more voxels.')

    args = parser.parse_args()

    if args.deterministic:
        set_determinism(seed=12345)
    else:
        set_determinism(seed=None)

    inference(args)
