import typing

import torch
from torch import nn
from torch.nn import functional


class Gauss(nn.Module):
    def __init__(self, mean: float = 0.0, std: float = 1.0):
        super().__init__()
        self.mean = mean
        variance = std ** 2
        self.exponent_multiplier: float = -0.5 / variance
        self.main_multiplier: float = (2.0 * torch.pi * variance) ** -0.5

    @torch.no_grad()
    def forward(self, locations: torch.Tensor) -> torch.Tensor:
        exponent_term = ((locations - self.mean) ** 2.0) * self.exponent_multiplier
        return torch.exp(exponent_term) * self.main_multiplier


class JointBilateralUpsampling(nn.Module):
    def __init__(
            self,
            # Information of the data | Source image size: [1, H/sf, W/sf]
            scaling_factor: int = 8,
            guide_images_size: typing.Tuple[int, int, int] = (15, 256, 256),

            # Hyperparameters of the model | default values are taken from the paper
            support_radius: int = 2,  # Support Diameter = (2 * r) + 1
            spatial_std: float = 0.5,  # domain = spatial (according to the paper)
            range_std: float = 0.1,
    ):
        super().__init__()
        self.scaling_factor = scaling_factor

        # keeping the hyperparameters
        self.support_radius = support_radius
        self.spatial_std = spatial_std
        self.range_std = range_std

        # Defining the fixed spatial kernel values
        spatial_gauss = Gauss(std=self.spatial_std)
        support_diameter = int((self.support_radius * 2) + 1)

        spatial_locations_1d = torch.linspace(-support_radius, support_radius, support_diameter)  # Shape: [R]
        spatial_grids = torch.meshgrid(spatial_locations_1d, spatial_locations_1d, indexing='ij')  # len(List) = 2
        spatial_locations_2d = torch.stack(spatial_grids, dim=-1)  # Shape: [R, R, 2] | create new dim
        spatial_l2_distances = torch.norm(spatial_locations_2d, dim=-1)  # Shape: [R, R] | default = fro-norm
        spatial_l2_distances_flatten = spatial_l2_distances.flatten()  # Shape: [R*R]
        spatial_kernel_flatten = spatial_gauss(spatial_l2_distances_flatten)  # Shape: [R*R]
        spatial_out = spatial_kernel_flatten[None, None, None, ...].contiguous()  # Shape: [1, 1, 1, R*R]
        self.register_buffer('spatial_out', spatial_out)  # useful when moving the model into another device

        # Defining the helper functions and variables
        self.num_guide_channels, self.height_hr, self.width_hr = guide_images_size  # dtype = int | no need for buffer
        self.unfold = nn.Unfold(
            kernel_size=(self.height_hr, self.width_hr),
            padding=self.support_radius * self.scaling_factor,  # Sparse Sampling for the guide images
            stride=self.scaling_factor,
        )  # nn.Module | use it for guides and HR source images
        self.range_gauss = Gauss(std=self.range_std)  # nn.Module | gives PDF values for given location

    @torch.no_grad()
    def forward(
            self,
            source: torch.Tensor,  # Shape: [B, 1, h, w] = [B, 1, H/sf, W/sf]
            guides: torch.Tensor,  # Shape: [B, C, H, W]
    ) -> torch.Tensor:  # Output Shape: [B, 1, H, W]
        guides_cloned = guides.clone().detach()  # Shape: [B, C, H, W] | new copy of the tensor
        guides_flatten = guides_cloned.flatten(start_dim=2)[..., None]  # Shape: [B, C, H*W, 1]
        guides_folded = guides_cloned.flatten(end_dim=1)[:, None]  # Shape: [B*C, 1, H, W]
        guides_unfolded = self.unfold(guides_folded)  # Output Shape: [B*C, 1, H*W, R*R]
        guides_shifted = guides_unfolded.unflatten(0, (-1, self.num_guide_channels))  # Output Shape: [B, C, H*W, R*R]
        difference_flatten = guides_flatten - guides_shifted  # Shape: [B, C, H*W, R*R]
        difference_l2_flatten = torch.norm(difference_flatten, dim=1, keepdim=True)  # Shape: [B, 1, H*W, R*R]
        range_out = self.range_gauss(difference_l2_flatten)  # Shape: [B, 1, H*W, R*R]

        source_upsampled = functional.interpolate(
            input=source,  # Shape: [B, 1, h, w]
            scale_factor=(self.scaling_factor, self.scaling_factor),
            mode='nearest',  # gives the same value for fractional pixels
        )  # Output Shape: [B, 1, H, W] = [B, 1, sf*h, sf*w]
        source_out = self.unfold(source_upsampled)[:, None]  # Shape: [B, 1, H*W, R*R]

        normalizer_terms = self.spatial_out * range_out  # Shape: [B, 1, H*W, R*R] | k_p in the paper
        summation_terms = source_out * normalizer_terms  # Shape: [B, 1, H*W, R*R]
        prediction_flatten = summation_terms.sum(dim=-1) / normalizer_terms.sum(dim=-1)
        return prediction_flatten.unflatten(2, (self.height_hr, self.width_hr))


def test_gaussian() -> bool:
    from scipy.stats import multivariate_normal as gauss

    x = torch.randn((10, ))
    gauss2 = Gauss()
    out = torch.from_numpy(gauss.pdf(x, mean=0, cov=1)).to(torch.float32)
    out2 = gauss2(x)
    return torch.allclose(out, out2)


def test_jbu() -> bool:
    from source.biomassters import BioMasstersDataset
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    # Initializing the objects
    dataset = BioMasstersDataset(
        normalize_guides=True,
        normalize_target=True,
        phase='test',
    )
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    batch_size = 4
    jbu = JointBilateralUpsampling()
    jbu.to(device)

    # Single image case
    sample = dataset[50]
    source_image = sample['Source'][None, ...].to(device)  # Shape: [1, 1, h, w]
    guide_images = sample['Guides'][None, ...].to(device)  # Shape: [1, C, H, W]
    single_prediction_image = jbu(source_image, guide_images)

    source_batch = source_image.repeat(batch_size, 1, 1, 1)
    guide_batch = guide_images.repeat(batch_size, 1, 1, 1)
    batch_prediction = single_prediction_image.repeat(batch_size, 1, 1, 1)
    batch_prediction_in_jbu = jbu(source_batch, guide_batch)
    print(f'Batch Version is working consistently: {torch.allclose(batch_prediction, batch_prediction_in_jbu)}')

    # Test for the whole dataset
    print('The whole dataset is feeding into the jbu method.')
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    for data in tqdm(loader):
        prediction_batch = jbu(data['Source'].to(device), data['Guides'].to(device))

    return True


def validation_with_hyperparameters(**kwargs) -> None:
    jbu = JointBilateralUpsampling(**kwargs)


if __name__ == '__main__':
    print(f'The test for JBU is passed: {test_jbu()}')
    print(f'The test for Gaussian is passed: {test_gaussian()}')
