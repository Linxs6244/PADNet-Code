import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_
from torch import Tensor
import matplotlib.pyplot as plt

adaptive_filter=True

class Adaptive_Spectral_Block_att1(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.complex_weight_high = nn.Parameter(torch.randn(dim, 2, dtype=torch.float32) * 0.02)
        self.complex_weight = nn.Parameter(torch.randn(dim, 2, dtype=torch.float32) * 0.02)

        trunc_normal_(self.complex_weight_high, std=.02)
        trunc_normal_(self.complex_weight, std=.02)
        self.threshold_param = nn.Parameter(torch.rand(1))

        self.conv_1 = nn.Sequential(
            nn.Conv2d(in_channels=dim,out_channels=dim,kernel_size=3,stride=1,padding=1,bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(),
            nn.Conv2d(in_channels=dim,out_channels=dim,kernel_size=1,stride=1,padding=0,bias=False)
        )

    def create_adaptive_high_freq_mask(self, x_fft):
        B, C, H, W = x_fft.shape

        # Calculate energy in the frequency domain
        energy = torch.abs(x_fft).pow(2)  # Sum over channel dimension C [8,16,64,64]

        # Flatten energy across H and W dimensions and then compute median.
        flat_energy = energy.view(B,C, -1)  # Flattening H and W into a single dimension # [8,16,4096]
        median_energy = flat_energy.median(dim=2, keepdim=True)[0]  # Compute median # [8,16,1]
        median_energy = median_energy.view(B, C, 1, 1)  # Reshape to match original dimensions # [8,16,1,1]

        # Normalize energy
        normalized_energy = energy / (median_energy + 1e-6) # [8,16,64,64]

        # Create the adaptive mask
        adaptive_mask = ((normalized_energy > self.threshold_param).float() - self.threshold_param).detach() + self.threshold_param
        # adaptive_mask = adaptive_mask.unsqueeze(1)  # Add channel dimension back

        return adaptive_mask

    def forward(self, x_in):
        B, C, H, W = x_in.shape

        dtype = x_in.dtype
        x = x_in.to(torch.float32)

        # Apply 2D FFT along the spatial dimensions H and W
        x_fft = torch.fft.fft2(x, dim=(-2, -1), norm='ortho')
        # weight = torch.view_as_complex(self.complex_weight)
        # x_weighted = x_fft * weight.unsqueeze(-1).unsqueeze(-1)  # Broadcast weight across H and W # [8,16,64,64]

        if adaptive_filter:
            # Adaptive High Frequency Mask (applied along spatial dimensions)
            freq_mask = self.create_adaptive_high_freq_mask(x_fft) # [freq]
            x_masked = x_fft * freq_mask.to(x.device)

            # weight_high = torch.view_as_complex(self.complex_weight_high)
            # x_weighted2 = x_masked * weight_high.unsqueeze(-1).unsqueeze(-1)  # Broadcast weight across H and W
            #
            # x_weighted += x_weighted2

        # Apply Inverse 2D FFT
        x = torch.fft.ifft2(x_masked, dim=(-2, -1), norm='ortho')

        x = x.to(dtype)
        x = x.view(B, C, H, W)  # Reshape back to original shape
        high_freq_spatial = self.conv_1(x)
        attention_map = torch.sigmoid(high_freq_spatial)

        return attention_map

