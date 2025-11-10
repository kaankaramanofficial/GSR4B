import torch
from torch.nn import functional
from source.external.utae import UTAE


class UTAE_Net(torch.nn.Module):
    def __init__(
            self,
            source_channels: int = 1,
            guides_channels: int = 15,
            target_channels: int = 1,
            use_source: bool = False,
    ):
        super().__init__()
        input_channels = guides_channels
        if use_source:
            input_channels += source_channels

        self.network = UTAE(input_dim=input_channels, out_conv=[32, target_channels])
        self.use_source = use_source

    def forward(self, source: torch.Tensor, guides: torch.Tensor) -> torch.Tensor:
        network_inputs = guides
        if self.use_source:
            interpolated_source = functional.interpolate(
                source,
                guides.shape[-1],
                mode='bilinear',
                align_corners=True,
            )
            network_inputs = torch.cat((interpolated_source, guides), dim=1)

        temporal_steps = torch.ones(size=[guides.shape[0], 1], dtype=torch.long, device=guides.device)
        predicted_image = self.network(network_inputs[:, None, ...], temporal_steps)
        return predicted_image


if __name__ == '__main__':
    x1 = torch.randn((4, 1, 32, 32))
    x2 = torch.randn((4, 15, 256, 256))
    model = UTAE_Net(1, 15, use_source=True)
    x3 = model(x1, x2)
    print(f'{x3.shape=}\t{x3.min()=}\t{x3.max()=}')
