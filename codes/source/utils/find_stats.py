from os import cpu_count
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


def from_dataset_to_loader(
        dataset: Dataset,
        batch_size: int = None,
        num_workers: int = None,
) -> DataLoader:
    if num_workers is None:
        num_workers = cpu_count()

    if batch_size is None:
        batch_size = num_workers

    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)


@torch.no_grad()
def find_statistics(
        loader: DataLoader,
        num_channel: int, key: str,
        min_limit: float = None,
        max_limit: float = None,
) -> dict:
    summation = torch.zeros(num_channel)
    square_summation = torch.zeros(num_channel)

    max_value = torch.empty(num_channel).fill_(-float('Inf'))
    min_value = torch.empty(num_channel).fill_(+float('Inf'))

    num_pixel = 0
    transform = lambda x: x
    if min_limit is not None:
        if max_limit is not None:
            transform = lambda x: x.clamp(min=min_limit, max=max_limit)

        else:
            transform = lambda x: x.clamp(min=min_limit)

    elif max_limit is not None:
        transform = lambda x: x.clamp(max=max_limit)

    for batch in tqdm(loader):  # noqa
        input_images = batch[key]  # [B, C, H, W]
        input_images = transform(input_images)

        num_pixel += input_images[:, 0].numel()
        summation += input_images.sum(dim=(0, 2, 3))
        square_summation += input_images.pow(2).sum(dim=(0, 2, 3))

        max_value = torch.maximum(input_images.amax(dim=(0, 2, 3)), max_value)
        min_value = torch.minimum(input_images.amin(dim=(0, 2, 3)), min_value)

    mean = summation / num_pixel
    return {
        'min': min_value,
        'max': max_value,
        'mean': mean,
        'std': ((square_summation / num_pixel) - (mean ** 2)) ** 0.5
    }
