from pathlib import Path
import typing

import h5py
import torch
import pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms
from torch.nn import functional


class BioMasstersDataset(Dataset):
    h5_folder = 'HDF'
    h5_filename = 'Data.h5'
    csv_filename = 'meta.csv'
    guide_normalizer_path = 'stats.pt'

    def __init__(
            self,
            path: str = './data/BioMassters/',  # Could be changed to your dataset path
            phase: str = 'train',
            splitting_mode: str = 'Blind',  # All experiments are done with 'Blind' mode
            scaling_factor: int = 8,
            normalize_guides: bool = False,
            normalize_target: bool = False,
            remove_from_train_set: list = None,
            converter: typing.Callable = None,
            **kwargs,
    ):
        super().__init__()
        phase = phase.capitalize()
        splitting_mode = splitting_mode.capitalize()

        assert phase in ['Train', 'Validation', 'Test'], \
            'DATASET: phase must be one of ["Train", "Validation", "Test"]'
        assert splitting_mode in ['Blind', 'Contamination', 'Safe'], \
            'DATASET: splitting_mode must be one of ["Blind", "Contamination", "Safe"]'

        self.path = Path(path)
        self.phase = phase
        self.scaling_factor = scaling_factor
        self.converter = converter
        if remove_from_train_set is None:
            remove_from_train_set = []

        # Preparing the dataset
        h5_path = self.path / self.h5_folder / self.h5_filename
        self.data = h5py.File(h5_path, 'r')
        df = pd.read_csv(self.path / self.h5_folder / self.csv_filename, index_col=0)
        df_in_phase = df[df[f'{splitting_mode}Phase'] == self.phase.capitalize()]

        # Further Filtering the train set if needed
        assert len(remove_from_train_set) == 0 or splitting_mode != 'Blind', \
            'splitting_mode = "Blind" does not support the train set filters.'

        df_columns = df_in_phase.columns
        for key in remove_from_train_set:
            assert key in df_columns, f'{key} not in {df_columns}!'
            df_in_phase = df_in_phase[~df_in_phase[key]]

        self.df = df_in_phase.reset_index(names='h5_index')

        # Transformations
        self.guide_transform = None
        self.target_normalizer = None

        if normalize_guides or normalize_target:
            whole_stats = torch.load(self.path / self.h5_folder / self.guide_normalizer_path)
            stats = whole_stats[splitting_mode]

            if normalize_guides:
                self.guide_transform = transforms.Normalize(mean=stats['Guides']['mean'], std=stats['Guides']['std'])

            if normalize_target:
                self.target_normalizer = transforms.Normalize(mean=stats['Target']['mean'], std=stats['Target']['std'])

    def __len__(self) -> int:
        return self.df.shape[0]

    def __getitem__(self, index: int) -> typing.Dict[str, torch.Tensor]:
        """
        :param index: (int) in between [0, len(dataset) - 1]
        :return: (dict)
            - Source (Tensor) [L, h, w]
            - Target (Tensor) [L, H, W]
            - Guides (Tensor) [C, H, W]
        """
        h5_index = self.df.loc[index, 'h5_index']
        out = self.index_to_raw_sample(h5_index)
        if self.target_normalizer is not None:
            out['Target'] = self.target_normalizer(out['Target'])

        out['Source'] = self.down_sampling(out['Target'], self.scaling_factor)
        if self.guide_transform is not None:
            out['Guides'] = self.guide_transform(out['Guides'])

        if self.converter is not None:
            out = self.converter(out)

        return out

    @staticmethod
    @torch.no_grad()
    def down_sampling(target: torch.Tensor, scaling_factor: int) -> torch.Tensor:
        return functional.avg_pool2d(target, (scaling_factor, scaling_factor))

    @torch.no_grad()
    def index_to_raw_sample(self, index: int) -> dict:
        s1_11 = torch.from_numpy(self.data['S1_11'][index]).float()
        s2_11 = torch.from_numpy(self.data['S2_11'][index]).float()
        guides = torch.cat([s1_11, s2_11], dim=0)
        return {
            'Target': torch.from_numpy(self.data['Biomass'][index]).float(),
            'Guides': guides,
        }


if __name__ == '__main__':  # For testing purposes
    dataset = BioMasstersDataset(
        phase='Train',
        normalize_guides=True,
        normalize_target=True,
    )
    print(len(dataset))
    sample = dataset[0]
    for k, v in sample.items():
        print(f'{k}: {v.shape} {v.mean(dim=(-2, -1)).tolist()}')

    del dataset
    print('EOF')
