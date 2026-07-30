from typing import Callable

import lightning.pytorch as pl
from torch.utils.data import DataLoader


class DataModule(pl.LightningDataModule):
    def __init__(
            self,
            dataset: Callable,
            batch_size: int,
            num_cpu: int = 0,
            dataset_args: dict = None,
            train_transform: Callable = None,
            validation_transform: Callable = None,
            test_transform: Callable = None,
            is_debug: bool = False,
            **kwargs,
    ):
        super().__init__()
        self.dataset = dataset
        self.dataset_args = dataset_args if dataset_args is not None else {}
        self.batch_size = batch_size
        self.num_cpu = num_cpu
        self.train_transform = train_transform
        self.validation_transform = validation_transform
        self.test_transform = test_transform
        self.is_debug = is_debug

        self._train = None
        self._validation = None
        self._test = None

    def setup(self, stage: str = 'fit') -> None:
        if stage in ['fit', 'tune']:  # Needs the training phase
            self._train = self.dataset(
                **self.dataset_args,
                phase='train',
                transform=self.train_transform,
            )

        if stage in ['fit', 'tune', 'validate']:  # Needs the validation phase --> Not "elif"!
            self._validation = self.dataset(
                **self.dataset_args,
                phase='validation',
                transform=self.validation_transform,
            )

        elif stage in ['test', 'predict']:  # Needs the testing phase
            self._test = self.dataset(
                **self.dataset_args,
                phase='test',
                transform=self.test_transform,
            )

        else:  # See: https://pytorch-lightning.readthedocs.io/en/stable/common/trainer.html
            raise NotImplementedError('Unknown stage: {}'.format(stage))

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self._train,
            self.batch_size,
            shuffle=not self.is_debug,
            num_workers=self.num_cpu,
            persistent_workers=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self._validation,
            self.batch_size,
            shuffle=False,
            num_workers=self.num_cpu,
            persistent_workers=True,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self._test,
            self.batch_size,
            shuffle=False,
            num_workers=self.num_cpu,
            persistent_workers=True,
        )

    def predict_dataloader(self) -> DataLoader:
        return self.test_dataloader()


if __name__ == '__main__':
    from source.biomassters import BioMasstersDataset as Dataset
    dm = DataModule(
        dataset=Dataset,
        batch_size=8,
        num_cpu=12,
        dataset_args={
            'path': './data/BioMassters/',
            'scaling_factor': 8,
        },
    )
    dm.setup()
    dl = dm.train_dataloader()
    for batch in dl:
        for k, v in batch.items():
            print(k, v.shape)

        break

    print('EOF')
