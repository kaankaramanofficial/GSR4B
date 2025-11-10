import torch
import lightning.pytorch as pl
from torchmetrics import MetricCollection
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError
from torch.optim.lr_scheduler import ReduceLROnPlateau


class Experiment(pl.LightningModule):
    monitoring_score = 'NegMSE'

    def __init__(
            self,
            network: torch.nn.Module,
            loss: torch.nn.Module,
            learning_rate: float = 1e-3,
            patience_epoch: int = 10,
            weight_decay: float = 1e-5,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['network', 'loss'])

        # Necessary Parameters
        self.network = network
        self.loss = loss

        # Optional Parameters
        self.learning_rate = learning_rate
        self.patience_epoch = patience_epoch
        self.weight_decay = weight_decay

        # Fixed Scores
        score_collection = MetricCollection({
            'PSNR': PeakSignalNoiseRatio(),
            'SSIM': StructuralSimilarityIndexMeasure(),
            'MAE': MeanAbsoluteError(),
            'RMSE': MeanSquaredError(squared=False),
            'NegMSE': -MeanSquaredError(squared=True),  # used for early stopping & lr adjustment
        })

        # Initializations
        self.train_scores = score_collection.clone(f'Train/')
        self.validation_scores = score_collection.clone(f'Validation/')
        self.test_scores = score_collection.clone(f'Test/')

        self._best_score = -float('Inf')
        self._loss_values = {k: [] for k in ['Train', 'Validation']}

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': ReduceLROnPlateau(
                    optimizer=optimizer,
                    mode='max',
                    patience=self.patience_epoch
                ),
                'monitor': 'BestScore/Current',
                'frequency': self.trainer.check_val_every_n_epoch,
            },
        }

    def forward(self, batch: dict) -> torch.Tensor:
        return self.network(source=batch['Source'], guides=batch['Guides'])

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        outputs = self(batch)
        loss = self.loss(outputs, batch['Target'])
        with torch.no_grad():
            self._loss_values['Train'].append(loss.detach().to('cpu').item())
            self.train_scores.update(
                preds=outputs.detach().clone(),
                target=batch['Target'].detach().clone()
            )

        return loss

    def on_train_epoch_end(self) -> None:
        score_values = self.train_scores.compute()
        self.log_dict(score_values.copy())
        self.train_scores.reset()

        avg_loss = sum(self._loss_values['Train']) / len(self._loss_values['Train'])
        self.log('Train/AvgLoss', avg_loss)
        self._loss_values['Train'] = []

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        outputs = self(batch)
        loss = self.loss(outputs, batch['Target'])
        self.validation_scores.update(
            preds=outputs.detach().clone(),
            target=batch['Target'].detach().clone()
        )
        self._loss_values['Validation'].append(loss.detach().to('cpu').item())

    def on_validation_epoch_end(self) -> None:
        modified_dict = self.validation_scores.compute().copy()
        self.validation_scores.reset()

        avg_loss = sum(self._loss_values['Validation']) / len(self._loss_values['Validation'])
        modified_dict['Validation/AvgLoss'] = avg_loss
        self._loss_values['Validation'] = []

        current_score = modified_dict[f'Validation/{self.monitoring_score}']
        self._best_score = max(self._best_score, current_score)

        modified_dict['BestScore/Current'] = current_score
        modified_dict['BestScore/Best'] = self._best_score

        self.log_dict(modified_dict)

    def test_step(self, batch: dict, batch_idx: int) -> None:
        outputs = self(batch)
        self.test_scores.update(
            preds=outputs.detach().clone(),
            target=batch['Target'].detach().clone()
        )

    def on_test_epoch_end(self) -> None:
        score_values = self.test_scores.compute().copy()
        self.log_dict(score_values)
        self.test_scores.reset()


if __name__ == "__main__":
    from source.biomassters import BioMasstersDataset as Dataset
    from source.loader import DataModule
    from source.models import UTAE_Net

    dm = DataModule(
        dataset=Dataset,
        batch_size=4,
        num_cpu=16,
        dataset_args={
            'path': './data/BioMassters/',
            'scaling_factor': 8,
        },
    )

    experiment = Experiment(
        network=UTAE_Net(),
        loss=torch.nn.L1Loss(),
    )
