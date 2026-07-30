import os
import sys
import pathlib
from glob import glob
import argparse

import torch
import lightning.pytorch as pl
from lightning.pytorch.loggers import WandbLogger, TensorBoardLogger, CSVLogger  # noqa
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor

sys.path.append(str(pathlib.Path().resolve()))
sys.path.append('../')
import source


DEBUG = False
IS_CLUSTER = True


def create_folder(*names) -> str:
    path = os.path.join(*names)
    if not os.path.exists(path):
        os.mkdir(path)

    return str(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ExperimentName', type=str, default='Exp1')
    parser.add_argument('--WandProject', type=str, default='None')  # Rename your project
    parser.add_argument('--WandbEntity', type=str, default='Username')  # Replace 'Username'
    parser.add_argument('--WandbTags', type=str, nargs='+', default=['Default'])
    parser.add_argument('--BatchSize', type=int, default=16)
    parser.add_argument('--NumCpu', type=int, default=8)
    parser.add_argument('--ExperimentPath', type=str, default='./Experiments/')
    parser.add_argument('--DatasetPath', type=str, default='./data/Biomassters/')
    parser.add_argument('--ScalingFactor', type=int, default=8)
    parser.add_argument('--SplittingMode', type=str, default='Blind')
    args = vars(parser.parse_args())

    torch.set_float32_matmul_precision('medium')
    pl.seed_everything(42, workers=True)

    exp_path = create_folder(args['ExperimentPath'])
    exp_path = create_folder(exp_path, args['WandProject'])
    exp_path = create_folder(exp_path, args['ExperimentName'])

    loggers = []
    if args['WandProject'] != 'None':
        wandb_logger = WandbLogger(
            save_dir=create_folder(exp_path, 'wandb'),
            entity=args['WandbEntity'],
            name=args['ExperimentName'],
            project=args['WandProject'],
            tags=args['WandbTags'],
        )
        wandb_logger.experiment.config.update(args)
        loggers.append(wandb_logger)

    tensorboard_logger = TensorBoardLogger(
        save_dir=create_folder(exp_path, 'tensorboard'),
        name=args['ExperimentName'],
    )
    loggers.append(tensorboard_logger)
    csv_logger = CSVLogger(
        save_dir=create_folder(exp_path, 'csv'),
        name=args['ExperimentName'],
    )
    loggers.append(csv_logger)

    model_checkpoint = ModelCheckpoint(
        dirpath=create_folder(exp_path, 'checkpoints'),
        save_top_k=1,
        monitor='BestScore/Current',
        mode='max',
        filename='StoppingScore{BestScore/Current:.3f}_Epoch{epoch}',  # Check for best model!
        auto_insert_metric_name=False,
    )

    early_stopping = EarlyStopping(
        monitor='BestScore/Current',
        min_delta=0.0,
        patience=10,
        mode='max',
    )

    learning_rate_monitor = LearningRateMonitor(
        logging_interval='step',
    )

    trainer = pl.Trainer(
        default_root_dir=exp_path,
        logger=loggers,
        callbacks=[model_checkpoint, learning_rate_monitor, early_stopping],
        enable_progress_bar=IS_CLUSTER,

        # Fixed limits
        max_epochs=-1,
        max_time={'days': 6, 'hours': 23},  # less than a week

        # Debugging
        detect_anomaly=False,  # True for debugging | False for faster runs
        deterministic=False,  # True for Reproducibility | False for faster runs
        num_sanity_val_steps=0,  # 0 for standard run | -1 for checking all validation set | 2 for debug
        # overfit_batches=5,  # Default = 0
        profiler='simple',
        # accumulate_grad_batches=1,
        # accelerator='cpu',
    )

    data_module = source.DataModule(
        dataset=source.BioMasstersDataset,
        dataset_args={
            'path': args['DatasetPath'],
            'scaling_factor': args['ScalingFactor'],
            'splitting_mode': args['SplittingMode'],
            'normalize_guides': True,
            'normalize_target': True,
        },
        batch_size=args['BatchSize'],
        num_cpu=args['NumCpu'],
        is_debug=DEBUG,
    )

    experiment = source.Experiment(
        network=source.UTAE_Net(
            source_channels=1,
            guides_channels=15,
            target_channels=1,
            use_source=False,
        ),
        loss=torch.nn.MSELoss(),
    )

    # Training
    trainer.fit(model=experiment, datamodule=data_module)

    # Testing
    model_paths = glob(os.path.join(exp_path, 'checkpoints', '*.ckpt'))
    model_paths.sort()
    best_model_path = model_paths[-1]  # One with the best score --> Check naming of the models
    trainer.test(model=experiment, datamodule=data_module, ckpt_path=best_model_path)
