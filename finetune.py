import pytorch_lightning as pl
from omegaconf import OmegaConf
from nemo.collections.asr.models import EncDecCTCModelBPE
from nemo.core.config import hydra_runner
from nemo.utils import logging

@hydra_runner(config_path="../configs", config_name="conformer_ctc_bpe")
def main(cfg):
    logging.info(f'Hydra config: {OmegaConf.to_yaml(cfg)}')

    # Load pre-trained model
    if cfg.model.get('pretrained_model_path', None):
        logging.info(f"Restoring model from {cfg.model.pretrained_model_path}")
        asr_model = EncDecCTCModelBPE.restore_from(cfg.model.pretrained_model_path)
    else:
        logging.error("pretrained_model_path must be specified for fine-tuning")
        return

    # Update config for fine-tuning (e.g., change learning rate, freeze encoder)
    asr_model.setup_training_data(train_data_config=cfg.model.train_ds)
    asr_model.setup_validation_data(val_data_config=cfg.model.validation_ds)
    
    if cfg.model.get('freeze_encoder', False):
        logging.info("Freezing encoder")
        asr_model.encoder.freeze()

    trainer = pl.Trainer(**cfg.trainer)
    trainer.fit(asr_model)

if __name__ == '__main__':
    main()
