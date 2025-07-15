from typing import Optional
import pytorch_lightning as pl
from omegaconf import OmegaConf, DictConfig
from nemo.collections.asr.models import EncDecCTCModelBPE
from nemo.core.config import hydra_runner
from nemo.utils import logging
from nemo.utils.exp_manager import exp_manager

@hydra_runner(config_path="../configs", config_name="conformer_ctc_bpe")
def main(cfg: DictConfig) -> None:
    """
    Main training function for NeMo ASR models.
    
    Args:
        cfg: Hydra configuration object
    """
    logging.info(f'Hydra config: {OmegaConf.to_yaml(cfg)}')

    trainer: pl.Trainer = pl.Trainer(**cfg.trainer)
    exp_manager(trainer, cfg.get("exp_manager", None))
    
    asr_model: EncDecCTCModelBPE = EncDecCTCModelBPE(cfg=cfg.model, trainer=trainer)

    # Initialize the weights of the model from another model, if provided via config
    if cfg.model.get('init_from_nemo_model', None):
        asr_model.maybe_init_from_pretrained_checkpoint(cfg)
    
    trainer.fit(asr_model)

    if hasattr(cfg.model, 'test_ds') and cfg.model.test_ds.manifest_filepath is not None:
        if trainer.is_global_zero:
            trainer.test(asr_model)

if __name__ == '__main__':
    main()
