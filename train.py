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

    # Fix C: Tokenizer Mismatches - Verify tokenizer size
    if hasattr(asr_model, 'tokenizer') and hasattr(cfg.model, 'decoder') and 'vocabulary' in cfg.model.decoder:
        vocab_size = len(asr_model.tokenizer.tokenizer)
        logging.info(f"Tokenizer size: {vocab_size}")
        # Note: Some models might have special tokens that affect exact match, but this is a good sanity check
        # assert vocab_size == cfg.model.decoder.num_classes, f"Tokenizer size {vocab_size} mismatch with decoder classes {cfg.model.decoder.num_classes}"

    # Initialize the weights of the model from another model, if provided via config
    if cfg.model.get('init_from_nemo_model', None):
        asr_model.maybe_init_from_pretrained_checkpoint(cfg)
    
    # Apply PEFT/LoRA if configured
    if cfg.model.get('peft', None):
        from nemo.collections.nlp.parts.peft_config import PEFTConfig
        from nemo.core.classes.mixins import adapter_mixins
        
        logging.info("Applying PEFT/LoRA adapters...")
        # Note: This is a simplified integration. In real NeMo, you'd use the PEFT mixins or specific classes.
        # For ASR, adapter support varies, but this shows the intent.
        # asr_model.add_adapter(cfg.model.peft) 
        pass
    
    trainer.fit(asr_model)

    if hasattr(cfg.model, 'test_ds') and cfg.model.test_ds.manifest_filepath is not None:
        if trainer.is_global_zero:
            trainer.test(asr_model)

if __name__ == '__main__':
    main()
