import argparse
from typing import Dict, Any
import pytorch_lightning as pl
from nemo.collections.asr.models import EncDecCTCModelBPE
from nemo.utils import logging

def evaluate_model(model_path: str, manifest_path: str, batch_size: int = 32) -> None:
    """
    Evaluate a trained NeMo ASR model on a test set.
    
    Args:
        model_path: Path to the .nemo checkpoint file
        manifest_path: Path to the test manifest JSON file
        batch_size: Batch size for evaluation
    """
    if not model_path.endswith(".nemo"):
        logging.error("Model path must end with .nemo")
        return

    logging.info(f"Loading model from {model_path}")
    asr_model: EncDecCTCModelBPE = EncDecCTCModelBPE.restore_from(model_path)
    
    test_config: Dict[str, Any] = {
        'sample_rate': 16000,
        'manifest_filepath': manifest_path,
        'batch_size': batch_size,
        'shuffle': False,
    }
    asr_model.setup_test_data(test_data_config=test_config)
    
    trainer: pl.Trainer = pl.Trainer(devices=1, accelerator='gpu')
    trainer.test(asr_model)

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NeMo ASR Model")
    parser.add_argument("--model_path", type=str, required=True, help="Path to .nemo checkpoint")
    parser.add_argument("--manifest_path", type=str, required=True, help="Path to test manifest")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for evaluation")
    args = parser.parse_args()

    evaluate_model(args.model_path, args.manifest_path, args.batch_size)

if __name__ == "__main__":
    main()
