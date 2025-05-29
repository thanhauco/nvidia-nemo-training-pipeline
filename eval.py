import argparse
import pytorch_lightning as pl
from nemo.collections.asr.models import EncDecCTCModelBPE
from nemo.utils import logging

def main():
    parser = argparse.ArgumentParser(description="Evaluate NeMo ASR Model")
    parser.add_argument("--model_path", type=str, required=True, help="Path to .nemo checkpoint")
    parser.add_argument("--manifest_path", type=str, required=True, help="Path to test manifest")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for evaluation")
    args = parser.parse_args()

    if not args.model_path.endswith(".nemo"):
        logging.error("Model path must end with .nemo")
        return

    logging.info(f"Loading model from {args.model_path}")
    asr_model = EncDecCTCModelBPE.restore_from(args.model_path)
    
    asr_model.setup_test_data(test_data_config={
        'sample_rate': 16000,
        'manifest_filepath': args.manifest_path,
        'batch_size': args.batch_size,
        'shuffle': False,
    })
    
    trainer = pl.Trainer(devices=1, accelerator='gpu')
    trainer.test(asr_model)

if __name__ == "__main__":
    main()
