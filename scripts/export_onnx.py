import argparse
import torch
from nemo.collections.asr.models import EncDecCTCModelBPE

def export_to_onnx(model_path, output_path):
    """Export NeMo model to ONNX format for deployment"""
    print(f"Loading model from {model_path}")
    asr_model = EncDecCTCModelBPE.restore_from(model_path)
    asr_model.freeze()
    asr_model.eval()
    
    # Export to ONNX
    print(f"Exporting to ONNX: {output_path}")
    asr_model.export(output_path, check_trace=True)
    print("Export complete!")

def main():
    parser = argparse.ArgumentParser(description="Export NeMo model to ONNX")
    parser.add_argument("--model_path", type=str, required=True, help="Path to .nemo checkpoint")
    parser.add_argument("--output_path", type=str, required=True, help="Output path for ONNX model")
    args = parser.parse_args()

    export_to_onnx(args.model_path, args.output_path)

if __name__ == "__main__":
    main()
