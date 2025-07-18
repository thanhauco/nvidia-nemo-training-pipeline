import argparse
import json
from typing import List, Dict, Any
import matplotlib.pyplot as plt
import numpy as np

def visualize_training_metrics(log_file: str, output_dir: str = "plots") -> None:
    """
    Visualize training metrics from NeMo logs.
    
    Args:
        log_file: Path to training log JSON file
        output_dir: Directory to save plots
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Load metrics
    with open(log_file, 'r') as f:
        metrics = json.load(f)
    
    # Plot loss curves
    if 'train_loss' in metrics and 'val_loss' in metrics:
        plt.figure(figsize=(10, 6))
        plt.plot(metrics['train_loss'], label='Train Loss')
        plt.plot(metrics['val_loss'], label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig(f"{output_dir}/loss_curve.png")
        plt.close()
    
    # Plot WER
    if 'val_wer' in metrics:
        plt.figure(figsize=(10, 6))
        plt.plot(metrics['val_wer'], label='Validation WER', color='orange')
        plt.xlabel('Epoch')
        plt.ylabel('WER')
        plt.title('Validation Word Error Rate')
        plt.legend()
        plt.grid(True)
        plt.savefig(f"{output_dir}/wer_curve.png")
        plt.close()
    
    print(f"Plots saved to {output_dir}/")

def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize training metrics")
    parser.add_argument("--log_file", type=str, required=True, help="Path to training log JSON")
    parser.add_argument("--output_dir", type=str, default="plots", help="Output directory for plots")
    args = parser.parse_args()

    visualize_training_metrics(args.log_file, args.output_dir)

if __name__ == "__main__":
    main()
