import argparse
import json
import editdistance
from collections import defaultdict
from nemo.collections.asr.models import EncDecCTCModelBPE
from nemo.collections.asr.metrics.wer import word_error_rate

def analyze_errors(model_path, manifest_path, output_path):
    """Analyze prediction errors and generate detailed report"""
    print(f"Loading model from {model_path}")
    asr_model = EncDecCTCModelBPE.restore_from(model_path)
    asr_model.freeze()
    
    # Read manifest
    with open(manifest_path, 'r') as f:
        manifest = [json.loads(line) for line in f]
    
    audio_files = [item['audio_filepath'] for item in manifest]
    references = [item['text'] for item in manifest]
    
    # Get predictions
    print("Generating predictions...")
    predictions = asr_model.transcribe(paths2audio_files=audio_files, batch_size=16)
    
    # Analyze errors
    error_stats = {
        'total_samples': len(references),
        'total_wer': 0,
        'errors_by_length': defaultdict(list),
        'worst_cases': []
    }
    
    for i, (ref, hyp) in enumerate(zip(references, predictions)):
        wer = word_error_rate([ref], [hyp])
        error_stats['total_wer'] += wer
        
        ref_len = len(ref.split())
        error_stats['errors_by_length'][ref_len].append(wer)
        
        # Track worst cases
        error_stats['worst_cases'].append({
            'audio': audio_files[i],
            'reference': ref,
            'hypothesis': hyp,
            'wer': wer,
            'edit_distance': editdistance.eval(ref.split(), hyp.split())
        })
    
    # Sort worst cases
    error_stats['worst_cases'] = sorted(
        error_stats['worst_cases'], 
        key=lambda x: x['wer'], 
        reverse=True
    )[:20]
    
    error_stats['average_wer'] = error_stats['total_wer'] / error_stats['total_samples']
    
    # Save report
    with open(output_path, 'w') as f:
        json.dump(error_stats, f, indent=2)
    
    print(f"Error analysis saved to {output_path}")
    print(f"Average WER: {error_stats['average_wer']:.4f}")

def main():
    parser = argparse.ArgumentParser(description="Analyze ASR model errors")
    parser.add_argument("--model_path", type=str, required=True, help="Path to .nemo checkpoint")
    parser.add_argument("--manifest_path", type=str, required=True, help="Path to test manifest")
    parser.add_argument("--output_path", type=str, default="error_analysis.json", help="Output path for analysis")
    args = parser.parse_args()

    analyze_errors(args.model_path, args.manifest_path, args.output_path)

if __name__ == "__main__":
    main()
