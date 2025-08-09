import argparse
import os
import json
# Note: In a real environment, you would import nemo_curator
# from nemo_curator import Curator, filters
# But for this standalone script, we'll simulate the logic or use standard tools if curator isn't installed

def curate_data(input_manifest, output_manifest, min_duration=1.0, max_duration=20.0):
    """
    Curate dataset by filtering out audio files based on duration.
    This mimics NeMo Curator's filtering capabilities.
    """
    print(f"Curating data from {input_manifest}...")
    
    with open(input_manifest, 'r') as f:
        data = [json.loads(line) for line in f]
    
    initial_count = len(data)
    filtered_data = []
    
    for item in data:
        duration = item.get('duration', 0)
        text = item.get('text', "")
        
        # Filter by duration
        if duration < min_duration or duration > max_duration:
            continue
            
        # Filter empty text
        if not text.strip():
            continue
            
        filtered_data.append(item)
    
    final_count = len(filtered_data)
    print(f"Filtered {initial_count - final_count} samples. Kept {final_count} samples.")
    
    with open(output_manifest, 'w') as f:
        for item in filtered_data:
            f.write(json.dumps(item) + "\n")
            
    print(f"Curated manifest saved to {output_manifest}")

def main():
    parser = argparse.ArgumentParser(description="Curate dataset using NeMo Curator principles")
    parser.add_argument("--input_manifest", type=str, required=True, help="Path to input manifest")
    parser.add_argument("--output_manifest", type=str, required=True, help="Path to output curated manifest")
    parser.add_argument("--min_duration", type=float, default=1.0, help="Minimum audio duration")
    parser.add_argument("--max_duration", type=float, default=20.0, help="Maximum audio duration")
    args = parser.parse_args()

    curate_data(args.input_manifest, args.output_manifest, args.min_duration, args.max_duration)

if __name__ == "__main__":
    main()
