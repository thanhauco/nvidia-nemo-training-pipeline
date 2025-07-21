#!/bin/bash

# Batch inference script for processing multiple audio files
# Usage: ./batch_inference.sh <model_path> <audio_dir> <output_file>

MODEL_PATH=$1
AUDIO_DIR=$2
OUTPUT_FILE=$3

if [ -z "$MODEL_PATH" ] || [ -z "$AUDIO_DIR" ] || [ -z "$OUTPUT_FILE" ]; then
    echo "Usage: ./batch_inference.sh <model_path> <audio_dir> <output_file>"
    exit 1
fi

echo "Processing audio files from $AUDIO_DIR"
echo "Model: $MODEL_PATH"
echo "Output: $OUTPUT_FILE"

# Clear output file
> $OUTPUT_FILE

# Process each audio file
for audio_file in "$AUDIO_DIR"/*.{wav,flac,mp3}; do
    if [ -f "$audio_file" ]; then
        echo "Processing: $audio_file"
        python transcribe.py --model_path "$MODEL_PATH" --audio_path "$audio_file" >> "$OUTPUT_FILE"
        echo "---" >> "$OUTPUT_FILE"
    fi
done

echo "Batch inference complete. Results saved to $OUTPUT_FILE"
