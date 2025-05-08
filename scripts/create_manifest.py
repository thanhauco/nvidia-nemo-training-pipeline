import os
import json
import argparse
import librosa
import soundfile as sf
from tqdm import tqdm

def create_manifest(data_dir, manifest_path):
    print(f"Creating manifest {manifest_path} from {data_dir}")
    manifest_data = []
    
    # Walk through the directory to find .flac files (LibriSpeech format)
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith(".flac"):
                audio_path = os.path.join(root, file)
                
                # Get duration
                try:
                    # Using soundfile is faster than librosa for duration check
                    f = sf.SoundFile(audio_path)
                    duration = len(f) / f.samplerate
                except Exception as e:
                    print(f"Error reading {audio_path}: {e}")
                    continue
                
                # Get transcript
                # LibriSpeech structure: .../speaker_id/chapter_id/speaker_id-chapter_id.trans.txt
                # The transcript file contains lines like: "SPEAKER-CHAPTER-ID TRANSCRIPT TEXT"
                trans_file = os.path.join(root, f"{root.split('/')[-1]}.trans.txt")
                
                # Fallback if standard structure isn't exactly met or for other datasets
                # Try to find any .txt file in the folder
                if not os.path.exists(trans_file):
                     txt_files = [f for f in files if f.endswith(".txt")]
                     if txt_files:
                         trans_file = os.path.join(root, txt_files[0])
                
                text = ""
                if os.path.exists(trans_file):
                    file_id = file.replace(".flac", "")
                    with open(trans_file, "r") as tf:
                        for line in tf:
                            if line.startswith(file_id):
                                text = " ".join(line.strip().split()[1:]).lower()
                                break
                
                if text:
                    entry = {
                        "audio_filepath": os.path.abspath(audio_path),
                        "duration": duration,
                        "text": text
                    }
                    manifest_data.append(entry)

    with open(manifest_path, "w") as fout:
        for m in manifest_data:
            fout.write(json.dumps(m) + "\n")
    
    print(f"Manifest created with {len(manifest_data)} entries.")

def main():
    parser = argparse.ArgumentParser(description="Create NeMo manifest from LibriSpeech data")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to extracted data directory (e.g., data/LibriSpeech/dev-clean)")
    parser.add_argument("--manifest_path", type=str, required=True, help="Output path for manifest.json")
    args = parser.parse_args()

    create_manifest(args.data_dir, args.manifest_path)

if __name__ == "__main__":
    main()
