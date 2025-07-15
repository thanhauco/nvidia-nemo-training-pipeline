import argparse
from typing import List
import librosa
import torch
from nemo.collections.asr.models import EncDecCTCModelBPE

def transcribe_file(model_path: str, audio_path: str) -> str:
    """
    Transcribe a single audio file using a trained NeMo ASR model.
    
    Args:
        model_path: Path to the .nemo checkpoint file
        audio_path: Path to the audio file to transcribe
        
    Returns:
        The transcribed text
    """
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    asr_model: EncDecCTCModelBPE = EncDecCTCModelBPE.restore_from(model_path)
    asr_model.freeze()
    asr_model = asr_model.to(device)
    
    # Simple inference loop
    files: List[str] = [audio_path]
    transcriptions: List[str] = asr_model.transcribe(paths2audio_files=files)
    
    print(f"Audio: {audio_path}")
    print(f"Transcription: {transcriptions[0]}")
    
    return transcriptions[0]

def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe a single audio file")
    parser.add_argument("--model_path", type=str, required=True, help="Path to .nemo checkpoint")
    parser.add_argument("--audio_path", type=str, required=True, help="Path to audio file (.wav or .flac)")
    args = parser.parse_args()

    transcribe_file(args.model_path, args.audio_path)

if __name__ == "__main__":
    main()
