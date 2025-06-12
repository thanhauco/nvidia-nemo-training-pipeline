# NVIDIA NeMo ASR Training Pipeline

This project implements an end-to-end Automatic Speech Recognition (ASR) training pipeline using NVIDIA NeMo.

## Features
- Multi-GPU training support (DDP)
- Conformer-CTC architecture
- Data preprocessing and manifest creation
- Evaluation and Inference scripts
- W&B Logging

## Installation
```bash
pip install -r requirements.txt
```

## Usage

### 1. Data Preparation
Download and prepare the LibriSpeech dataset:
```bash
python scripts/prepare_data.py --data_dir data
python scripts/create_manifest.py --data_dir data/LibriSpeech/dev-clean --manifest_path data/train_manifest.json
```

### 2. Tokenizer Training
Train a SentencePiece tokenizer:
```bash
python scripts/process_tokenizer.py --text_path data/train_manifest.json --vocab_size 1024 --model_type bpe
```

### 3. Training
Train the model using the Conformer-CTC configuration:
```bash
python train.py --config-name=conformer_ctc_bpe model.train_ds.manifest_filepath=data/train_manifest.json model.validation_ds.manifest_filepath=data/train_manifest.json model.tokenizer.dir=tokenizers
```

### 4. Evaluation
Evaluate the model on a test set:
```bash
python eval.py --model_path nemo_experiments/Conformer-CTC-BPE/checkpoints/Conformer-CTC-BPE.nemo --manifest_path data/test_manifest.json
```

### 5. Inference
Transcribe a single audio file:
```bash
python transcribe.py --model_path nemo_experiments/Conformer-CTC-BPE/checkpoints/Conformer-CTC-BPE.nemo --audio_path data/sample.wav
```
