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

## Advanced Features

### Error Analysis
Analyze model predictions and generate detailed error reports:
```bash
python scripts/error_analysis.py --model_path model.nemo --manifest_path data/test_manifest.json --output_path error_report.json
```

### ONNX Export
Export trained models to ONNX format for deployment:
```bash
python scripts/export_onnx.py --model_path model.nemo --output_path model.onnx
```

### Batch Inference
Process multiple audio files at once:
```bash
./scripts/batch_inference.sh model.nemo /path/to/audio/dir output.txt
```

### Training Visualization
Visualize training metrics:
```bash
python scripts/visualize_metrics.py --log_file training_log.json --output_dir plots
```

### Conformer-Large Model
For better accuracy, use the larger model configuration:
```bash
python train.py --config-name=conformer_ctc_large
```

## Testing
Run unit tests:
```bash
pytest tests/
```

## Multi-GPU Training
The pipeline automatically detects and uses all available GPUs. To specify the number of GPUs:
```bash
python train.py trainer.devices=4
```

## Modernization Upgrades (2025)

This repository has been upgraded to meet 2025 production standards:

### 1. Structured Configuration
- Monolithic configs refactored into `conf/model`, `conf/training`, etc.
- Uses Hydra composition for flexibility.

### 2. Efficient Data Loading
- **WebDataset** support added (`scripts/create_webdataset.py`) for handling massive datasets without OOM.
- Tokenizer verification added to prevent vocabulary mismatches.

### 3. PEFT / LoRA
- **LoRA** (Low-Rank Adaptation) enabled in model config for parameter-efficient fine-tuning on consumer GPUs.

### 4. NeMo Curator & Guardrails
- **NeMo Curator** script (`scripts/curate_data.py`) for robust data filtering.
- **NeMo Guardrails** (`guardrails/`) integrated for safe inference.

### 5. Deployment
- **TensorRT Export** (`scripts/export_trt.py`) for optimized inference engines.

