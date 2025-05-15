import argparse
import os
import logging
import sentencepiece as spm
from nemo.collections.common.tokenizers.sentencepiece_tokenizer import SentencePieceTokenizer

def train_tokenizer(text_path, vocab_size, model_type, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    model_prefix = os.path.join(output_dir, "tokenizer")
    
    print(f"Training tokenizer from {text_path}...")
    spm.SentencePieceTrainer.train(
        input=text_path,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=1.0,
        num_threads=os.cpu_count(),
        pad_id=0,
        bos_id=1,
        eos_id=2,
        unk_id=3,
    )
    print(f"Tokenizer trained and saved to {output_dir}")

def main():
    parser = argparse.ArgumentParser(description="Train SentencePiece Tokenizer")
    parser.add_argument("--text_path", type=str, required=True, help="Path to text file for training tokenizer")
    parser.add_argument("--vocab_size", type=int, default=1024, help="Vocabulary size")
    parser.add_argument("--model_type", type=str, default="bpe", help="Model type (bpe, unigram, char, word)")
    parser.add_argument("--output_dir", type=str, default="tokenizers", help="Output directory")
    args = parser.parse_args()

    train_tokenizer(args.text_path, args.vocab_size, args.model_type, args.output_dir)

if __name__ == "__main__":
    main()
