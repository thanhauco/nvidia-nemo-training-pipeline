import os
import argparse
import tarfile
import json
import webdataset as wds
from tqdm import tqdm

def create_webdataset(manifest_path, output_dir, shard_size=1000):
    """Convert NeMo manifest to WebDataset format"""
    os.makedirs(output_dir, exist_ok=True)
    
    with open(manifest_path, 'r') as f:
        manifest = [json.loads(line) for line in f]
    
    pattern = os.path.join(output_dir, "shard-%06d.tar")
    
    with wds.ShardWriter(pattern, maxcount=shard_size) as sink:
        for i, item in enumerate(tqdm(manifest, desc="Creating WebDataset")):
            audio_path = item['audio_filepath']
            text = item['text']
            
            with open(audio_path, 'rb') as af:
                audio_data = af.read()
                
            sample = {
                "__key__": f"sample_{i:06d}",
                "flac": audio_data,
                "txt": text,
                "json": json.dumps(item)
            }
            sink.write(sample)
            
    print(f"WebDataset created at {output_dir}")

def main():
    parser = argparse.ArgumentParser(description="Convert NeMo manifest to WebDataset")
    parser.add_argument("--manifest_path", type=str, required=True, help="Path to input manifest.json")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for WebDataset shards")
    args = parser.parse_args()

    create_webdataset(args.manifest_path, args.output_dir)

if __name__ == "__main__":
    main()
