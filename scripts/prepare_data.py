import os
import argparse
import tarfile
import urllib.request
from tqdm import tqdm

def download_file(url, dest_path):
    if os.path.exists(dest_path):
        print(f"{dest_path} already exists. Skipping download.")
        return

    print(f"Downloading {url} to {dest_path}")
    with tqdm(unit='B', unit_scale=True, miniters=1, desc=dest_path) as t:
        def reporthook(blocknum, blocksize, totalsize):
            t.total = totalsize
            t.update(blocknum * blocksize - t.n)
        urllib.request.urlretrieve(url, dest_path, reporthook=reporthook)

def extract_file(filepath, dest_dir):
    print(f"Extracting {filepath} to {dest_dir}")
    if filepath.endswith("tar.gz"):
        with tarfile.open(filepath, "r:gz") as tar:
            tar.extractall(path=dest_dir)
    else:
        print("Unknown archive format.")

def main():
    parser = argparse.ArgumentParser(description="Download and prepare LibriSpeech dataset (mini)")
    parser.add_argument("--data_dir", type=str, default="data", help="Directory to store data")
    args = parser.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)

    # URL for LibriSpeech dev-clean (using a smaller subset for demo purposes if needed, but standard is dev-clean)
    url = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
    filename = "dev-clean.tar.gz"
    dest_path = os.path.join(args.data_dir, filename)

    download_file(url, dest_path)
    extract_file(dest_path, args.data_dir)
    print("Data preparation complete.")

if __name__ == "__main__":
    main()
