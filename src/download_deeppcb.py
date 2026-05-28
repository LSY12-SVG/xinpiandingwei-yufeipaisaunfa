"""
Download DeepPCB dataset from GitHub
"""

import os
import sys
import requests
import zipfile
import tarfile
from pathlib import Path

def download_file(url, output_path, chunk_size=8192):
    """Download file with progress"""
    print(f"Downloading: {url}")
    print(f"Output: {output_path}")

    response = requests.get(url, stream=True, timeout=120)
    response.raise_for_status()

    total_size = int(response.headers.get('content-length', 0))
    print(f"File size: {total_size / 1024 / 1024:.1f} MB")

    downloaded = 0
    with open(output_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    pct = downloaded * 100 / total_size
                    print(f"\rProgress: {pct:.1f}% ({downloaded / 1024 / 1024:.1f} MB)", end='', flush=True)

    print()
    return output_path


def extract_tar_gz(tar_path, extract_to):
    """Extract tar.gz file"""
    print(f"Extracting: {tar_path}")
    with tarfile.open(tar_path, 'r:gz') as tar:
        tar.extractall(extract_to)
    print(f"Extracted to: {extract_to}")


def download_deeppcb():
    """Download and extract DeepPCB dataset"""
    dataset_dir = Path("f:/datasets/DeepPCB")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Try GitHub archive URL
    github_url = "https://github.com/tangsanli5201/DeepPCB/archive/refs/heads/master.tar.gz"
    output_tar = dataset_dir / "DeepPCB.tar.gz"

    try:
        download_file(github_url, str(output_tar))

        # Extract
        extract_dir = dataset_dir / "extracted"
        extract_tar_gz(str(output_tar), str(extract_dir))

        print("\n" + "=" * 60)
        print("DeepPCB dataset downloaded successfully!")
        print(f"Location: {extract_dir}")

        # List contents
        print("\nContents:")
        for item in extract_dir.rglob("*"):
            if item.is_file():
                print(f"  {item.relative_to(extract_dir)}")

        return True

    except Exception as e:
        print(f"\n[ERROR] Download failed: {e}")
        print("Falling back to alternative sources...")

        # Try alternative sources
        alternatives = [
            "https://github.com/tangsanli5201/DeepPCB/archive/refs/heads/master.zip",
        ]

        for url in alternatives:
            try:
                output_zip = dataset_dir / "DeepPCB.zip"
                download_file(url, str(output_zip))

                # Extract zip
                print(f"Extracting: {output_zip}")
                with zipfile.ZipFile(output_zip, 'r') as z:
                    z.extractall(str(dataset_dir))
                print(f"Extracted to: {dataset_dir}")

                print("\n" + "=" * 60)
                print("DeepPCB dataset downloaded successfully!")
                print(f"Location: {dataset_dir}")
                return True

            except Exception as e2:
                print(f"[ERROR] Alternative also failed: {e2}")
                continue

        return False


if __name__ == "__main__":
    success = download_deeppcb()
    if not success:
        print("\n[INFO] Could not download DeepPCB from any source.")
        print("Please manually download from: https://github.com/tangsanli5201/DeepPCB")