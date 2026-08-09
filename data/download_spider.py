import os
import sys
import zipfile
import gdown
from pathlib import Path

SPIDER_GDRIVE_ID = "1_AckYkinBOFnpM15eZeBh2T5Svi7viVF"
DATA_DIR = Path(__file__).resolve().parent / "spider"

def download_and_extract_spider():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "spider.zip"

    # Check if already extracted
    dev_json = DATA_DIR / "spider" / "dev.json"
    if not dev_json.exists():
        dev_json = DATA_DIR / "dev.json"

    if dev_json.exists():
        print(f"Spider dataset already exists at {DATA_DIR}")
        return

    print("Downloading Spider dataset zip using gdown...")
    url = f"https://drive.google.com/uc?id={SPIDER_GDRIVE_ID}"
    gdown.download(url, str(zip_path), quiet=False)

    print("\nExtracting Spider zip file...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(DATA_DIR)
    
    print("Spider dataset downloaded and extracted successfully.")

if __name__ == "__main__":
    download_and_extract_spider()
