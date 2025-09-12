import os
import zipfile
import tarfile

archive_path = "/home/quadro/boxmot/model_training/OCR.v1i.yolov8.zip"

def extract_archive(archive_path, extract_to="/home/quadro/boxmot/model_training/dataset"):
    os.makedirs(extract_to, exist_ok=True)

    if archive_path.endswith(".zip"):
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
            print(f"[INFO] Extracted zip to: {extract_to}")
    
    elif archive_path.endswith(".tar.gz") or archive_path.endswith(".tgz"):
        with tarfile.open(archive_path, "r:gz") as tar_ref:
            tar_ref.extractall(extract_to)
            print(f"[INFO] Extracted tar.gz to: {extract_to}")
    
    elif archive_path.endswith(".tar"):
        with tarfile.open(archive_path, "r:") as tar_ref:
            tar_ref.extractall(extract_to)
            print(f"[INFO] Extracted tar to: {extract_to}")
    
    else:
        print(f"[ERROR] Unsupported archive format: {archive_path}")

# Example usage:
# extract_archive("path/to/archive.zip")

if __name__ == "__main__":
    extract_archive(archive_path)