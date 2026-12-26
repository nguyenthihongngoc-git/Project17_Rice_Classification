from pathlib import Path
from urllib.request import urlretrieve
from datetime import datetime
import zipfile
import hashlib

import pandas as pd
from scipy.io import arff

# Xac dinh thu muc goc cua Project
ROOT = Path(__file__).resolve().parents[1]

# Xac dinh thu muc luu du lieu
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

# Duong dan tai dataset tu UCI
URL = (
    "https://archive.ics.uci.edu/static/public/545/"
    "rice+cammeo+and+osmancik.zip"
)

zip_path = RAW / "rice.zip"

# Tai du lieu
print("Dang tai du lieu tu UCI...")

if not zip_path.exists():
    urlretrieve(URL, zip_path)

print("Tai du lieu thanh cong!")

# Tinh ma SHA256
checksum = hashlib.sha256(
    zip_path.read_bytes()
).hexdigest()

print("SHA256:", checksum)

# Giai nen file ZIP
with zipfile.ZipFile(zip_path, "r") as z:
    z.extractall(RAW)

print("Giai nen thanh cong!")

# Tim file ARFF
arff_path = next(RAW.rglob("*.arff"))

print("File du lieu:", arff_path.name)

# Doc du lieu
data, metadata = arff.loadarff(arff_path)

# Chuyen thanh DataFrame
df = pd.DataFrame(data)

# Chuyen nhan Class thanh chuoi
df["Class"] = df["Class"].str.decode("utf-8")

# Luu thanh file CSV
csv_path = RAW / "rice.csv"
df.to_csv(csv_path, index=False)

# Hien thi thong tin du lieu
print("\n===== THONG TIN DATASET =====")
print("Ngay xu ly:", datetime.now())
print("So dong:", df.shape[0])
print("So cot:", df.shape[1])

print("\n5 dong du lieu dau tien:")
print(df.head())

print("\nDanh sach cac cot:")
print(df.columns.tolist())

print("\nPhan bo giong gao:")
print(df["Class"].value_counts())

print("\nDa luu du lieu tai:", csv_path)
print("HOAN THANH!")