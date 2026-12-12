from pathlib import Path
import zstandard as zstd
from stable_worldmodel.data import convert


DOWNLOAD_DIR = Path.home() / "Downloads"

COMPRESSED_FILE = DOWNLOAD_DIR / "pusht_expert_train.h5.zst"
SOURCE = DOWNLOAD_DIR / "pusht_expert_train.h5"
DESTINATION = Path.home() / ".stable_worldmodel" / "pusht_expert_train.lance"


if not COMPRESSED_FILE.exists():
    raise FileNotFoundError(
        f"Compressed dataset not found: {COMPRESSED_FILE}"
    )

print("Compressed dataset found:", COMPRESSED_FILE)


if not SOURCE.exists():

    print("\nStarting Zstandard decompression...")

    with open(COMPRESSED_FILE, "rb") as compressed:
        with open(SOURCE, "wb") as output:

            zstd.ZstdDecompressor().copy_stream(
                compressed,
                output,
            )

    print("Decompression completed!")

else:
    print("\nHDF5 file already exists. Skipping decompression.")

if not SOURCE.exists():
    raise FileNotFoundError(
        f"HDF5 dataset not found: {SOURCE}"
    )

print("\nHDF5 source:", SOURCE)


if DESTINATION.exists():
    raise FileExistsError(
        f"Lance dataset already exists: {DESTINATION}"
    )


print("\nStarting HDF5 to Lance conversion...")
print(f"Source: {SOURCE}")
print(f"Destination: {DESTINATION}")

convert(
    str(SOURCE),
    str(DESTINATION),
    source_format="hdf5",
    dest_format="lance",
)
print("\nConversion completed successfully!")
print(f"Lance dataset: {DESTINATION}")


print(
    f"Lance dataset size: "
    f"{sum(p.stat().st_size for p in DESTINATION.rglob('*') if p.is_file()) / (1024**3):.2f} GB"
)