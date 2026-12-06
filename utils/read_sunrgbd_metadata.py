import scipy.io
import os

# Path to the metadata folder you just downloaded
META_PATH = os.path.join("data", "raw", "SUNRGBDtoolbox", "Metadata", "SUNRGBDMeta.mat")

# Load the file
print("Loading metadata (this might take a few seconds)...")
mat = scipy.io.loadmat(META_PATH)

# Check what's inside
print("Keys in the file:", mat.keys())

# The actual data is usually stored in 'SUNRGBDMeta'
meta_data = mat['SUNRGBDMeta'][0]
print(f"Total entries in metadata: {len(meta_data)}")

# Let's look at the first entry to see what fields it has
first_entry = meta_data[0]
print("\nFields available for each image:")
for field in first_entry.dtype.names:
    print(f"- {field}")

print("\n--- Extracting Room IDs and Paths ---")
for i in range(5):
    entry = meta_data[i]
    # Note: Sometimes .mat strings are nested arrays, so we use [0] to get the actual string
    seq_name = entry['sequenceName'][0]
    rgb_path = entry['rgbpath'][0]
    
    print(f"Index {i}: Room ID = {seq_name} | Path = {rgb_path}")