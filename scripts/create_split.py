import os
import json
import random
import scipy.io
from tqdm import tqdm

# --- Paths ---
DATASET_ROOT = os.path.join("data", "raw", "SUNRGBD_local")
META_PATH = os.path.join("data", "raw", "SUNRGBDtoolbox", "Metadata", "SUNRGBDMeta.mat")
OUTPUT_JSON = os.path.join("data", "split.json")

# --- Target Sizes ---
TARGET_TRAIN = 7457
TARGET_VAL = 828
TARGET_TEST = 2050

def create_split():
    print("Loading official SUN RGB-D metadata...")
    mat = scipy.io.loadmat(META_PATH)
    meta_data = mat['SUNRGBDMeta'][0]
    
    # 1. Map Meta Index -> Real Room ID (Sequence Name)
    index_to_room = {}
    for idx, entry in enumerate(tqdm(meta_data, desc="Parsing Metadata")):
        # The sequenceName looks like: 'SUNRGBD/kv2/kinect2data/000002_...'
        # We just want the unique folder name as the Room ID
        full_path = str(entry['sequenceName'][0])
        room_id = full_path.split('/')[-1] 
        index_to_room[idx] = room_id

    # 2. Map Room ID -> List of Hugging Face filenames
    scene_to_images = {}
    
    # We assume Hugging Face index 0 corresponds to Meta index 0, etc.
    # HF Train has 5285 images
    for idx in range(5285):
        fname = f"train/{idx:05d}.jpg"
        room = index_to_room.get(idx, "unknown")
        scene_to_images.setdefault(room, []).append(fname)
        
    # HF Test has 5050 images (offset by 5285)
    for idx in range(5050):
        fname = f"test/{idx:05d}.jpg"
        meta_idx = idx + 5285
        room = index_to_room.get(meta_idx, "unknown")
        scene_to_images.setdefault(room, []).append(fname)

    print(f"\nTotal unique rooms found: {len(scene_to_images)}")

    # 3. Shuffle rooms (not images!) with fixed seed
    unique_rooms = list(scene_to_images.keys())
    random.seed(19)
    random.shuffle(unique_rooms)

    # Sort rooms by size descending to pack them efficiently into splits
    unique_rooms.sort(key=lambda r: len(scene_to_images[r]), reverse=True)

    split = {"train": [], "val": [], "test": []}
    current_train, current_val, current_test = 0, 0, 0

    print("Assigning REAL rooms to splits...")
    for room in unique_rooms:
        images = scene_to_images[room]
        num_images = len(images)

        # Assign to the bucket that is furthest behind its target
        test_ratio = current_test / TARGET_TEST
        val_ratio = current_val / TARGET_VAL
        train_ratio = current_train / TARGET_TRAIN

        if test_ratio <= val_ratio and test_ratio <= train_ratio and current_test + num_images <= TARGET_TEST + 50:
            split["test"].extend(images)
            current_test += num_images
        elif val_ratio <= train_ratio and current_val + num_images <= TARGET_VAL + 50:
            split["val"].extend(images)
            current_val += num_images
        else:
            split["train"].extend(images)
            current_train += num_images

    print("\n--- Final Split Sizes (Using REAL Room IDs) ---")
    print(f"Train: {len(split['train'])} (Target: {TARGET_TRAIN})")
    print(f"Val:   {len(split['val'])} (Target: {TARGET_VAL})")
    print(f"Test:  {len(split['test'])} (Target: {TARGET_TEST})")

    # Save to JSON
    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(split, f, indent=4)
    print(f"\n✅ Saved locked split to: {OUTPUT_JSON}")

if __name__ == "__main__":
    create_split()