import os
import json
import random
from datasets import load_dataset
from tqdm import tqdm

# --- Paths ---
DATASET_ROOT = os.path.join("data", "raw", "SUNRGBD_local")
OUTPUT_JSON = os.path.join("data", "split.json")

# --- Target sizes ---
TARGET_TRAIN = 7457
TARGET_VAL = 828
TARGET_TEST = 2050
# 7457+828+2050 = 10335 = 5285(og train split) + 5050(og test split)

def create_split():
    print("Loading Hugging Face dataset metadata (this may take a minute)...")
    
    # Load just the metadata to extract the Scene IDs
    ds_train = load_dataset("wyrx/SUNRGBD_seg", split="train")
    ds_test = load_dataset("wyrx/SUNRGBD_seg", split="test")

    # Check for the scene/room identifier column
    train_scenes = ds_train['scene'] if 'scene' in ds_train.column_names else None
    test_scenes = ds_test['scene'] if 'scene' in ds_test.column_names else None

    if train_scenes is None or test_scenes is None:
        print("⚠️ WARNING: No explicit 'scene' column found in Hugging Face dataset.")
        print("Falling back to contiguous chunk grouping (assuming ~10 images per room).")
        train_scenes = [i // 10 for i in range(len(ds_train))]
        test_scenes = [i // 10 for i in range(len(ds_test))]

    # Map Scene ID -> List of local filenames
    scene_to_images = {}
    
    # Process original train split
    for idx, scene_id in enumerate(tqdm(train_scenes, desc="Mapping Train")):
        fname = f"train/{idx:05d}.jpg"
        if scene_id not in scene_to_images:
            scene_to_images[scene_id] = []
        scene_to_images[scene_id].append(fname)

    # Process original test split
    for idx, scene_id in enumerate(tqdm(test_scenes, desc="Mapping Test")):
        fname = f"test/{idx:05d}.jpg"
        if scene_id not in scene_to_images:
            scene_to_images[scene_id] = []
        scene_to_images[scene_id].append(fname)

    # Shuffle scenes with fixed seed
    unique_scenes = list(scene_to_images.keys())
    random.seed(19)
    random.shuffle(unique_scenes)

    # Sort scenes by size descending to pack them more efficiently
    unique_scenes.sort(key=lambda s: len(scene_to_images[s]), reverse=True)

    split = {"train": [], "val": [], "test": []}
    current_train, current_val, current_test = 0, 0, 0

    print("Assigning scenes to splits...")
    for scene in unique_scenes:
        images = scene_to_images[scene]
        num_images = len(images)

        # Ratios to balance the filling
        test_ratio = current_test / TARGET_TEST
        val_ratio = current_val / TARGET_VAL
        train_ratio = current_train / TARGET_TRAIN

        # Assign to the bucket that is furthest behind its target
        if test_ratio <= val_ratio and test_ratio <= train_ratio and current_test + num_images <= TARGET_TEST + 50:
            split["test"].extend(images)
            current_test += num_images
        elif val_ratio <= train_ratio and current_val + num_images <= TARGET_VAL + 50:
            split["val"].extend(images)
            current_val += num_images
        else:
            split["train"].extend(images)
            current_train += num_images

    print("\n--- Final Split Sizes ---")
    print(f"Train: {len(split['train'])} (Target: {TARGET_TRAIN})")
    print(f"Val:   {len(split['val'])} (Target: {TARGET_VAL})")
    print(f"Test:  {len(split['test'])} (Target: {TARGET_TEST})")

    # Save to JSON
    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(split, f, indent=4)
    print(f"\n✅ Saved locked split to: {os.path.abspath(OUTPUT_JSON)}")

if __name__ == "__main__":
    create_split()