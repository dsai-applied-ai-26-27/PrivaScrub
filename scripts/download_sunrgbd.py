# utils/download_sunrgbd.py
"""
run "python -m utils.download_sunrgbd" to download the SUN RGB-D dataset 
from Hugging Face and save it locally in a structured format.
"""
import os
import json
import numpy as np

from PIL import Image
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tqdm import tqdm


DATASET_NAME = "wyrx/SUNRGBD_seg"

OUTPUT_DIR = os.path.join(
    "data", "raw", "SUNRGBD_local"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

REMAP_TO_STRUCTSCAN = True


def create_remap_lut():

    label_path = hf_hub_download(
        repo_id=DATASET_NAME,
        filename="id2label.json",
        repo_type="dataset"
    )

    with open(label_path, "r") as f:
        id2label = json.load(f)

    label2id = {
        name.strip().lower(): int(idx)
        for idx, name in id2label.items()
    }

    target_classes = {
        "wall": 1,
        "floor": 2,
        "ceiling": 3,
        "window": 4,
        "door": 5
    }

    remap_lut = np.zeros(256, dtype=np.uint8)

    print("Class mapping:")

    for class_name, target_id in target_classes.items():

        source_id = label2id[class_name]

        remap_lut[source_id] = target_id

        print(
            f"{class_name}: "
            f"{source_id} -> {target_id}"
        )

    return remap_lut


def export_dataset():

    remap_lut = (
        create_remap_lut()
        if REMAP_TO_STRUCTSCAN
        else None
    )

    print("Downloading SUN RGB-D from Hugging Face...")

    dataset = load_dataset(
        DATASET_NAME,
        name="default"
    )

    for split in ["train", "test"]:

        split_data = dataset[split]

        rgb_dir = os.path.join(
            OUTPUT_DIR, split, "rgb"
        )

        depth_dir = os.path.join(
            OUTPUT_DIR, split, "depth"
        )

        mask_dir = os.path.join(
            OUTPUT_DIR, split, "mask"
        )

        os.makedirs(rgb_dir, exist_ok=True)
        os.makedirs(depth_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)

        print(
            f"Saving {len(split_data)} "
            f"{split} samples..."
        )

        for idx, item in enumerate(tqdm(split_data)):

            filename = f"{idx:05d}"

            # Save RGB image
            rgb_img = item["image"].convert("RGB")

            rgb_img.save(
                os.path.join(
                    rgb_dir, f"{filename}.jpg"
                ),
                quality=95
            )

            # Save depth map
            depth_arr = np.array(
                item["depth"],
                dtype=np.uint16
            )

            Image.fromarray(depth_arr).save(
                os.path.join(
                    depth_dir, f"{filename}.png"
                )
            )

            # Save segmentation mask
            mask_arr = np.array(
                item["label"],
                dtype=np.uint8
            )

            assert rgb_img.size == (
                mask_arr.shape[1],
                mask_arr.shape[0]
            ), "Image and mask dimensions do not match"

            if REMAP_TO_STRUCTSCAN:

                mask_arr = remap_lut[mask_arr]

            Image.fromarray(mask_arr).save(
                os.path.join(
                    mask_dir, f"{filename}.png"
                )
            )

        print(f"{split} export completed.")

    print(
        "\nDone! Dataset saved locally at:",
        os.path.abspath(OUTPUT_DIR)
    )


if __name__ == "__main__":

    print(
        "Output directory:",
        os.path.abspath(OUTPUT_DIR)
    )

    export_dataset()
