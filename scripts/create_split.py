import os, json, random
import numpy as np
import scipy.io
from tqdm import tqdm

from utils.verify_sunrgbd_split import verify_split, room_from_sequence

META_PATH   = "data/raw/SUNRGBDtoolbox/Metadata/SUNRGBDMeta.mat"
ALLSPLIT    = "data/raw/SUNRGBDtoolbox/traintestSUNRGBD/allsplit.mat"
OUTPUT_JSON = "data/split.json"

TARGET_TRAIN, TARGET_VAL, TARGET_TEST = 7457, 828, 2050
N_HF_TRAIN, N_HF_TEST = 5285, 5050

def _extract(cell):
    out = []
    for x in np.atleast_1d(cell).flatten():
        while isinstance(x, np.ndarray) and x.size > 0 and not isinstance(x, np.str_):
            x = x.flatten()[0]
        if isinstance(x, np.ndarray):
            continue
        s = str(x).strip()
        if s:
            out.append(s)
    return out

def _norm(seq: str) -> str:
    s = seq.strip()
    i = s.find("SUNRGBD/")
    if i != -1:
        s = s[i:]
    return s.rstrip("/")

def create_split():
    meta = scipy.io.loadmat(META_PATH)["SUNRGBDMeta"][0]
    seq_to_idx  = {_norm(str(e["sequenceName"][0])): i for i, e in enumerate(meta)}
    idx_to_room = {i: room_from_sequence(str(e["sequenceName"][0])) for i, e in enumerate(meta)}

    allsplit = scipy.io.loadmat(ALLSPLIT)
    alltrain = [_norm(s) for s in _extract(allsplit["alltrain"])]
    alltest  = [_norm(s) for s in _extract(allsplit["alltest"])]
    assert len(alltrain) == N_HF_TRAIN and len(alltest) == N_HF_TEST

    scene_to_images = {}
    missing = 0
    for i, seq in enumerate(alltrain):
        if seq not in seq_to_idx:
            missing += 1
            continue
        room = idx_to_room[seq_to_idx[seq]]
        scene_to_images.setdefault(room, []).append(f"train/rgb/{i:05d}.jpg")
    for i, seq in enumerate(alltest):
        if seq not in seq_to_idx:
            missing += 1
            continue
        room = idx_to_room[seq_to_idx[seq]]
        scene_to_images.setdefault(room, []).append(f"test/rgb/{i:05d}.jpg")

    print(f"allsplit entries not found in metadata: {missing}")
    print(f"Unique rooms: {len(scene_to_images)}")
    sizes = sorted(len(v) for v in scene_to_images.values())
    print(f"Room sizes: min={sizes[0]}, median={sizes[len(sizes)//2]}, max={sizes[-1]}")

    rooms = list(scene_to_images.keys())
    random.seed(19)
    random.shuffle(rooms)
    rooms.sort(key=lambda r: len(scene_to_images[r]), reverse=True)

    split = {"train": [], "val": [], "test": []}
    cur = {"train": 0, "val": 0, "test": 0}
    targets = {"train": TARGET_TRAIN, "val": TARGET_VAL, "test": TARGET_TEST}
    for room in rooms:
        imgs = scene_to_images[room]; n = len(imgs)
        order = sorted(["train", "val", "test"], key=lambda b: cur[b] / targets[b])
        for b in order:
            if cur[b] + n <= targets[b] + 50:
                split[b].extend(imgs); cur[b] += n; break
        else:
            split["train"].extend(imgs); cur["train"] += n

    for b in ["train", "val", "test"]:
        print(f"{b:6s}: {len(split[b])} (target {targets[b]})")

    json.dump(split, open(OUTPUT_JSON, "w"), indent=4)
    print(f"saved {OUTPUT_JSON}")

if __name__ == "__main__":
    create_split()
    verify_split()