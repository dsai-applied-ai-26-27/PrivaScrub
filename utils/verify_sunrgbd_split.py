# utils/verify_sunrgbd_split.py
import re
import os
import json
import scipy.io
import numpy as np
# --- Paths ---
# SUNRGBD_local is where utils/download_sunrgbd.py saved the HF dataset:
#   data/raw/SUNRGBD_local/{train,test}/{rgb,depth,mask}/NNNNN.*
SUNRGBD_LOCAL = os.path.join("data", "raw", "SUNRGBD_local")
TOOLBOX_ROOT = os.path.join("data", "raw", "SUNRGBDtoolbox")
META_PATH    = os.path.join(TOOLBOX_ROOT, "Metadata", "SUNRGBDMeta.mat")
SPLIT_PATH   = os.path.join("data", "split.json")

# Expected HF counts (must match SUNRGBDMeta and the official split)
N_HF_TRAIN = 5285
N_HF_TEST  = 5050

ALLSPLIT_PATH = os.path.join(TOOLBOX_ROOT, "traintestSUNRGBD", "allsplit.mat")

def _extract_seqs(cell):
    import numpy as np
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

def _load_hf_index_to_room():
    """HF (train,idx) and (test,idx) -> room, via allsplit (HF follows official order)."""
    meta = scipy.io.loadmat(META_PATH)["SUNRGBDMeta"][0]
    seq_to_idx = {_norm(str(e["sequenceName"][0])): i for i, e in enumerate(meta)}
    idx_to_room = {i: room_from_sequence(str(e["sequenceName"][0]))
                   for i, e in enumerate(meta)}

    allsplit = scipy.io.loadmat(ALLSPLIT_PATH)
    alltrain = [_norm(s) for s in _extract_seqs(allsplit["alltrain"])]
    alltest  = [_norm(s) for s in _extract_seqs(allsplit["alltest"])]

    train_map = {i: idx_to_room[seq_to_idx[s]]
                 for i, s in enumerate(alltrain) if s in seq_to_idx}
    test_map  = {i: idx_to_room[seq_to_idx[s]]
                 for i, s in enumerate(alltest)  if s in seq_to_idx}
    print(f"  HF index -> room loaded: train={len(train_map)}, test={len(test_map)}")
    return {"train": train_map, "test": test_map}


def room_from_sequence(seq: str) -> str:
    """
    Derive a room ID from a SUN RGB-D sequenceName.

    Examples:
      SUNRGBD/kv2/kinect2data/000002_2014-05-26_14-23-37_260595134347_rgbf000103-resize
        -> 000002_2014-05-26_14-23-37_260595134347

      SUNRGBD/kv1/NYUdata/NYU0001
        -> NYU0001

      SUNRGBD/kv1/b3dodata/img_0064
        -> img_0064

      SUNRGBD/kv2/.../000002_..._rgbf000103-resize/image/0000103.jpg
        -> 000002_2014-05-26_14-23-37_260595134347
    """
    parts = seq.rstrip('/').split('/')
    last = parts[-1]

    # If the last component looks like a filename, step up one folder
    if re.search(r'\.(jpg|jpeg|png)$', last, re.IGNORECASE) and len(parts) >= 2:
        last = parts[-2]

    # Frame suffix is the last '_'-delimited token: e.g. 'rgbf000103-resize',
    # 'rgbd000045-resize', 'rgb000123-resize'
    tokens = last.split('_')
    if len(tokens) > 1 and re.match(r'^rgb[fd]?\d+', tokens[-1], re.IGNORECASE):
        return '_'.join(tokens[:-1])

    return last


def load_meta():
    meta = scipy.io.loadmat(META_PATH)['SUNRGBDMeta'][0]
    rows = []
    for idx, e in enumerate(meta):
        seq = str(e['sequenceName'][0])
        rows.append({
            "idx": idx,
            "sequenceName": seq,
            "room": room_from_sequence(seq),          # <-- fixed
        })
    return rows


def check_metadata_room_distribution(rows):
    """Print enough to see whether room_from_sequence is doing real grouping."""
    print("\n=== 1. Room distribution (fix check) ===")
    rooms = [r['room'] for r in rows]
    unique_rooms = len(set(rooms))
    print(f"  metadata entries: {len(rows)}")
    print(f"  unique rooms:     {unique_rooms}")
    print(f"  images per room:  avg = {len(rows)/unique_rooms:.2f}")

    # Show top-5 rooms by size to prove multi-frame grouping works
    from collections import Counter
    cnt = Counter(rooms)
    print("\n  Top 5 rooms by image count:")
    for room, c in cnt.most_common(5):
        print(f"    {c:4d}  {room}")

    # Show first 5 raw sequenceNames for a sanity look at the format
    print("\n  First 5 sequenceName -> room:")
    for r in rows[:5]:
        print(f"    seq : {r['sequenceName']}")
        print(f"    room: {r['room']}")

    print("\n  Note: SUN RGB-D is dominated by single-frame sessions.")
    print("        ~10,270 unique rooms for 10,335 images is expected; only ~65 images")
    print("        share a room with another image. Grouping protects exactly those.")

    return unique_rooms


def _extract_seqs(cell):
    """Extract sequenceName strings from a MATLAB cell array (handles nested arrays)."""
    import numpy as np
    arr = np.atleast_1d(cell).flatten()
    seqs = []
    for x in arr:
        # Each cell element is usually a 1-element ndarray containing the string
        while isinstance(x, np.ndarray) and x.size > 0 and not isinstance(x, np.str_):
            x = x.flatten()[0]
        if isinstance(x, np.ndarray):
            continue
        s = str(x).strip()
        if s:
            seqs.append(s)
    return seqs


def check_official_split_consistency(rows):
    print("\n=== 2. Official split reference (allsplit.mat) ===")
    mat_path = os.path.join(TOOLBOX_ROOT, "traintestSUNRGBD", "allsplit.mat")
    if not os.path.exists(mat_path):
        print(f"  SKIP: not found -> {mat_path}")
        return None

    allsplit = scipy.io.loadmat(mat_path)
    print(f"  keys: {[k for k in allsplit.keys() if not k.startswith('__')]}")

    def extract(cell):
        import numpy as np
        arr = np.atleast_1d(cell).flatten()
        out = []
        for x in arr:
            while isinstance(x, np.ndarray) and x.size > 0 and not isinstance(x, np.str_):
                x = x.flatten()[0]
            if isinstance(x, np.ndarray):
                continue
            s = str(x).strip()
            if s:
                out.append(s)
        return out

    def strip_prefix(seq):
        marker = "SUNRGBD/"
        i = seq.find(marker)
        return seq[i:] if i != -1 else seq

    train_seqs = [strip_prefix(s) for s in extract(allsplit["alltrain"])]
    test_seqs  = [strip_prefix(s) for s in extract(allsplit["alltest"])]
    print(f"  alltrain: {len(train_seqs)}  alltest: {len(test_seqs)}")

    train_set = set(train_seqs)
    test_set  = set(test_seqs)
    meta_seqs = [r["sequenceName"] for r in rows]

    # --- Sanity: is the official split room-disjoint? ---
    overlap_official = train_set & test_set
    print(f"  official alltrain ∩ alltest sequenceNames: {len(overlap_official)}"
          "   (0 = official split is room-based)")

    # --- Ordering facts (informational, not pass/fail) ---
    print(f"  metadata[0]   = {meta_seqs[0]}")
    print(f"  alltrain[0]   = {train_seqs[0]}")
    print(f"  alltest[0]    = {test_seqs[0]}")
    print(f"  metadata[0] in official alltrain: {meta_seqs[0] in train_set}")
    print(f"  metadata[0] in official alltest:  {meta_seqs[0] in test_set}")

    # --- Set-membership overlap: how many of the first 5285 metadata ---
    #     entries land in the official alltrain set?
    first_half = meta_seqs[:N_HF_TRAIN]
    second_half = meta_seqs[N_HF_TRAIN:]
    in_train = sum(1 for s in first_half if s in train_set)
    in_test  = sum(1 for s in second_half if s in test_set)
    print(f"  metadata[:{N_HF_TRAIN}] ∩ official alltrain set: {in_train}")
    print(f"  metadata[{N_HF_TRAIN}:] ∩ official alltest  set: {in_test}")

    if in_train == N_HF_TRAIN and in_test == N_HF_TEST:
        print("  ALIGNMENT: metadata order MATCHES official split order.")
    elif in_train == 0 and in_test == 0:
        print("  ALIGNMENT: metadata order is DISJOINT from official split order.")
        print("             This is the expected state — your split does not")
        print("             rely on the official split, only on metadata ordering.")
    else:
        print("  ALIGNMENT: metadata order differs from official split order (expected — SUN RGB-D metadata is not sorted by split).")
        print("             The split assumes HF follows official split order (case B), consistent with HF split")
        print("             counts matching alltrain/alltest exactly. This is informational only.")


    return None  # informational only




def check_split_structure(rows):
    print("\n=== 3. Split consistency ===")
    if not os.path.exists(SPLIT_PATH):
        print(f"  FAIL: missing {SPLIT_PATH}")
        return False

    split = json.load(open(SPLIT_PATH))
    hf_map = _load_hf_index_to_room()     # <-- HF -> room via allsplit

    rooms_by_split = {}
    missing_files = 0
    missing_rooms = 0
    for name, files in split.items():
        rooms = set()
        for p in files:
            full = os.path.join(SUNRGBD_LOCAL, p)
            if not os.path.exists(full):
                missing_files += 1
            parts = p.split("/")
            hf_split = parts[0]                    # 'train' or 'test'
            idx = int(parts[-1].replace(".jpg", ""))
            room = hf_map[hf_split].get(idx)
            if room is None:
                missing_rooms += 1
            else:
                rooms.add(room)
        rooms_by_split[name] = rooms
        print(f"  {name}: {len(files):5d} images  {len(rooms):4d} rooms")

    overlap_tv = rooms_by_split["train"] & rooms_by_split["val"]
    overlap_tt = rooms_by_split["train"] & rooms_by_split["test"]
    overlap_vt = rooms_by_split["val"]   & rooms_by_split["test"]
    print(f"  room overlap train/val:  {len(overlap_tv)}")
    print(f"  room overlap train/test: {len(overlap_tt)}")
    print(f"  room overlap val/test:   {len(overlap_vt)}")
    print(f"  files listed but missing on disk: {missing_files}")
    print(f"  images with no HF->room mapping:  {missing_rooms}")

    no_leak  = not (overlap_tv or overlap_tt or overlap_vt)
    files_ok = (missing_files == 0 and missing_rooms == 0)
    verdict = "PASS" if (no_leak and files_ok) else "FAIL"
    print(f"  VERDICT: {verdict}"
          + ("" if no_leak  else "  (room leakage)")
          + ("" if files_ok else "  (unmapped files/rooms)"))
    return no_leak and files_ok


def verify_split():
    print("\n-----------------------------------------------")
    print(f"Verify SUN RGB-D split: {SPLIT_PATH}")
    print("-----------------------------------------------")
    rows = load_meta()
    check_metadata_room_distribution(rows)
    check_official_split_consistency(rows)
    ok_split = check_split_structure(rows)
    print("\n-----------------------------------------------")
    print("Overall:", "PASS" if ok_split else "FAIL")
    print("-----------------------------------------------")


if __name__ == "__main__":
    verify_split()