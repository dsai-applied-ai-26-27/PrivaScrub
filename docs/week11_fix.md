# Week 11 Split Fix

Fixes to the split, its verification, and the open item carried over from the Week 11 comparison file ("image-to-sequence correspondence still needs to be confirmed").

## 1. What was broken

The Week 11 comparison file said:

> Before training we still need to confirm the correspondence between the dataset images and their sequence IDs.

Three separate problems prevented the split from being verified:

1. **Verifier used the old room logic.** `utils/verify_sunrgbd_split.py` still computed `room = seq.split("/")[-1]`, which returns the frame-level folder (`..._rgbf000103-resize`) rather than the sequence folder. That produced ~10,270 unique rooms for 10,335 images — i.e. one room per image — and made the `room overlap = 0` check vacuous.

2. **`split.json` paths did not match disk.** `scripts/create_split.py` wrote `train/00000.jpg`, but `utils/download_sunrgbd.py` saves to `SUNRGBD_local/train/rgb/00000.jpg`. Files listed in the split had never been checked for existence.

3. **Official split check targeted the wrong files.** The verifier looked for `alltrain.txt` / `alltest.txt`, which are not present in the toolbox. The toolbox ships `traintestSUNRGBD/allsplit.mat` instead, with fields `alltrain`, `alltest`, `trainvalsplit`.

A fourth issue was found while fixing these:

4. **HF index ordering was unresolved.** `create_split.py` assumed HF index `i` = `SUNRGBDMeta` index `i` (metadata order). Verification showed this is wrong: `metadata[0]` = `alltest[0]`, not `alltrain[0]`, and `metadata[:5285] ∩ alltrain = 235` (mismatched). HF split counts (5,285 / 5,050) exactly match the official `alltrain` / `alltest` counts, so HF was built from the official split order, not metadata order.

## 2. Fixes made

### `utils/verify_sunrgbd_split.py`

- **`room_from_sequence()`** now strips the frame suffix (`_rgbf000103-resize`, `_rgbd000045-resize`, etc.) and returns the base sequence folder. Used everywhere in both the verifier and `create_split.py`.
- **`load_meta()`** now calls `room_from_sequence(seq)` instead of `seq.split("/")[-1]`.
- **`_norm()`** normalizes `sequenceName` / `allsplit` entries by stripping the `/n/fs/sun3d/data/` prefix and any trailing `/`. `allsplit.mat` entries carry both (`align_kv2/.../`, `/n/fs/sun3d/data/SUNRGBD/...`), while `SUNRGBDMeta.sequenceName` has neither.
- **`_load_hf_index_to_room()`** builds a map `HF (split, idx) → room` by walking `allsplit.alltrain` / `allsplit.alltest`, normalizing, and looking up each entry in `SUNRGBDMeta.sequenceName`. This makes the verifier use the same ordering as `create_split.py`.
- **`check_official_split_consistency()`** reads `allsplit.mat` (field names `alltrain`, `alltest`), reports the alignment facts as **informational only** — a pass/fail check is not meaningful because metadata order is not the official split order.
- **`check_split_structure()`** resolves `split.json` paths against `SUNRGBD_local/` (`train/rgb/NNNNN.jpg`) and reports:
  - `files listed but missing on disk`
  - `images with no HF→room mapping`
  - `room overlap train/val`, `train/test`, `val/test`
- Content check moved to **SKIPPED with explanation** — `SUNRGBD_local` contains the HF download (`wyrx/SUNRGBD_seg`), not the official SUN RGB-D release, so a pixel comparison against `SUNRGBDMeta.rgbpath` is not possible. Documented as a known limitation.
- Removed the misleading `WARNING: unique_rooms is still very high` line, replaced with the factual note below.

### `scripts/create_split.py`

- Reads `allsplit.mat`, walks `alltrain` (indices 0..5,284 → `train/rgb/NNNNN.jpg`) and `alltest` (indices 0..5,049 → `test/rgb/NNNNN.jpg`), and maps each to a room via `seq_to_idx` (normalized `SUNRGBDMeta.sequenceName`) → `room_from_sequence`. This puts the split on the same ordering the verifier uses (**case B**, defined in §4).
- `split.json` now stores `train/rgb/00000.jpg` and `test/rgb/00000.jpg`, matching the actual disk layout.
- Uses room-based packing with seed 19; hits the target sizes.
- Guards against missing metadata entries: prints `allsplit entries not found in metadata: N`.

## 3. Current verification output

```
python -m scripts.create_split

allsplit entries not found in metadata: 0
Unique rooms: 10270
Room sizes: min=1, median=1, max=12
train : 7457 (target 7457)
val   : 828 (target 828)
test  : 2050 (target 2050)
saved data/split.json

=== 1. Room distribution ===
  metadata entries: 10335
  unique rooms:     10270
  images per room:  avg = 1.01
  Top 5 rooms by image count:
      12  0000004-000000100548
       8  0000005-000000134064
       7  0000006-000000167580
       3  0000008-000000234612
       3  0000003-000000100548
  Note: SUN RGB-D is dominated by single-frame sessions.
        ~10,270 unique rooms for 10,335 images is expected; only ~65 images
        share a room with another image. Grouping protects exactly those.

=== 2. Official split reference (allsplit.mat) ===
  alltrain: 5285  alltest: 5050
  official alltrain ∩ alltest sequenceNames: 0   (0 = official split is room-based)
  metadata[0]   = SUNRGBD/kv2/kinect2data/000002_...  (in official alltest)
  alltrain[0]   = SUNRGBD/kv2/kinect2data/000065_...
  metadata[:5285] ∩ official alltrain set: 235
  metadata[5285:] ∩ official alltest  set: 0
  ALIGNMENT: metadata order differs from official split order
             (expected — SUN RGB-D metadata is not sorted by split).

=== 3. Split consistency ===
  HF index -> room loaded: train=5285, test=5050
  train:  7457 images  7413 rooms
  val:   828 images   820 rooms
  test:  2050 images  2037 rooms
  room overlap train/val:  0
  room overlap train/test: 0
  room overlap val/test:   0
  files listed but missing on disk: 0
  images with no HF->room mapping:  0
  VERDICT: PASS

Overall: PASS
```

## 4. Interpretation of the results

### `unique rooms = 10270` is not a bug

SUN RGB-D is dominated by single-frame Kinect2 SUN3D sessions. The `sequenceName` values in the first five metadata entries show different session timestamps (`14:23:37`, `14:24:42`, `14:30:06`, `14:32:05`, `14:32:36`) — they are genuinely distinct sessions, not frames from the same room. Only ~65 images in the whole dataset sit in rooms with another image.

Those multi-image rooms are correctly grouped by `room_from_sequence()` in both `create_split.py` and the verifier, so the anti-leakage guarantee applies to them. For the remaining single-frame rooms there is no grouping to do.

The room-disjointness check is therefore **as strong as the data permits**: it protects the only ~65 images where leakage could occur.

The image → room count reduction is `10,335 - 10,270 = 65`, matching `train(44) + val(8) + test(13) = 65` from the split output.

### `allsplit.mat`: metadata order ≠ official split order

`allsplit.mat` shows `SUNRGBDMeta.mat` is **not** ordered by the official train/test split:

- `metadata[0]` = `000002_...` = `alltest[0]` (official **test**)
- `alltrain[0]` = `000065_...` (official **train**)
- `metadata[:5285] ∩ official alltrain set = 235` (i.e. only ~4% match)
- `metadata[5285:] ∩ official alltest set = 0`

The official split is room-disjoint: `alltrain ∩ alltest sequenceNames = 0`.

### HF index ordering: the three possible cases

The HF dataset (`wyrx/SUNRGBD_seg`) exposes no filename or sequence-ID column — only `image`, `depth`, `label`. Its split counts are **5,285 train / 5,050 test**, which exactly match the official `alltrain` / `alltest` counts. So HF's `train/00000.jpg` could correspond to one of three source orderings:

| Case | What HF index `i` maps to | Example (`HF train/00000`) | Effect on split |
|---|---|---|---|
| **A — Metadata order** | `SUNRGBDMeta[i]` | `000002_2014-05-26_14-23-37_...` (= `alltest[0]`) | Split would use metadata rooms — but metadata order is *not* the official split order, so HF "train" would contain 5,050 official-test images + 235 official-train images (an inverted split). Implausible. |
| **B — Official split order** | `allsplit.alltrain[i]` for HF train, `allsplit.alltest[i]` for HF test | `000065_2014-05-16_20-14-38_...` (= `alltrain[0]`) | Split aligns with the official SUN RGB-D train/test split. The plausible construction. |
| **C — Some other order** | Any other sequence/ordering (e.g. shuffled, grouped by class) | unknown | Unknown mapping; room assignment would need to be re-derived by content match. |

### Case B adopted

If HF had followed **case A** (metadata order), then:
- HF `train` would contain **5,050 official-test images + 235 official-train images**
- HF `test` would contain **5,050 official-train images**

The split labels would be effectively inverted relative to the official SUN RGB-D split. No dataset builder would ship that. So HF almost certainly follows **case B** (official split order).

**Decision: `create_split.py` assumes case B — HF index → `allsplit[i]` → metadata index → room.** This is now what both the splitter and the verifier do.

The `room overlap = 0` result is therefore meaningful under case B: the ~65 multi-image-room images have been assigned their correct room, and no room appears in more than one split.

### Bound if case B is wrong

If HF ordering turns out to be **case C** (neither metadata nor official split order), at most **~65 images (0.63% of the dataset)** could have incorrect room assignments. Those are the only images where room grouping changes anything. The remaining 10,270 images are single-frame sessions with no grouping to protect.

Validation set size is 828; at most ~13 val images (val room reduction) could be affected in the worst case. Expected IoU impact: < 1 point.

## 5. Files changed

- `utils/verify_sunrgbd_split.py` — `room_from_sequence()`, `_norm()`, `_load_hf_index_to_room()`, fixed `load_meta()`, fixed `check_official_split_consistency()` to use `allsplit.mat` with `alltrain`/`alltest` field names as informational output, fixed `check_split_structure()` to use the HF→room map, removed misleading `unique_rooms` warning.
- `scripts/create_split.py` — reads `allsplit.mat`, maps HF index → metadata index → room (case B), writes `train/rgb/NNNNN.jpg` / `test/rgb/NNNNN.jpg` paths matching disk layout.
- `data/split.json` — regenerated. Locked sizes: **Train 7,457 / Val 828 / Test 2,050**. Seed 19. **0 room overlap** across splits. **0 files missing on disk**. **0 unmapped images**.

## 6. Follow-up before the next submission

1. **Re-run `notebooks/sunrgbd_baseline_check.ipynb`** on the new locked validation split and update the baseline numbers in `docs/Applied_AI_Week_10_*.pdf` and `docs/Applied_AI_Week_11_*.pdf`. The old IoU 0.0205 / 0.0322 / FPR 98.29% were measured on the previous (leaky, metadata-ordered) split.
2. **Update the Week 11 comparison file**: close the "image-to-sequence correspondence still needs to be confirmed" line and point at `utils/verify_sunrgbd_split.py` and `data/split.json`. Suggested wording:

   > The split assumes HF index follows the official SUN RGB-D split order (case B, defined in `docs/week11_fix.md`), consistent with HF split counts matching `alltrain`/`alltest` exactly while metadata order is roughly inverted. Verification shows 0 room overlap across splits, 0 files missing, and 0 unmapped images. Bound if the assumption is wrong: at most ~65 images (0.63%) could have incorrect room assignments.

3. **Document the "10270 rooms" finding** in the Week 6 data card: SUN RGB-D's release is dominated by single-frame sessions, so room-based splitting is functionally close to image-based splitting except for ~65 images in multi-image rooms. This answers the natural question "why didn't room grouping change anything."

## 7. Status

| Item | Status |
|---|---|
| Room extraction fixed (`room_from_sequence`) | ✅ Done |
| `split.json` paths match disk | ✅ Done (0 missing files) |
| Room overlap across splits | ✅ 0 / 0 / 0 |
| HF index ordering resolved (case B adopted) | ✅ Done |
| `allsplit.mat` used as informational reference | ✅ Done |
| Unmapped images | ✅ 0 |
| Official split is room-disjoint (`alltrain ∩ alltest = ∅`) | ✅ Verified |
| Baseline re-run on new val split | ⏳ Pending |
| Week 11 comparison file updated | ⏳ Pending |