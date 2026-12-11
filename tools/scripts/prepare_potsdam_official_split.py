"""Prepare the 23-train/14-test Potsdam split from the original ZIP files."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import re
from shutil import copyfileobj
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


TEST_IDS = {
    "2_13", "2_14", "3_13", "3_14", "4_13", "4_14", "4_15",
    "5_13", "5_14", "5_15", "6_13", "6_14", "6_15", "7_13",
}


def index_tiles(archive, suffix):
    pattern = re.compile(r"top_potsdam_(\d+_\d+)" + re.escape(suffix))
    members = {}
    for name in archive.namelist():
        match = pattern.fullmatch(Path(name).name)
        if match:
            tile_id = match[1]
            if tile_id in members:
                raise ValueError(f"Duplicate tile {tile_id} in {archive.filename}")
            members[tile_id] = name
    return members


def extract_tile(archive, member, directory):
    path = directory / Path(member).name
    with archive.open(member) as source, path.open("wb") as target:
        copyfileobj(source, target)
    return path


def split_tiles(root, work, tile_ids, images, masks, split, patch_format):
    image_dir = root / split / "images_1024"
    mask_dir = root / split / "masks_1024"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    image_zip, image_members = images
    mask_zip, mask_members = masks
    eroded = split == "test"
    image_suffix = "_RGB.tif"
    mask_suffix = "_label_noBoundary.tif" if eroded else "_label.tif"

    for number, tile_id in enumerate(sorted(tile_ids), 1):
        print(f"{split} {number}/{len(tile_ids)}: {tile_id}", flush=True)
        image = extract_tile(image_zip, image_members[tile_id], work)
        mask = extract_tile(mask_zip, mask_members[tile_id], work)
        patch_format((
            str(image)[:-len(image_suffix)], str(mask)[:-len(mask_suffix)],
            str(image_dir), str(mask_dir), eroded, False, True,
            "val" if eroded else "train", 1.0, 1024, 1024,
        ))
        image.unlink()
        mask.unlink()

    image_ids = {file.stem for file in image_dir.glob("*.tif")}
    mask_ids = {file.stem for file in mask_dir.glob("*.png")}
    expected = len(tile_ids) * 36 * (1 if eroded else 3)
    if len(image_ids) != expected or image_ids != mask_ids:
        raise RuntimeError(f"{split}: expected {expected} matching image/mask pairs")
    print(f"{split}: {expected} image/mask pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Directory containing the original ZIP files")
    parser.add_argument("--output-dir", type=Path, default=Path("data/potsdam_official"))
    parser.add_argument("--check-only", action="store_true", help="Verify archive members and print the split")
    args = parser.parse_args()

    with ExitStack() as stack:
        def open_tiles(filename, suffix):
            archive = stack.enter_context(ZipFile(args.data_root / filename))
            return archive, index_tiles(archive, suffix)

        images = open_tiles("2_Ortho_RGB.zip", "_RGB.tif")
        train_masks = open_tiles("5_Labels_all.zip", "_label.tif")
        test_masks = open_tiles("5_Labels_all_noBoundary.zip", "_label_noBoundary.tif")
        image_ids = set(images[1])
        train_ids = image_ids - TEST_IDS - {"7_10"}
        if (len(train_ids) != 23 or not {"7_10", "2_10"} <= image_ids
                or not TEST_IDS <= image_ids or not train_ids <= train_masks[1].keys()
                or not TEST_IDS <= test_masks[1].keys()):
            raise ValueError("Archives do not contain the expected 23 training and 14 test tile pairs")
        print("Train (23):", ", ".join(sorted(train_ids)), flush=True)
        print("Test (14):", ", ".join(sorted(TEST_IDS)), flush=True)
        print("Validation uses test. Excluded: 7_10.", flush=True)
        if args.check_only:
            return

        output = args.output_dir.resolve()
        if output.exists():
            raise FileExistsError(f"Choose a new output directory: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from potsdam_patch_split import patch_format

        with TemporaryDirectory(prefix=".potsdam-", dir=output.parent) as temporary:
            work = Path(temporary)
            staged = work / "output"
            split_tiles(staged, work, train_ids, images, train_masks, "train", patch_format)
            split_tiles(staged, work, TEST_IDS, images, test_masks, "test", patch_format)
            staged.rename(output)
        print(f"Output: {output}")


if __name__ == "__main__":
    main()
