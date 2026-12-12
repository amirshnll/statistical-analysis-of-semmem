import argparse
import csv
import hashlib
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

DCT = np.cos((np.arange(32) + 0.5) * np.arange(8)[:, None] * np.pi / 32)
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
FIELDS = (
    "semmem_image",
    "semmem_category",
    "semmem_path",
    "semmem_path_category",
    "semmem_manifest_path_conflict",
    "memcat_image_file",
    "memcat_category",
    "memcat_subcategory",
    "memcat_path",
    "categories_differ",
    "status",
    "method",
    "phash_distance",
    "dhash_distance",
    "aspect_log_difference",
    "rgb_mae",
    "luminance_correlation",
    "gradient_correlation",
    "reason",
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


@dataclass(frozen=True)
class Entry:
    name: str
    category: str
    subcategory: str


@dataclass
class Fingerprint:
    file_hash: bytes
    pixel_hash: bytes
    log_aspect: float
    phash: np.ndarray
    dhash: np.ndarray
    thumb: np.ndarray


def _read_manifest(path, *, memcat):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        image_field = "image_file" if memcat else "image"
        fields = [image_field, "category"] + (["subcategory"] if memcat else [])
        if not set(fields) <= set(reader.fieldnames or []):
            raise ValueError(f"{path} requires columns {', '.join(fields)}")
        entries = []
        for line, row in enumerate(reader, 2):
            parts = [(row[key] or "").strip() for key in fields]
            if any(
                not part or part in {".", ".."} or Path(part).name != part
                for part in parts
            ):
                raise ValueError(f"Invalid image key in {path}, line {line}")
            entries.append(Entry(*parts) if memcat else Entry(*parts, ""))
    keys = entries if memcat else [entry.name for entry in entries]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError(f"{path} must have nonempty, unique image keys")
    return entries


def _fingerprint(path):
    data = path.read_bytes()
    with Image.open(BytesIO(data)) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        size = image.size
        canonical = hashlib.sha256(f"{size[0]}x{size[1]}:".encode("ascii"))
        canonical.update(image.tobytes())
        gray = ImageOps.grayscale(image)
        small = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
        low = DCT @ small @ DCT.T
        ac = low.ravel()[1:]
        steps = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
        return Fingerprint(
            hashlib.sha256(data).digest(),
            canonical.digest(),
            math.log(size[0] / size[1]),
            ac >= np.median(ac),
            (steps[:, 1:] >= steps[:, :-1]).ravel(),
            np.asarray(image.resize((48, 48), Image.Resampling.LANCZOS)),
        )


def _cosine(first, second):
    norm = float(np.linalg.norm(first) * np.linalg.norm(second))
    return float(np.sum(first * second) / norm) if norm > 1e-10 else 0.0


def _verification(first, second):
    a, b = first.thumb.astype(np.float32) / 255, second.thumb.astype(np.float32) / 255
    mae = float(np.abs(a - b).mean())
    ya, yb = a @ LUMA, b @ LUMA
    luma = _cosine(ya - ya.mean(), yb - yb.mean())
    ga = np.r_[np.diff(ya, axis=0).ravel(), np.diff(ya, axis=1).ravel()]
    gb = np.r_[np.diff(yb, axis=0).ravel(), np.diff(yb, axis=1).ravel()]
    return mae, luma, _cosine(ga, gb)


class ScoredIndex:
    def __init__(self, manifest, root):
        self.entries = _read_manifest(manifest, memcat=True)
        self.paths = [
            root / item.category / item.subcategory / item.name for item in self.entries
        ]
        self.file_hashes = defaultdict(list)
        self.pixel_hashes = defaultdict(list)
        self.fingerprints = []
        for index, path in enumerate(self.paths):
            try:
                item = _fingerprint(path)
            except (OSError, ValueError, SyntaxError) as error:
                raise ValueError(
                    f"Cannot index scored MemCat image {path}: {error}"
                ) from error
            self.fingerprints.append(item)
            self.file_hashes[item.file_hash].append(index)
            self.pixel_hashes[item.pixel_hash].append(index)
        self.aspects = np.array([item.log_aspect for item in self.fingerprints])
        self.phashes = np.stack([item.phash for item in self.fingerprints])
        self.dhashes = np.stack([item.dhash for item in self.fingerprints])

    def candidates(self, query):
        byte_matches = set(self.file_hashes.get(query.file_hash, []))
        pixel_matches = set(self.pixel_hashes.get(query.pixel_hash, []))
        exact = [
            (target, "exact_file" if target in byte_matches else "exact_pixels", {})
            for target in sorted(byte_matches | pixel_matches)
        ]
        if exact:
            return exact, []

        p_distance = np.count_nonzero(self.phashes != query.phash, axis=1)
        d_distance = np.count_nonzero(self.dhashes != query.dhash, axis=1)
        aspect = np.abs(self.aspects - query.log_aspect)
        shortlist = np.flatnonzero(
            ((p_distance <= 14) | (d_distance <= 14)) & (aspect <= 0.04)
        )
        verified, review = [], []
        for target in shortlist:
            mae, luma, gradient = _verification(query, self.fingerprints[target])
            metrics = {
                "phash_distance": int(p_distance[target]),
                "dhash_distance": int(d_distance[target]),
                "aspect_log_difference": float(aspect[target]),
                "rgb_mae": mae,
                "luminance_correlation": luma,
                "gradient_correlation": gradient,
            }
            if mae <= 0.025 and luma >= 0.990 and gradient >= 0.970:
                verified.append((target, "verified_perceptual", metrics))
            elif mae <= 0.065 and luma >= 0.940 and gradient >= 0.870:
                review.append((target, "perceptual_review", metrics))
        return verified, review

    def fields(self, candidate, category):
        target, method, metrics = candidate
        entry = self.entries[target]
        return dict(
            memcat_image_file=entry.name,
            memcat_category=entry.category,
            memcat_subcategory=entry.subcategory,
            memcat_path=self.paths[target].as_posix(),
            categories_differ=category != entry.category,
            method=method,
            **metrics,
        )


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def match(semmem_manifest, memcat_manifest, semmem_root, memcat_root, output):
    queries = _read_manifest(semmem_manifest, memcat=False)
    if not semmem_root.is_dir():
        raise ValueError(f"SemMem image folder is unavailable: {semmem_root}")
    targets = ScoredIndex(memcat_manifest, memcat_root)
    by_name = defaultdict(list)
    for path in sorted(semmem_root.rglob("*")):
        if path.suffix.casefold() in IMAGE_SUFFIXES and path.is_file():
            by_name[path.name].append(path)

    records = []
    claims = Counter()
    for entry in queries:
        row = dict(semmem_image=entry.name, semmem_category=entry.category)
        expected = semmem_root / entry.category / entry.name
        paths = [expected] if expected.is_file() else by_name[entry.name]
        verified, possible = [], []
        if len(paths) != 1:
            row.update(
                status="ambiguous" if paths else "missing_image",
                reason="multiple_semmem_paths" if paths else "semmem_file_not_found",
                semmem_path=" | ".join(path.as_posix() for path in paths),
            )
        else:
            path = paths[0]
            row.update(
                semmem_path=path.as_posix(),
                semmem_path_category=path.parent.name,
                semmem_manifest_path_conflict=path.parent.name != entry.category,
            )
            try:
                query = _fingerprint(path)
            except (OSError, ValueError, SyntaxError) as error:
                row.update(status="decode_error", reason=str(error))
            else:
                verified, possible = targets.candidates(query)
                claims.update(candidate[0] for candidate in verified)
        records.append((row, verified, possible))

    mappings, review = [], []
    for row, verified, possible in records:
        if "status" not in row:
            if len(verified) > 1:
                row.update(
                    status="ambiguous", reason="multiple_verified_memcat_candidates"
                )
            elif verified and claims[verified[0][0]] > 1:
                row.update(status="ambiguous", reason="shared_memcat_candidate")
            elif verified:
                row.update(
                    targets.fields(verified[0], row["semmem_category"]),
                    status="matched",
                )
                notes = []
                if row["semmem_manifest_path_conflict"]:
                    notes.append("semmem_manifest_path_conflict")
                if row["categories_differ"]:
                    notes.append("manifest_categories_differ")
                row["reason"] = ";".join(notes)
            elif possible:
                row.update(
                    status="review", reason="similarity_below_confirmation_threshold"
                )
            else:
                row.update(
                    status="unmatched",
                    reason="no_verified_candidate_in_scored_manifest",
                )
        if row.get("semmem_manifest_path_conflict") and row["status"] != "matched":
            row["reason"] += ";semmem_manifest_path_conflict"
        mappings.append(row)
        if row.get("reason"):
            candidates = [] if row["status"] == "matched" else verified or possible
            if candidates:
                review.extend(
                    {**row, **targets.fields(candidate, row["semmem_category"])}
                    for candidate in candidates
                )
            else:
                review.append(row)

    output.mkdir(parents=True, exist_ok=True)
    _write(output / "image_matches.csv", mappings)
    _write(output / "image_match_review.csv", review)
    return mappings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semmem-csv", type=Path, default=Path("semmem-data.csv"))
    parser.add_argument("--memcat-csv", type=Path, default=Path("memcat-data.csv"))
    parser.add_argument("--semmem-images", type=Path, default=Path("dataset/semmem"))
    parser.add_argument("--memcat-images", type=Path, default=Path("dataset/memcat"))
    parser.add_argument("--out", type=Path, default=Path("outputs/semmem-memcat"))
    args = parser.parse_args()
    rows = match(
        args.semmem_csv,
        args.memcat_csv,
        args.semmem_images,
        args.memcat_images,
        args.out,
    )
    print(dict(sorted(Counter(row["status"] for row in rows).items())))
    print(
        dict(
            sorted(
                Counter(
                    row["method"] for row in rows if row["status"] == "matched"
                ).items()
            )
        )
    )
    print(
        f"Wrote {args.out / 'image_matches.csv'} and {args.out / 'image_match_review.csv'}"
    )


if __name__ == "__main__":
    main()
