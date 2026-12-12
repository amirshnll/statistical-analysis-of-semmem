import csv
from shutil import copyfile

import numpy as np
from PIL import Image, PngImagePlugin

from semmem.compare_memcat import high_score_overlap, load_score_pairs, summarize_pairs
from semmem.match_images import match


def _write(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def _texture(seed):
    x, y = np.meshgrid(np.linspace(0, 4, 192), np.linspace(0, 4, 192))
    rng = np.random.default_rng(seed)
    color = np.stack(
        [
            122
            + 80
            * np.sin(x * 2.4 + rng.uniform(0, 6))
            * np.cos(y * 3.2 + rng.uniform(0, 6)),
            108
            + 86
            * np.sin(x * 2.1 + rng.uniform(0, 6))
            * np.sin(y * 4.7 + rng.uniform(0, 6)),
            115
            + 84
            * np.cos(x * 3.9 + rng.uniform(0, 6))
            * np.sin(y * 1.4 + rng.uniform(0, 6)),
        ],
        axis=-1,
    )
    return Image.fromarray(color.astype(np.uint8))


def test_content_matching_and_paired_score_linkage(tmp_path):
    semmem_dir = tmp_path / "semmem" / "animal"
    memcat_dir = tmp_path / "memcat" / "animal" / "cat"
    semmem_dir.mkdir(parents=True)
    memcat_dir.mkdir(parents=True)
    for index in range(3):
        _texture(index).save(memcat_dir / f"target-{index}.png")
    copyfile(memcat_dir / "target-0.png", semmem_dir / "a.png")
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("tag", "different file, same pixels")
    _texture(1).save(semmem_dir / "b.png", pnginfo=metadata)
    _texture(2).resize((96, 96), Image.Resampling.LANCZOS).save(
        semmem_dir / "c.jpg", quality=86
    )
    Image.new("RGB", (192, 192), "red").save(semmem_dir / "not-shared.png")

    semmem = tmp_path / "semmem.csv"
    memcat = tmp_path / "memcat.csv"
    _write(
        semmem,
        ["image", "category", "h", "f", "n_resp", "rank"],
        [
            [name, "animal", 5 + i, 5 - i, 10, (5 + i) / 10]
            for i, name in enumerate(("a.png", "b.png", "c.jpg", "not-shared.png"))
        ],
    )
    _write(
        memcat,
        [
            "image_file",
            "category",
            "subcategory",
            "H",
            "FA",
            "n_resp",
            "memorability_wo_fa_correction",
            "memorability_w_fa_correction",
        ],
        [
            [
                f"target-{i}.png",
                "animal",
                "cat",
                60 + i,
                4,
                100,
                (60 + i) / 100,
                (56 + i) / 100,
            ]
            for i in range(3)
        ],
    )
    rows = match(
        semmem, memcat, semmem_dir.parent, memcat_dir.parents[1], tmp_path / "out"
    )
    assert [row["status"] for row in rows] == [
        "matched",
        "matched",
        "matched",
        "unmatched",
    ]
    assert [row["method"] for row in rows[:3]] == [
        "exact_file",
        "exact_pixels",
        "verified_perceptual",
    ]

    pairs, linkage, _ = load_score_pairs(
        semmem, memcat, tmp_path / "out" / "image_matches.csv"
    )
    assert len(linkage) == 4
    np.testing.assert_allclose(
        pairs["signed_difference_uncorrected"], [-0.10, -0.01, 0.08]
    )
    summary = summarize_pairs(pairs, ["animal"], 32, 7)
    overall = summary[
        (summary["scope"] == "overall") & (summary["metric"] == "spearman")
    ]
    assert overall["n_scored_pairs"].tolist() == [3, 3, 2, 2]
    np.testing.assert_allclose(overall["estimate"], 1)
    overlap = high_score_overlap(pairs).iloc[0]
    assert overlap["n_high_in_both"] == 1
    np.testing.assert_allclose(
        overlap["expected_overlap_under_categorywise_independence"], 1 / 3
    )


def test_one_memcat_image_cannot_be_confirmed_for_two_semmem_rows(tmp_path):
    semmem_dir = tmp_path / "semmem" / "animal"
    memcat_dir = tmp_path / "memcat" / "animal" / "cat"
    semmem_dir.mkdir(parents=True)
    memcat_dir.mkdir(parents=True)
    target = memcat_dir / "target.png"
    _texture(4).save(target)
    for name in ("copy1.png", "copy2.png"):
        copyfile(target, semmem_dir / name)
    semmem = tmp_path / "semmem.csv"
    memcat = tmp_path / "memcat.csv"
    _write(
        semmem,
        ["image", "category"],
        [
            ["copy1.png", "animal"],
            ["copy2.png", "animal"],
        ],
    )
    _write(
        memcat,
        ["image_file", "category", "subcategory"],
        [["target.png", "animal", "cat"]],
    )
    rows = match(
        semmem, memcat, semmem_dir.parent, memcat_dir.parents[1], tmp_path / "out"
    )
    assert {row["status"] for row in rows} == {"ambiguous"}
    assert {row["reason"] for row in rows} == {"shared_memcat_candidate"}
