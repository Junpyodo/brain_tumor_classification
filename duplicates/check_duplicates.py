#!/usr/bin/env python3
"""뇌종양 MRI 데이터셋의 중복 이미지 검사 (이 파일 하나로 완결).

저장소(src/)를 import하지 않는다. 필요한 함수가 전부 이 파일 안에 있다.

사용법 (이 파일이 있는 폴더에서):
    python3 -m venv .venv && source .venv/bin/activate
    pip install datasets pillow numpy
    python3 check_duplicates.py

옵션:
    --method both        dhash와 md5를 함께 검사 (기본은 dhash만)
    --examples 10        겹치는 이미지 예시를 최대 10쌍 그림으로 저장 (기본 5, 0이면 안 만듦)

결과는 이 파일 옆의 duplicate_report/ 폴더에 저장된다.
    duplicate_groups.csv : 중복 그룹 전체 목록 (hash, split, index, label)
    examples/            : split 사이에 겹치는 이미지의 눈으로 확인용 그림
"""
import argparse
import csv
import hashlib
import os
from collections import defaultdict
from itertools import combinations

import numpy as np
from PIL import Image

DATASET_ID = "PranomVignesh/MRI-Images-of-Brain-Tumor"


# ---------------------------------------------------------------- 이미지 지문
def image_hash(img, method="dhash", hash_size=16):
    """dhash: 리사이즈/재압축에도 잘 안 변함. md5: 거의 바이트 단위로 같은 것만."""
    gray = img.convert("L")
    if method == "md5":
        small = gray.resize((32, 32))
        return hashlib.md5(np.asarray(small).tobytes()).hexdigest()
    small = np.asarray(gray.resize((hash_size + 1, hash_size)), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return np.packbits(bits).tobytes().hex()


def hash_split(split, methods, name):
    """이미지를 한 장씩 읽어 지문과 라벨만 남긴다 (이미지를 메모리에 쌓지 않음)."""
    hashes = {m: [] for m in methods}
    labels, failed = [], []
    n = len(split)
    for i, ex in enumerate(split):
        labels.append(ex["label"])
        try:
            for m in methods:
                hashes[m].append(image_hash(ex["image"], m))
        except Exception:
            failed.append(i)
            for m in methods:
                if len(hashes[m]) < i + 1:
                    hashes[m].append(None)
        if (i + 1) % 200 == 0 or i + 1 == n:
            print(f"  [{name}] {i + 1}/{n}", end="\r", flush=True)
    print()
    return hashes, labels, failed


# ---------------------------------------------------------------- 중복 분석
def find_groups(hash_lists):
    """hash_lists: {split: [hash...]} -> {hash: [(split, idx), ...]} 중 2개 이상인 것만."""
    seen = defaultdict(list)
    for name, hs in hash_lists.items():
        for i, h in enumerate(hs):
            if h is not None:
                seen[h].append((name, i))
    return {h: locs for h, locs in seen.items() if len(locs) > 1}


def summarize(groups, labels):
    """split 내부 중복, split 간 겹침, 같은 이미지인데 라벨이 다른 경우를 센다."""
    within, cross, conflicts = defaultdict(int), defaultdict(int), []
    for locs in groups.values():
        names = [n for n, _ in locs]
        for n in set(names):
            if names.count(n) > 1:
                within[n] += names.count(n) - 1       # 남는 사본 수
        for a, b in combinations(sorted(set(names)), 2):
            cross[f"{a}&{b}"] += 1                     # 겹치는 이미지 그룹 수
        if len({labels[n][i] for n, i in locs}) > 1:
            conflicts.append(locs)
    return dict(within), dict(cross), conflicts


# ---------------------------------------------------------------- 저장
def save_csv(groups, labels, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hash", "split", "index", "label"])
        for h, locs in groups.items():
            for n, i in locs:
                w.writerow([h, n, i, labels[n][i]])


def save_examples(groups, splits, out_dir, limit):
    """split 사이에 겹치는 그룹의 이미지를 나란히 붙여 저장 (눈으로 확인용)."""
    os.makedirs(out_dir, exist_ok=True)
    k = 0
    for locs in groups.values():
        if len({n for n, _ in locs}) < 2:
            continue
        tiles = [splits[n][i]["image"].convert("RGB").resize((256, 256)) for n, i in locs[:3]]
        canvas = Image.new("RGB", (256 * len(tiles), 256))
        for j, t in enumerate(tiles):
            canvas.paste(t, (256 * j, 0))
        tag = "_".join(f"{n}{i}" for n, i in locs[:3])
        canvas.save(os.path.join(out_dir, f"cross_{k:02d}_{tag}.png"))
        k += 1
        if k >= limit:
            break
    return k


# ---------------------------------------------------------------- 실행
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["dhash", "md5", "both"], default="dhash")
    ap.add_argument("--examples", type=int, default=5)
    args = ap.parse_args()
    methods = ["dhash", "md5"] if args.method == "both" else [args.method]

    from datasets import load_dataset   # 설치 안 돼 있으면 여기서 안내 메시지가 뜸
    print("데이터셋 불러오는 중 (처음 한 번은 다운로드가 있어요)...")
    ds = load_dataset(DATASET_ID)
    names = ds["train"].features["label"].names
    print("splits:", {n: len(p) for n, p in ds.items()}, "| classes:", names)

    hash_lists = {m: {} for m in methods}
    labels = {}
    for name, part in ds.items():
        hs, labels[name], failed = hash_split(part, methods, name)
        for m in methods:
            hash_lists[m][name] = hs[m]
        if failed:
            print(f"  [{name}] 읽지 못한 이미지 {len(failed)}장: {failed[:10]}")

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "duplicate_report")
    os.makedirs(out_dir, exist_ok=True)

    for m in methods:
        groups = find_groups(hash_lists[m])
        within, cross, conflicts = summarize(groups, labels)
        print(f"\n===== {m} =====")
        print("중복 그룹 수      :", len(groups))
        print("같은 split 안 중복:", within or "없음")
        print("split 간 겹침     :", cross or "없음")
        print("라벨이 다른 중복  :", len(conflicts))
        if cross:
            print("-> split 사이에 같은 이미지가 있어요. test 정확도가 부풀려졌을 수 있어요.")
        if m == methods[0]:
            save_csv(groups, labels, os.path.join(out_dir, "duplicate_groups.csv"))
            if args.examples and cross:
                k = save_examples(groups, ds, os.path.join(out_dir, "examples"), args.examples)
                print(f"겹치는 이미지 예시 {k}개를 duplicate_report/examples/ 에 저장했어요.")
    print("\n결과 파일:", out_dir)


if __name__ == "__main__":
    main()
