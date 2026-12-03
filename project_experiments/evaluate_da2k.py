"""Evaluate the unmodified Depth Anything V2 Small checkpoint on DA-2K.

Standalone script: does not change any of the researchers' files.
Run from the repository root:
  python project_experiments/evaluate_da2k.py --dataset-root data/DA-2K --max-images 10

DA-2K point coordinates are [row, column] and point1 is the closer point.
The Depth Anything V2 relative-depth output uses larger values for nearer points.
"""

import argparse
import csv
import json
import random
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def locate_annotations(dataset_root):
    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder does not exist: {root}")
    found = list(root.rglob('annotations.json'))
    if not found:
        raise FileNotFoundError(f"No annotations.json found inside {root}")
    if len(found) != 1:
        raise RuntimeError(f"Multiple annotations.json files found; please point --dataset-root to the intended one: {found}")
    return found[0]


def normalized_key(path):
    return unicodedata.normalize('NFC', str(path).replace('\\', '/')).casefold().lstrip('./')


def make_image_index(dataset_dir):
    """Index exact relative paths, and unique basenames as a conservative fallback."""
    by_relative = {}
    by_name = {}
    ambiguous_names = set()
    for file in dataset_dir.rglob('*'):
        if not file.is_file() or file.suffix.casefold() not in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}:
            continue
        rel = normalized_key(file.relative_to(dataset_dir))
        by_relative[rel] = file
        name = normalized_key(file.name)
        if name in by_name:
            ambiguous_names.add(name)
        else:
            by_name[name] = file
    for name in ambiguous_names:
        by_name.pop(name, None)
    return by_relative, by_name


def match_images(annotations_path):
    dataset_dir = annotations_path.parent
    with annotations_path.open('r', encoding='utf-8') as file:
        annotations = json.load(file)
    if not isinstance(annotations, dict):
        raise ValueError('Expected DA-2K annotations.json to be an object of image paths to annotation lists.')
    rel_index, name_index = make_image_index(dataset_dir)
    matches, missing = [], []
    for image_key, pairs in annotations.items():
        key = normalized_key(image_key)
        # Relative to the folder containing annotations.json; also handle a redundant DA-2K prefix.
        candidates = [key]
        folder_prefix = normalized_key(dataset_dir.name) + '/'
        if key.startswith(folder_prefix):
            candidates.append(key[len(folder_prefix):])
        path = next((rel_index[c] for c in candidates if c in rel_index), None)
        if path is None:
            path = name_index.get(normalized_key(Path(image_key.replace('\\', '/')).name))
        if path is None:
            missing.append(image_key)
            continue
        if not isinstance(pairs, list):
            raise ValueError(f'Annotation list expected for {image_key}')
        matches.append((image_key, path, pairs))
    return matches, missing


def evaluate_pairs(depth, pairs):
    """Return (correct, scored, ties, out_of_bounds). No resizing of annotation coordinates."""
    h, w = depth.shape
    correct = scored = ties = invalid = 0
    for pair in pairs:
        if pair.get('closer_point') != 'point1':
            raise ValueError('Unexpected DA-2K annotation: closer_point is not point1')
        row1, col1 = pair['point1']
        row2, col2 = pair['point2']
        # The official coordinates index native image pixels as (height, width).
        row1, col1, row2, col2 = [int(round(float(v))) for v in (row1, col1, row2, col2)]
        if not (0 <= row1 < h and 0 <= col1 < w and 0 <= row2 < h and 0 <= col2 < w):
            invalid += 1
            continue
        a = float(depth[row1, col1]); b = float(depth[row2, col2])
        if not np.isfinite(a) or not np.isfinite(b):
            invalid += 1
            continue
        scored += 1
        if a == b:
            ties += 1  # A tie is not counted as a correct ordering.
        elif a > b:
            correct += 1
    return correct, scored, ties, invalid


def load_model():
    import torch
    from depth_anything_v2.dpt import DepthAnythingV2

    model_path = REPO_ROOT / 'checkpoints' / 'depth_anything_v2_vits.pth'
    if not model_path.is_file():
        raise FileNotFoundError(f'Missing Small model checkpoint: {model_path}')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}
    model = DepthAnythingV2(**config)
    try:
        weights = torch.load(str(model_path), map_location='cpu', weights_only=True)
    except TypeError:
        weights = torch.load(str(model_path), map_location='cpu')
    model.load_state_dict(weights)
    model = model.to(device).eval()
    return model, device


def write_csv(path, records, headers):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        writer.writerows(records)


def run(args):
    annotations_path = locate_annotations(args.dataset_root)
    matches, missing = match_images(annotations_path)
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / 'unmatched_images.txt').write_text('\n'.join(missing), encoding='utf-8')
    print(f'Annotations: {annotations_path}')
    print(f'Matched images: {len(matches)}; unmatched: {len(missing)}')
    if missing:
        print(f'First unmatched annotation: {missing[0]}')
        print(f'Full list written to {args.outdir / "unmatched_images.txt"}')
    if not matches:
        raise RuntimeError('No annotated images matched. Please check the dataset extraction.')
    # Reject major extraction problems; skip a small number of known missing images with disclosure.
    if len(missing) > max(5, int(0.02 * (len(matches) + len(missing)))):
        raise RuntimeError('More than ~2% of dataset images are unmatched: check extraction before evaluating.')
    rng = random.Random(args.seed)
    rng.shuffle(matches)
    if args.max_images > 0:
        matches = matches[:args.max_images]
    print(f'Evaluating {len(matches)} annotated image(s) using the vits checkpoint.')
    model, device = load_model()
    print(f'Device: {device}; fixed input size: {args.input_size}')
    records = []
    total_correct = total_scored = total_ties = total_invalid = 0
    for idx, (key, path, pairs) in enumerate(matches, start=1):
        # imdecode can read Unicode filenames on Windows more reliably than cv2.imread.
        try:
            encoded = np.fromfile(str(path), dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        except (OSError, ValueError):
            image = None
        if image is None:
            raise RuntimeError(f'Failed to read the matched image: {path}')
        raw_depth = model.infer_image(image, args.input_size)  # Same H x W as original input.
        if raw_depth.shape != image.shape[:2]:
            raise RuntimeError(f'Model output size {raw_depth.shape} differs from image {image.shape[:2]}')
        correct, scored, ties, invalid = evaluate_pairs(raw_depth, pairs)
        total_correct += correct; total_scored += scored
        total_ties += ties; total_invalid += invalid
        records.append({
            'image': key, 'correct_pairs': correct, 'evaluated_pairs': scored,
            'ties': ties, 'invalid_pairs': invalid,
            'accuracy_percent': round(correct / scored * 100, 3) if scored else '',
        })
        print(f'[{idx}/{len(matches)}] {correct}/{scored} correct — {key}')
    write_csv(args.outdir / 'per_image.csv', records,
              ['image', 'correct_pairs', 'evaluated_pairs', 'ties', 'invalid_pairs', 'accuracy_percent'])
    if not total_scored:
        raise RuntimeError('No valid point pairs were scored.')
    accuracy = 100.0 * total_correct / total_scored
    summary = {
        'images': len(records), 'correct_pairs': total_correct, 'evaluated_pairs': total_scored,
        'ties': total_ties, 'invalid_pairs': total_invalid, 'unmatched_image_annotations': len(missing),
        'accuracy_percent': round(accuracy, 3), 'encoder': 'vits', 'input_size': args.input_size,
        'seed': args.seed,
    }
    (args.outdir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'\nCLEAN BASELINE: {total_correct}/{total_scored} pairs correct = {accuracy:.2f}%')
    print(f'Results saved to: {args.outdir}')


def main():
    parser = argparse.ArgumentParser(description='Score Depth Anything V2 Small on DA-2K relative-depth annotations.')
    parser.add_argument('--dataset-root', type=Path, default=Path('data/DA-2K'))
    parser.add_argument('--max-images', type=int, default=10,
                        help='Number of deterministically sampled images; use 0 for all valid images.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--input-size', type=int, default=518)
    parser.add_argument('--outdir', type=Path, default=Path('experiment_results/da2k_baseline'))
    args = parser.parse_args()
    if args.max_images < 0:
        parser.error('--max-images must be >= 0')
    run(args)


if __name__ == '__main__':
    main()
