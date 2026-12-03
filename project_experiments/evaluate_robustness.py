"""Evaluate Depth Anything V2 robustness and two input-preprocessing changes on DA-2K.

Place NEXT TO evaluate_da2k.py in project_experiments/. No research code is changed.

Example (from repository root):
  python project_experiments/evaluate_robustness.py --dataset-root data/DA-2K --max-images 100 --seed 42 --save-previews 3

Uses the *identical* deterministic selection and annotated point evaluation from
our verified evaluate_da2k.py script. No per-image display normalization is used
for scoring; raw floating-point depth values are compared at annotated points.
"""

import argparse
import csv
import json
import random
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from evaluate_da2k import (  # Run from the same folder as the working baseline evaluator.
    evaluate_pairs,
    load_model,
    locate_annotations,
    match_images,
)


# Group, severity, label; same settings as generate_degradations.py.
VARIANT_DEFS = [
    ('baseline', 'clean', 'Clean'),
    *[('blur', f'sigma_{v}', f'Blur sigma={v}') for v in (1, 3, 5)],
    *[('brightness', f'{int(v * 100)}pct', f'Brightness {int(v * 100)}%') for v in (0.75, 0.50, 0.25)],
    *[('noise', f'sigma_{v}', f'Noise sigma={v}') for v in (10, 25, 50)],
    *[('resolution', f'{str(v).replace(".", "_")}x', f'Resolution {v * 100:g}%') for v in (0.50, 0.25, 0.125)],
    *[('brightness_clahe', f'{int(v * 100)}pct', f'Brightness {int(v * 100)}% + CLAHE') for v in (0.75, 0.50, 0.25)],
    *[('brightness_gamma', f'{int(v * 100)}pct', f'Brightness {int(v * 100)}% + Gamma') for v in (0.75, 0.50, 0.25)],
]


def load_bgr(path):
    """Unicode-safe on Windows for DA-2K filenames."""
    try:
        buffer = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except (OSError, ValueError, cv2.error):
        img = None
    if img is None:
        raise OSError(f'Cannot read image: {path}')
    return img


def darken(image, scale):
    return np.clip(image.astype(np.float32) * scale, 0, 255).astype(np.uint8)


def apply_clahe(image):
    """Local contrast enhancement on luminance, preserving LAB color components."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
    return cv2.cvtColor(cv2.merge([lightness, channel_a, channel_b]), cv2.COLOR_LAB2BGR)


def apply_gamma(image, gamma=0.5):
    """Gamma <1 brightens the input. gamma=0.5 is fixed for all trials."""
    table = np.clip((np.arange(256, dtype=np.float32) / 255.0) ** gamma * 255, 0, 255).astype(np.uint8)
    return cv2.LUT(image, table)


def degraded_versions(image, seed):
    """Create each image degradation once; modified pipeline uses identical dark image."""
    versions = OrderedDict([(('baseline', 'clean'), image)])
    for sigma in (1, 3, 5):
        versions[('blur', f'sigma_{sigma}')] = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
    for scale in (0.75, 0.50, 0.25):
        versions[('brightness', f'{int(scale * 100)}pct')] = darken(image, scale)
    rng = np.random.default_rng(seed)
    for sigma in (10, 25, 50):
        noise = rng.normal(0, sigma, size=image.shape)
        versions[('noise', f'sigma_{sigma}')] = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    h, w = image.shape[:2]
    for scale in (0.50, 0.25, 0.125):
        reduced = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        versions[('resolution', f'{str(scale).replace(".", "_")}x')] = cv2.resize(reduced, (w, h), interpolation=cv2.INTER_LINEAR)
    for scale in (0.75, 0.50, 0.25):
        key = f'{int(scale * 100)}pct'
        dark = versions[('brightness', key)]
        versions[('brightness_clahe', key)] = apply_clahe(dark)
        versions[('brightness_gamma', key)] = apply_gamma(dark)
    assert len(versions) == len(VARIANT_DEFS), f'Expected {len(VARIANT_DEFS)} variants, got {len(versions)}'
    return versions


def compute_accuracy(correct, scored):
    return 100.0 * correct / scored if scored else None


def write_csv(path, rows, columns):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _synchronize(device):
    if device == 'cuda':
        import torch
        torch.cuda.synchronize()


def _rgb_depth(depth, baseline_depth, width=500):
    """One common baseline scale for the comparison; never used for scoring."""
    lo, hi = float(np.nanmin(baseline_depth)), float(np.nanmax(baseline_depth))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-9:
        norm = np.zeros_like(depth, dtype=np.uint8)
    else:
        norm = np.clip((depth - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    return _resize_to_width(bgr, width)


def _resize_to_width(img, width=500):
    h, w = img.shape[:2]
    return cv2.resize(img, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA if w > width else cv2.INTER_LINEAR)


def save_comparison(path, original, modified, baseline_depth, modified_depth, label):
    """Original & modified RGB + depth outputs, normalized to SAME clean depth scale."""
    width = 440
    rgb_original = _resize_to_width(original, width)
    rgb_modified = _resize_to_width(modified, width)
    depth_original = _rgb_depth(baseline_depth, baseline_depth, width)
    depth_modified = _rgb_depth(modified_depth, baseline_depth, width)
    height = max(panel.shape[0] for panel in (rgb_original, rgb_modified, depth_original, depth_modified))
    panel_list = []
    for panel in (rgb_original, rgb_modified, depth_original, depth_modified):
        if panel.shape[0] != height:
            panel = cv2.resize(panel, (width, height))
        panel_list.append(panel)
    grid = np.concatenate(panel_list, axis=1)
    label_area = np.full((44, grid.shape[1], 3), 25, dtype=np.uint8)
    cv2.putText(label_area, label[:115], (15, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    combined = np.concatenate((label_area, grid), axis=0)
    ok, encoded = cv2.imencode('.png', combined)
    if not ok:
        raise OSError(f'Unable to encode preview: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(path))


def save_plots(summary, outdir):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not available; skipping charts (CSV results still saved).')
        return
    baseline = next(x['accuracy_percent'] for x in summary if x['group'] == 'baseline')
    # Separate chart with degradation comparisons, and improvement comparisons.
    degradation = [x for x in summary if x['group'] in ('blur', 'brightness', 'noise', 'resolution')]
    labels = [x['label'].replace('Brightness ', 'Dark ').replace('Resolution ', 'Res ') for x in degradation]
    values = [x['accuracy_percent'] if x['accuracy_percent'] is not None else 0 for x in degradation]
    fig, ax = plt.subplots(figsize=(15, 5.5))
    ax.bar(range(len(values)), values)
    ax.axhline(baseline, linestyle='--', linewidth=1.3, label=f'Clean baseline {baseline:.2f}%')
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha='right')
    ax.set_ylabel('Depth-ordering accuracy (%)')
    ax.set_ylim(0, 105)
    ax.legend()
    ax.set_title('Depth Anything V2 — Robustness to Input Degradation')
    fig.tight_layout()
    fig.savefig(outdir / 'robustness_accuracy.png', dpi=160)
    plt.close(fig)

    enhancements = [x for x in summary if x['group'] in ('brightness', 'brightness_clahe', 'brightness_gamma')]
    ordered = []
    for key in ('75pct', '50pct', '25pct'):
        for group in ('brightness', 'brightness_clahe', 'brightness_gamma'):
            ordered.append(next(x for x in enhancements if x['group'] == group and x['severity'] == key))
    fig, ax = plt.subplots(figsize=(12, 5.5))
    xpos = np.arange(3)
    for offset, group, name in [(-0.25, 'brightness', 'Original pipeline'), (0, 'brightness_clahe', '+ CLAHE'), (0.25, 'brightness_gamma', '+ Gamma')]:
        values = [next(x['accuracy_percent'] for x in ordered if x['group'] == group and x['severity'] == key) for key in ('75pct', '50pct', '25pct')]
        ax.bar(xpos + offset, [v if v is not None else 0 for v in values], width=0.23, label=name)
    ax.axhline(baseline, linestyle='--', linewidth=1.3, label=f'Clean baseline {baseline:.2f}%')
    ax.set_xticks(xpos, ['75% brightness', '50% brightness', '25% brightness'])
    ax.set_ylabel('Depth-ordering accuracy (%)')
    ax.set_ylim(0, 105)
    ax.set_title('Depth Anything V2 — Low-light Preprocessing Comparison')
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / 'enhancement_accuracy.png', dpi=160)
    plt.close(fig)


def run(args, load_model_fn=load_model):
    annotations = locate_annotations(args.dataset_root)
    matches, unmatched = match_images(annotations)
    if not matches:
        raise ValueError('No valid dataset images found.')
    if len(unmatched) > max(5, int(0.02 * (len(matches) + len(unmatched)))):
        raise ValueError('Too many unmatched images: check dataset extraction.')
    rng = random.Random(args.seed)
    rng.shuffle(matches)
    if args.max_images:
        matches = matches[:args.max_images]
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / 'unmatched_images.txt').write_text('\n'.join(unmatched), encoding='utf-8')
    print(f'Annotations: {annotations}')
    print(f'Using {len(matches)} images (seed={args.seed}), {len(unmatched)} unmatched annotations. Code files in original repository are unchanged.')
    model, device = load_model_fn()
    print(f'Device={device}; model=vits; input size={args.input_size}; variants per image={len(VARIANT_DEFS)}')

    totals = { (group, severity): {'correct': 0, 'scored': 0, 'ties': 0, 'invalid': 0, 'total_time_ms': 0.0} for group, severity, _ in VARIANT_DEFS }
    per_image_rows = []
    for index, (name, path, pairs) in enumerate(matches):
        original = load_bgr(path)
        variants = degraded_versions(original, args.seed + index)
        baseline_depth = None
        for group, severity, label in VARIANT_DEFS:
            variant = variants[(group, severity)]
            _synchronize(device)
            start = time.perf_counter()
            depth = model.infer_image(variant, args.input_size)
            _synchronize(device)
            duration_ms = (time.perf_counter() - start) * 1000
            if depth.shape != original.shape[:2]:
                raise ValueError(f'Depth shape {depth.shape} != original shape {original.shape[:2]} for {name}')
            correct, scored, ties, invalid = evaluate_pairs(depth, pairs)
            record = totals[(group, severity)]
            record['correct'] += correct
            record['scored'] += scored
            record['ties'] += ties
            record['invalid'] += invalid
            record['total_time_ms'] += duration_ms
            per_image_rows.append({
                'image': name, 'group': group, 'severity': severity, 'label': label,
                'correct_pairs': correct, 'evaluated_pairs': scored, 'ties': ties,
                'invalid_pairs': invalid, 'accuracy_percent': round(compute_accuracy(correct, scored), 3) if scored else '',
                'inference_ms': round(duration_ms, 2),
            })
            if group == 'baseline':
                baseline_depth = depth
            if index < args.save_previews and group != 'baseline':
                save_comparison(args.outdir / 'previews' / f'image_{index:03d}' / f'{group}_{severity}.png',
                                original, variant, baseline_depth, depth, label)
        print(f'[{index + 1}/{len(matches)}] {name}')
    if not matches:
        raise ValueError('No images evaluated.')

    summary_rows = []
    for group, severity, label in VARIANT_DEFS:
        tally = totals[(group, severity)]
        summary_rows.append({
            'group': group, 'severity': severity, 'label': label,
            'images': len(matches), 'correct_pairs': tally['correct'], 'evaluated_pairs': tally['scored'],
            'ties': tally['ties'], 'invalid_pairs': tally['invalid'],
            'accuracy_percent': round(compute_accuracy(tally['correct'], tally['scored']), 3) if tally['scored'] else None,
            'mean_inference_ms': round(tally['total_time_ms'] / len(matches), 2),
        })
    write_csv(args.outdir / 'summary.csv', summary_rows,
              ['group', 'severity', 'label', 'images', 'correct_pairs', 'evaluated_pairs', 'ties', 'invalid_pairs', 'accuracy_percent', 'mean_inference_ms'])
    write_csv(args.outdir / 'per_image_variants.csv', per_image_rows,
              ['image', 'group', 'severity', 'label', 'correct_pairs', 'evaluated_pairs', 'ties', 'invalid_pairs', 'accuracy_percent', 'inference_ms'])
    (args.outdir / 'metadata.json').write_text(json.dumps({
        'images': len(matches), 'seed': args.seed, 'input_size': args.input_size, 'encoder': 'vits',
        'unmatched_annotations': len(unmatched), 'variant_count': len(VARIANT_DEFS),
        'note': 'Predictions scored on raw depth values at DA-2K annotated points; larger means nearer. Matched images and same parameters across variants.',
    }, indent=2), encoding='utf-8')
    save_plots(summary_rows, args.outdir)
    clean = summary_rows[0]
    print(f"\nCLEAN BASELINE: {clean['correct_pairs']}/{clean['evaluated_pairs']} = {clean['accuracy_percent']:.2f}%")
    print(f'Results written to {args.outdir}')
    return summary_rows


def main():
    parser = argparse.ArgumentParser(description='Run all four DA-2K robustness experiments and test CLAHE/gamma preprocessing.')
    parser.add_argument('--dataset-root', type=Path, default=Path('data/DA-2K'))
    parser.add_argument('--max-images', type=int, default=10, help='0 for all matched images')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--input-size', type=int, default=518)
    parser.add_argument('--save-previews', type=int, default=2, help='Number of images for comparison previews (0 disables)')
    parser.add_argument('--outdir', type=Path, default=Path('experiment_results/robustness'))
    args = parser.parse_args()
    if args.max_images < 0 or args.save_previews < 0:
        parser.error('max-images and save-previews must be >=0')
    run(args)


if __name__ == '__main__':
    main()
