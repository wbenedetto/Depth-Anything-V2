"""Generate controlled input degradations for Depth Anything V2 experiments.

Uses only OpenCV and NumPy. Does not modify the model or original repository files.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def process_image(path: Path, destination: Path, seed: int) -> int:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        print(f'SKIP unreadable: {path}')
        return 0
    stem = path.stem
    rng = np.random.default_rng(seed)
    count = 0

    def write(group: str, variant: str, output: np.ndarray) -> None:
        nonlocal count
        target_dir = destination / group
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f'{stem}__{variant}.png'
        if not cv2.imwrite(str(target), output):
            raise OSError(f'Could not write {target}')
        count += 1

    write('baseline', 'original', image)

    for sigma in (1, 3, 5):
        write('blur', f'sigma{sigma}', cv2.GaussianBlur(image, (0, 0), sigmaX=sigma))

    for scale in (0.75, 0.50, 0.25):
        darkened = np.clip(image.astype(np.float32) * scale, 0, 255).astype(np.uint8)
        write('brightness', f'{int(scale * 100)}percent', darkened)

    for sigma in (10, 25, 50):
        noise = rng.normal(0, sigma, size=image.shape)
        noisy = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        write('noise', f'sigma{sigma}', noisy)

    h, w = image.shape[:2]
    for scale in (0.50, 0.25, 0.125):
        small_w = max(1, round(w * scale))
        small_h = max(1, round(h * scale))
        smaller = cv2.resize(image, (small_w, small_h), interpolation=cv2.INTER_AREA)
        restored = cv2.resize(smaller, (w, h), interpolation=cv2.INTER_LINEAR)
        write('resolution', f'{scale:.3f}scale', restored)

    return count


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate image degradations for robustness experiments')
    parser.add_argument('--images-dir', type=Path, required=True, help='Directory of original test images')
    parser.add_argument('--outdir', type=Path, default=Path('experiment_results/degraded_images'))
    parser.add_argument('--max-images', type=int, default=3, help='0 = use all images')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    if not args.images_dir.is_dir():
        parser.error(f'Image directory does not exist: {args.images_dir}')
    if args.max_images < 0:
        parser.error('--max-images must be >= 0')
    paths = sorted(p for p in args.images_dir.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if args.max_images:
        paths = paths[:args.max_images]
    if not paths:
        parser.error(f'No images found in {args.images_dir}')

    saved = 0
    for index, path in enumerate(paths):
        # Prefix with index so same-named images in different source subfolders do not collide.
        image_dest = args.outdir / f'{index:04d}'
        count = process_image(path, image_dest, seed=args.seed + index)
        saved += count
        print(f'[{index + 1}/{len(paths)}] {path.name}: saved {count} images')
    print(f'Done. Wrote {saved} PNGs to {args.outdir}')


if __name__ == '__main__':
    main()
