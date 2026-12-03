"""Refresh the shared synthetic split. Run with Python from any directory."""

from collections import Counter
import json
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parent
SEED = 42
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg'}
FLAGGED_IDS = {
    'cat': {2, 10, 19, 37, 39, 43, 52, 57, 69, 70, 86},
    'dog': {5, 6, 18, 37, 44, 50, 64, 68, 100},
}


def image_id(path):
    prefix = path.stem.split('-', 1)[0]
    return int(prefix) if prefix.isascii() and prefix.isdecimal() else None


def image_order(path):
    number = image_id(path)
    return number is None, number if number is not None else 0, path.name


def build_split(root=ROOT):
    rng = Random(SEED)
    entries = []
    for label, flagged in FLAGGED_IDS.items():
        folders = [path for path in root.glob(f'{label}-photos-*') if path.is_dir()]
        if len(folders) != 1:
            raise ValueError(f'Expected one synthetic {label} folder.')
        files = sorted(
            (path for path in folders[0].iterdir()
             if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
            key=image_order,
        )
        if len(files) < 2:
            raise ValueError(f'Need at least two synthetic {label} images for training and validation.')

        flagged_images = [path for path in files if image_id(path) in flagged]
        other_images = [path for path in files if image_id(path) not in flagged]
        validation_count = max(1, min(len(files) - 1, round(len(files) * 0.2)))
        flagged_count = round(validation_count * len(flagged_images) / len(files))
        validation = set(rng.sample(flagged_images, flagged_count))
        validation.update(rng.sample(other_images, validation_count - flagged_count))

        for path in files:
            entries.append({
                'filename': path.relative_to(root).as_posix(),
                'label': label,
                'split': 'validation' if path in validation else 'train',
                'previously_flagged_for_visibility': image_id(path) in flagged,
            })
    return {'seed': SEED, 'images': entries}


def refresh_synthetic_split(root=ROOT):
    result = build_split(root)
    output = root / 'synthetic-split.json'
    encoded = json.dumps(result, indent=2) + '\n'
    if not output.exists() or output.read_text(encoding='utf-8') != encoded:
        temporary = output.with_suffix('.json.tmp')
        temporary.write_text(encoded, encoding='utf-8')
        temporary.replace(output)
    return result


if __name__ == '__main__':
    result = refresh_synthetic_split()
    counts = Counter((row['label'], row['split']) for row in result['images'])
    for (label, split), count in sorted(counts.items()):
        print(f'{label} {split}: {count}')
