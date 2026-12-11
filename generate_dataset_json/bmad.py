"""Build an evaluation manifest from a BMAD localization dataset's test split."""

import argparse
from pathlib import Path

from PIL import Image

from zero_shot.pixel_sweep import _read, _write


LAYOUTS = (
    ('test/good/img', 'test/Ungood/img', ('test/Ungood/label', 'test/Ungood/anomaly_mask')),
    ('test/img/good', 'test/img/Ungood', ('test/label/Ungood',)),
    ('test/good', 'test/Ungood', ('test_label/Ungood',)),
    ('Test/test/good', 'Test/test/Ungood', ('Test/test_label/Ungood',)),
)
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def _files_by_stem(directory):
    if not directory.is_dir():
        return {}
    files = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and not path.name.startswith('.') and path.suffix.lower() in IMAGE_EXTENSIONS:
            if path.stem in files:
                raise ValueError(f'Ambiguous filename stem in {directory}: {path.stem}')
            files[path.stem] = path
    return files


def test_manifest(root):
    for good_dir, bad_dir, mask_dirs in LAYOUTS:
        normals = _files_by_stem(root / good_dir)
        anomalies = _files_by_stem(root / bad_dir)
        mask_roots = [root / directory for directory in mask_dirs if (root / directory).is_dir()]
        if normals and anomalies and mask_roots:
            if len(mask_roots) != 1:
                raise ValueError(f'Multiple test mask directories under {root}: {mask_roots}')
            masks = _files_by_stem(mask_roots[0])
            break
    else:
        raise ValueError(f'Expected a BMAD test split with normal images, anomalous images and masks under {root}')

    def entry(image, mask):
        return {'img_path': image.relative_to(root).as_posix(),
                'mask_path': mask.relative_to(root).as_posix() if mask else '',
                'cls_name': root.name, 'anomaly': int(mask is not None)}

    rows = [entry(image, None) for image in normals.values()]
    for stem, image in anomalies.items():
        matches = [masks[key] for key in (stem, stem + '_mask', stem + '_label') if key in masks]
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one mask for {image}, found {len(matches)}')
        mask = matches[0]
        with Image.open(image) as scan, Image.open(mask) as annotation:
            if scan.size != annotation.size or not annotation.convert('L').getbbox():
                raise ValueError(f'Mask is empty or does not match image dimensions: {mask}')
        rows.append(entry(image, mask))
    return {'eval': sorted(rows, key=lambda row: row['img_path'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Extracted BMAD modality directory')
    parser.add_argument('--out', type=Path, required=True, help='Manifest JSON to write')
    args = parser.parse_args()
    try:
        manifest = test_manifest(args.root.resolve())
        if args.out.exists():
            if _read(args.out) != manifest:
                raise ValueError(f'Test split changed; choose a new manifest path: {args.out}')
        else:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            _write(args.out, manifest)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    count = len(manifest['eval'])
    positives = sum(row['anomaly'] for row in manifest['eval'])
    print(f'{args.root.name}: {count - positives} normal, {positives} anomalous; {args.out}')


if __name__ == '__main__':
    main()
