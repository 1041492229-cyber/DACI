# -*- coding: utf-8 -*-
"""
split_dataset.py

Stratified random 8:1:1 split of dataset/manchu into train/val/test.
Stratification key: the dominant class (mode) of each image.
Reproducible via fixed seed=42.

Outputs (overwrites if exist):
    dataset/manchu/train_list.txt
    dataset/manchu/val_list.txt
    dataset/manchu/test_list.txt
    dataset/manchu/split_report.txt   (class distribution across splits)
"""

import io, sys, random
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter, defaultdict

if sys.platform.startswith('win'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

ROOT = Path(__file__).resolve().parent
DSET = ROOT / 'dataset' / 'manchu'
JPG_DIR = DSET / 'JPEGImages'
ANN_DIR = DSET / 'Annotations'

VALID = {'detached chimney', 'gable roof', 'ornamental south-facing window'}
SEED = 42
RATIO = (0.8, 0.1, 0.1)   # train, val, test


def parse_xml_classes(xml_path):
    """Return list of class names (only valid classes)."""
    try:
        root = ET.parse(xml_path).getroot()
        out = []
        for obj in root.findall('object'):
            name = (obj.find('name').text or '').strip()
            if name in VALID:
                out.append(name)
        return out
    except Exception:
        return None


def dominant_class(cls_list):
    """Return the most frequent class; for ties prefer the rarer class to balance."""
    if not cls_list:
        return 'empty'
    c = Counter(cls_list)
    return c.most_common(1)[0][0]


def main():
    # Find valid (jpg, xml) pairs
    jpg_stems = {p.stem for p in JPG_DIR.glob('*.jpg')}
    xml_stems = {p.stem for p in ANN_DIR.glob('*.xml')}
    paired = sorted(jpg_stems & xml_stems)

    n_jpg_only = len(jpg_stems - xml_stems)
    n_xml_only = len(xml_stems - jpg_stems)
    print(f'JPG count: {len(jpg_stems)}')
    print(f'XML count: {len(xml_stems)}')
    print(f'JPG without XML (skipped): {n_jpg_only}')
    print(f'XML without JPG (skipped): {n_xml_only}')
    print(f'Valid paired: {len(paired)}')
    print()

    # Group by dominant class
    groups = defaultdict(list)        # dom_class -> list of stems
    per_stem_classes = {}             # stem -> list of class names
    bad = []
    for stem in paired:
        classes = parse_xml_classes(ANN_DIR / f'{stem}.xml')
        if classes is None:
            bad.append(stem)
            continue
        per_stem_classes[stem] = classes
        groups[dominant_class(classes)].append(stem)

    if bad:
        print(f'Malformed XML (excluded): {bad}')

    print('Group sizes (by dominant class):')
    for k, v in groups.items():
        print(f'  {k:<35} {len(v)}')
    print()

    # Stratified split within each group
    rng = random.Random(SEED)
    train, val, test = [], [], []
    for cls, stems in groups.items():
        rng.shuffle(stems)
        n = len(stems)
        n_tr = int(round(n * RATIO[0]))
        n_va = int(round(n * RATIO[1]))
        # rest goes to test (handles rounding)
        n_te = n - n_tr - n_va
        # Guard against edge cases for tiny groups
        if n_te < 0:
            n_te = 0
            n_va = n - n_tr
        train += stems[:n_tr]
        val   += stems[n_tr:n_tr + n_va]
        test  += stems[n_tr + n_va:]

    print(f'Final split: train={len(train)}, val={len(val)}, test={len(test)}, '
          f'sum={len(train)+len(val)+len(test)}')
    print()

    # Write list files
    def write_list(name, stems):
        stems = sorted(stems)
        with open(DSET / name, 'w', encoding='utf-8') as f:
            for s in stems:
                f.write(f'JPEGImages/{s}.jpg Annotations/{s}.xml\n')

    write_list('train_list.txt', train)
    write_list('val_list.txt',   val)
    write_list('test_list.txt',  test)
    print(f'[saved] {DSET / "train_list.txt"} ({len(train)})')
    print(f'[saved] {DSET / "val_list.txt"} ({len(val)})')
    print(f'[saved] {DSET / "test_list.txt"} ({len(test)})')
    print()

    # Class distribution report across splits
    def split_dist(stems):
        cnt = Counter()
        for s in stems:
            for c in per_stem_classes.get(s, []):
                cnt[c] += 1
        return cnt

    splits = {'train': train, 'val': val, 'test': test}
    classes = sorted(VALID)

    report_lines = []
    report_lines.append('=== Stratified 8:1:1 split report (seed=42) ===')
    report_lines.append('')
    report_lines.append(f'Total paired images: {len(paired)}')
    report_lines.append(f'Splits: train={len(train)} ({len(train)/len(paired):.1%}),  '
                        f'val={len(val)} ({len(val)/len(paired):.1%}),  '
                        f'test={len(test)} ({len(test)/len(paired):.1%})')
    report_lines.append('')
    report_lines.append('=== Object counts per class per split ===')
    header = f'{"Class":<35} {"Train":>10} {"Val":>10} {"Test":>10} {"Total":>10}'
    report_lines.append(header)
    report_lines.append('-' * len(header))
    totals = {c: 0 for c in classes}
    split_totals = {k: 0 for k in splits}
    for c in classes:
        row = [f'{c:<35}']
        for sname, stems in splits.items():
            d = split_dist(stems)
            v = d[c]
            row.append(f'{v:>10}')
            totals[c] += v
            split_totals[sname] += v
        row.append(f'{totals[c]:>10}')
        report_lines.append(' '.join(row))
    report_lines.append('-' * len(header))
    row = [f'{"TOTAL":<35}']
    for sname in splits:
        row.append(f'{split_totals[sname]:>10}')
    row.append(f'{sum(totals.values()):>10}')
    report_lines.append(' '.join(row))
    report_lines.append('')

    report_lines.append('=== Class proportion within each split ===')
    report_lines.append(f'{"Class":<35} {"Train":>10} {"Val":>10} {"Test":>10}')
    report_lines.append('-' * 70)
    for c in classes:
        d_train = split_dist(train)
        d_val = split_dist(val)
        d_test = split_dist(test)
        tot_train = sum(d_train.values()) or 1
        tot_val = sum(d_val.values()) or 1
        tot_test = sum(d_test.values()) or 1
        report_lines.append(
            f'{c:<35} {d_train[c]/tot_train:>9.1%} '
            f'{d_val[c]/tot_val:>9.1%} {d_test[c]/tot_test:>9.1%}'
        )

    report = '\n'.join(report_lines)
    print(report)
    (DSET / 'split_report.txt').write_text(report, encoding='utf-8')
    print(f'\n[saved] {DSET / "split_report.txt"}')


if __name__ == '__main__':
    main()