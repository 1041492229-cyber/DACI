"""Validate and prepare the two externally distributed experiment archives."""

import hashlib
import shutil
import stat
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

from .common import ROOT, MODEL_NAMES, manifest, read_json, resolve_weights, sha256


def extract_archive(archive, target, kind, legacy_encoding=None):
    """Normalize published ZIP layouts; reject unsafe paths or existing conflicts."""
    target = Path(target).resolve()
    with zipfile.ZipFile(archive) as source:
        plan = []
        seen = set()
        for member in source.infolist():
            filename = member.filename
            if legacy_encoding and not member.flag_bits & 0x800:
                # The published Windows ZIP uses GBK names without a UTF-8 flag.
                filename = filename.encode('cp437').decode(legacy_encoding)
            parts = PurePosixPath(filename.replace('\\', '/')).parts
            if not parts or any(p in ('..', '.') or ':' in p for p in parts) or parts[0] == '/':
                raise ValueError(f'Unsafe archive path: {member.filename}')
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError('Symbolic links are not allowed in experiment archives')
            if kind == 'dataset' and parts[:2] == ('dataset', 'manchu'):
                parts = parts[2:]
            elif kind == 'dataset' and parts[0] == 'manchu':
                parts = parts[1:]
            elif kind == 'models' and parts[0] == 'models':
                parts = parts[1:]
            if not parts or member.is_dir():
                continue
            dest = target.joinpath(*parts).resolve()
            if target not in dest.parents:
                raise ValueError(f'Archive member leaves destination: {member.filename}')
            key = str(dest).casefold()
            if key in seen:
                raise ValueError(f'Duplicate archive destination: {member.filename}')
            seen.add(key)
            if dest.exists():
                if not dest.is_file():
                    raise FileExistsError(dest)
                digest = hashlib.sha256()
                with source.open(member) as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        digest.update(block)
                if digest.hexdigest() != sha256(dest):
                    raise FileExistsError(f'Refusing to overwrite a different file: {dest}')
                continue
            plan.append((member, dest))
        # Validate all ancestors before the first write, including file entries
        # in this archive that would otherwise become another entry's parent.
        for _, dest in plan:
            for parent in dest.parents:
                if parent.exists() and not parent.is_dir():
                    raise FileExistsError(f'Archive destination parent is a file: {parent}')
                if str(parent).casefold() in seen:
                    raise FileExistsError(f'Archive file is also a destination parent: {parent}')
                if parent == target:
                    break
        for member, dest in plan:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as src, dest.open('xb') as dst:
                shutil.copyfileobj(src, dst)
    return len(plan)


def dataset_class_counts(dataset):
    from .metrics import LABELS, dataset_file
    dataset = Path(dataset)
    splits = {}
    for split in ('train', 'val', 'test'):
        counts = dict.fromkeys(LABELS, 0)
        for line in (dataset / (split + '_list.txt')).read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 2:
                raise ValueError('Expected image and annotation in split list')
            annotation = dataset_file(dataset, fields[1])
            for obj in ET.parse(annotation).getroot().findall('object'):
                name = obj.findtext('name', '').strip()
                if name not in counts:
                    raise ValueError(f'Unknown class in {annotation}: {name}')
                counts[name] += 1
        splits[split] = counts
    classes = {name: sum(counts[name] for counts in splits.values()) for name in LABELS}
    return {'classes': classes, 'splits': splits, 'total_objects': sum(classes.values())}


def check_dataset(dataset, full_hashes=False):
    dataset = Path(dataset).resolve()
    expected = read_json(ROOT / 'metadata/dataset_manifest.json')
    errors, counts = [], {}
    split_paths = set()
    for split, n in manifest()['splits'].items():
        path = dataset / f'{split}_list.txt'
        if not path.is_file():
            errors.append(f'Missing {path}')
            continue
        lines = [s for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        counts[split] = len(lines)
        if len(lines) != n:
            errors.append(f'{split}: expected {n} samples, found {len(lines)}')
        for line in lines:
            fields = line.split()
            if len(fields) != 2:
                errors.append(f'Invalid split entry: {line}')
                continue
            if fields[0] in split_paths:
                errors.append(f'Repeated filename in split lists: {fields[0]}')
            split_paths.add(fields[0])
            for name in fields:
                member = (dataset / name).resolve()
                if dataset not in member.parents or not member.is_file():
                    errors.append(f'Missing/invalid split member: {name}')
    for name, record in expected['files'].items():
        path = dataset / name
        if not path.is_file():
            errors.append(f'Missing dataset member: {name}')
        elif path.stat().st_size != record['bytes']:
            errors.append(f'File size differs from paper release: {name}')
        elif full_hashes or name.endswith(('.txt', '.json')):
            if sha256(path) != record['sha256']:
                errors.append(f'File differs from paper release: {name}')
    for village in manifest()['villages'] + [manifest()['ruins']]:
        directory = dataset / village['folder']
        n = sum(1 for p in directory.iterdir() if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png')) if directory.is_dir() else 0
        if n != village['n_images']:
            errors.append(f"{village['folder']}: expected {village['n_images']} images, found {n}")
    statistics = None
    if not errors:
        try:
            statistics = dataset_class_counts(dataset)
            expected_counts = dict(zip(manifest()['labels'], (1010, 668, 1920)))
            if statistics['classes'] != expected_counts:
                errors.append('Class distribution differs from paper Table 2')
        except (OSError, ValueError, ET.ParseError) as error:
            errors.append('Cannot count dataset annotations: ' + str(error))
    return {'passed': not errors, 'dataset': str(dataset), 'split_counts': counts,
            'class_counts': statistics,
            'full_hashes': full_hashes, 'errors': errors}


def check_models(models, published=True):
    expected = read_json(ROOT / 'metadata/assets.json')['models']
    errors, found = [], {}
    for key in MODEL_NAMES:
        try:
            path = resolve_weights(key, models)
            digest = sha256(path)
            found[key] = {'path': str(path), 'sha256': digest,
                          'matches_published': digest == expected[key]['sha256']}
            if published and not found[key]['matches_published']:
                errors.append(f'{key}: weights differ from the paper release')
        except FileNotFoundError as exc:
            errors.append(str(exc))
    return {'passed': not errors, 'models': found, 'errors': errors}


def prepare(dataset_zip, models_zip, dataset, models):
    assets = read_json(ROOT / 'metadata/assets.json')
    for key, path in [('dataset.zip', dataset_zip), ('models.zip', models_zip)]:
        if path is not None:
            if sha256(path) != assets['archives'][key]['sha256']:
                raise ValueError(f'{key} checksum differs from the paper release; verify the download/version before extracting')
    if dataset_zip:
        extract_archive(dataset_zip, dataset, 'dataset', legacy_encoding='gbk')
    if models_zip:
        extract_archive(models_zip, models, 'models')
    return {'dataset': check_dataset(dataset, True) if dataset_zip else None,
            'models': check_models(models) if models_zip else None}
