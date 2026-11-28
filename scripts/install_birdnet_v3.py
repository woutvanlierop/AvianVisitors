import hashlib
import os
import shutil
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from utils.helpers import MODEL_PATH, V3_GEO_LABELS, V3_GEO_MODEL, V3_LABELS, V3_MODEL_FILE


RELEASE = 'https://zenodo.org/records/24362980/files/'
FILES = {
    V3_MODEL_FILE: '6b42d8905f25f856fb8ad91544138914',
    V3_LABELS: 'bb25847af8a581e1382081382f01e762',
    'BirdNET+_Geomodel_V3.0.5_Global_14K.zip': 'd30b7f51ad301889ab193a384c72f1a1',
}


def md5_file(path):
    digest = hashlib.md5()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def download(name, target, expected):
    if target.is_file():
        if md5_file(target) == expected:
            return
        raise ValueError(f'{target} already exists but its checksum does not match; move it before retrying')
    url = RELEASE + urllib.parse.quote(name) + '?download=1'
    print(f'Downloading {name}...', flush=True)
    temporary = target.with_name(target.name + '.part')
    try:
        with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as output:
            shutil.copyfileobj(response, output)
        if md5_file(temporary) != expected:
            raise ValueError(f'Checksum mismatch for {name}')
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    model_dir = Path(MODEL_PATH)
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in (V3_MODEL_FILE, V3_LABELS):
        download(name, model_dir / name, FILES[name])
    if not all((model_dir / name).is_file() for name in (V3_GEO_MODEL, V3_GEO_LABELS)):
        archive_name = 'BirdNET+_Geomodel_V3.0.5_Global_14K.zip'
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / archive_name
            download(archive_name, archive, FILES[archive_name])
            with zipfile.ZipFile(archive) as source:
                for name in (V3_GEO_MODEL, V3_GEO_LABELS):
                    with source.open('BirdNET+_Geomodel_V3.0.5_Global_14K/' + name) as member:
                        temporary = model_dir / (name + '.part')
                        try:
                            with temporary.open('wb') as output:
                                shutil.copyfileobj(member, output)
                            os.replace(temporary, model_dir / name)
                        finally:
                            temporary.unlink(missing_ok=True)
    print('BirdNET V3 pruned models installed. Select BirdNET V3 in the settings page.')


if __name__ == '__main__':
    main()