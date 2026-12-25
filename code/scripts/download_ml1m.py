# -*- coding: UTF-8 -*-
"""下载并解压 MovieLens-1M 原始数据到 scripts/ml-1m/，供 build_ml1mctr.py 使用。

用法：python scripts/download_ml1m.py
"""
import hashlib
import os
import ssl
import urllib.error
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_ZIP = os.path.join(HERE, 'ml-1m.zip')
OUT_DIR = os.path.join(HERE, 'ml-1m')
URL = 'https://files.grouplens.org/datasets/movielens/ml-1m.zip'


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _build_ssl_context():
    if os.environ.get('SSL_CERT_FILE') or os.environ.get('SSL_CERT_DIR'):
        return ssl.create_default_context()
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def main():
    if not os.path.exists(OUT_ZIP):
        ctx = _build_ssl_context()
        print('downloading (HTTPS certificate verification enabled):', URL)
        try:
            with urllib.request.urlopen(URL, context=ctx, timeout=600) as r, open(OUT_ZIP, 'wb') as f:
                f.write(r.read())
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f'Failed to download {URL} with HTTPS certificate verification enabled: {exc}. '
                'If the server certificate chain is incomplete or you are behind a proxy/campus network, '
                'configure SSL_CERT_FILE/SSL_CERT_DIR (or install certifi), or download ml-1m.zip manually '
                f'into {OUT_ZIP} and verify its SHA-256.'
            ) from exc
        print('saved', OUT_ZIP, os.path.getsize(OUT_ZIP), 'bytes', 'sha256=' + sha256_file(OUT_ZIP))
    else:
        print('zip already exists, skip download:', OUT_ZIP, 'sha256=' + sha256_file(OUT_ZIP))

    if not os.path.exists(OUT_DIR):
        with zipfile.ZipFile(OUT_ZIP) as z:
            z.extractall(HERE)
        print('extracted to', OUT_DIR)
    else:
        print('raw dir already exists, skip unzip:', OUT_DIR)


if __name__ == '__main__':
    main()
