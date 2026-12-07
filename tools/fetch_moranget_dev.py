"""Fetch every eighth development frame from the public MOrangeT ZIPs over HTTP ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import zlib
from zipfile import ZipFile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


BASE = "https://www.redape.dados.embrapa.br/api/access/datafile/"
ARCHIVES = {"V04": (7435, 627726871), "V05": (7433, 447112328),
            "V07": (7437, 1160021069), "V11": (7441, 431092951)}


class RemoteArchive:
    def __init__(self, file_id, length):
        self.url, self.length, self.position = BASE + str(file_id), length, 0
        self.start, self.cache = 0, b""
        self.client = requests.Session()
        self.client.mount("https://", HTTPAdapter(max_retries=Retry(
            total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))))

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.length)[whence] + offset
        return self.position

    def prefetch(self, start, length):
        end = min(self.length, start + length) - 1
        r = self.client.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=(20, 120))
        r.raise_for_status()
        if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{self.length}":
            raise ValueError(f"Unexpected range response for {self.url}")
        self.start, self.cache = start, r.content
        if len(self.cache) != end - start + 1:
            raise OSError("Incomplete HTTP range")

    def read(self, length=-1):
        if length < 0:
            length = self.length - self.position
        if length and not (self.start <= self.position and self.position + length <= self.start + len(self.cache)):
            self.prefetch(self.position, length)
        offset = self.position - self.start
        result = self.cache[offset:offset + length]
        self.position += len(result)
        return result


def fetch(root, name):
    remote = RemoteArchive(*ARCHIVES[name])
    try:
        remote.prefetch(max(0, remote.length - 131072), 131072)
        with ZipFile(remote) as archive:
            for member in archive.infolist():
                path = member.filename
                match = re.fullmatch(name + r"/images/frame-(\d{4})\.jpg", path)
                if not (match and (int(match[1]) - 1) % 8 == 0 or path in (name + "/seqinfo.ini", name + "/gt/gt.txt")):
                    continue
                dest = root / path
                if dest.exists():
                    if dest.stat().st_size == member.file_size and zlib.crc32(dest.read_bytes()) == member.CRC:
                        continue
                remote.prefetch(member.header_offset, member.compress_size + 4096)
                data = archive.read(member)  # Verifies the member CRC before saving it.
                dest.parent.mkdir(parents=True, exist_ok=True)
                temp = dest.with_suffix(dest.suffix + ".part")
                temp.write_bytes(data)
                temp.replace(dest)
        print(f"Verified {name}", flush=True)
    finally:
        remote.client.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda name: fetch(args.output, name), ARCHIVES))
