"""Run the committed pair selection against a fixed Hub revision."""
from pathlib import Path
import argparse
import runpy
import sys
import tempfile
import threading
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, HfFileSystem
from spot.data import pickapic as pp

REV = "f602d48e244a68f04e9bcb6ca2a9ed5bcb578576"
SOURCE = Path(__file__).resolve().parent
cache = SOURCE.parent / "metadata" / REV
thread = threading.local()


class PinnedApi(HfApi):
    def dataset_info(self, repo, *args, **kwargs):
        return super().dataset_info(repo, *args, revision=REV, **kwargs)


def metadata_columns(repo, path):
    """Read coalesced metadata byte ranges into a sparse temporary Parquet file."""
    session = thread.session
    url = f"https://huggingface.co/datasets/{repo}/resolve/{REV}/{path}"
    with session.head(url, allow_redirects=False, timeout=20) as head:
        head.raise_for_status()
        size = int(head.headers.get("x-linked-size") or head.headers["content-length"])
        url = head.headers.get("location", url)

    def fetch(first, last):
        with session.get(url, headers={"Range": f"bytes={first}-{last-1}"},
                         stream=True, timeout=25) as response:
            expected = f"bytes {first}-{last-1}/{size}"
            if response.status_code != 206 or response.headers.get("content-range") != expected:
                raise ValueError(f"Unexpected range response ({response.status_code})")
            blob = response.content
            if len(blob) != last - first:
                raise ValueError("Incomplete range response")
            return blob

    end = max(0, size - 65536)
    footer = fetch(end, size)
    assert footer[-4:] == b"PAR1"
    start_of_footer = size - 8 - int.from_bytes(footer[-8:-4], "little")
    if start_of_footer < end:
        footer = fetch(start_of_footer, end) + footer
        end = start_of_footer
    with tempfile.TemporaryFile(dir=cache) as sparse:
        sparse.seek(end)
        sparse.write(footer)
        sparse.flush()
        info = pq.ParquetFile(sparse).metadata
        spans = []
        for i in range(info.num_row_groups):
            group = info.row_group(i)
            for j in range(group.num_columns):
                col = group.column(j)
                if col.path_in_schema not in pp.META_COLUMNS:
                    continue
                start = col.dictionary_page_offset or col.data_page_offset
                spans.append((start, min(end, start + col.total_compressed_size)))
        merged = []
        for start, stop in sorted(spans):
            if stop <= start:
                continue
            if merged and start - merged[-1][1] <= 65536:
                merged[-1][1] = max(merged[-1][1], stop)
            else:
                merged.append([start, stop])
        for start, stop in merged:
            sparse.seek(start)
            sparse.write(fetch(start, stop))
        sparse.flush()
        return pq.ParquetFile(sparse).read(columns=pp.META_COLUMNS).to_pandas()


def read_pinned_metadata(repo, path):
    saved = cache / Path(path).name
    if saved.is_file():
        return pd.read_parquet(saved)
    if not hasattr(thread, "session"):
        thread.session = requests.Session()
    start = time.monotonic()
    for attempt in range(3):
        try:
            frame = metadata_columns(repo, path)
        except (OSError, ValueError) as error:
            if attempt == 2:
                raise
            print("RETRY", path, str(error)[:200], flush=True)
            time.sleep(2 ** attempt)
        else:
            break
    frame["source_file"] = path
    frame["row_idx"] = np.arange(len(frame), dtype=np.int64)
    staged = saved.with_suffix(".tmp")
    frame.to_parquet(staged, index=False)
    staged.replace(saved)
    print("METADATA", Path(path).name, len(frame), round(time.monotonic()-start,1), flush=True)
    return frame


pp._hf = lambda: (PinnedApi(), HfFileSystem())
pp.read_metadata_file = read_pinned_metadata

if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--smoke", action="store_true")
    opts = args.parse_args()
    cache.mkdir(parents=True, exist_ok=True)
    if opts.smoke:
        dataset = "liuhuohuo2/pick-a-pic-v2"
        files = pp.list_split_files(dataset)
        selected = [files["train"][np.random.default_rng(0).permutation(len(files["train"]))[0]], files["validation_unique"][0]]
        frame = pp.read_metadata(dataset, selected, workers=2)
        print("SMOKE", len(frame))
    else:
        sys.argv = ["prepare_pickapic.py", "--out", str(opts.out.resolve())]
        runpy.run_path(str(SOURCE / "scripts/prepare_pickapic.py"), run_name="__main__")
