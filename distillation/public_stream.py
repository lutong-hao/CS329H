"""Public Parquet reads with explicit cleanup and no background pre-buffering.

Keep imports lazy: a cached preflight report needs only the standard library.
The read policy changes I/O, not columns, source order, shuffle or selection.
"""
from contextlib import contextmanager


def load_public_stream(dataset, *, revision, split, columns, seed, buffer_size):
    from datasets import load_dataset
    from pyarrow.dataset import ParquetFragmentScanOptions

    # Avoid asynchronous Parquet pre-buffer callbacks surviving early stream
    # termination and Python finalization (reported with PyArrow 26.0.1):
    # https://github.com/huggingface/datasets/issues/8793
    # This option is supported by datasets >=4.2. It leaves row selection and
    # shuffle parameters intact; do not substitute an unseeded/new shard order.
    options = ParquetFragmentScanOptions(pre_buffer=False)
    print('PUBLIC_STREAM parquet_pre_buffer=False', flush=True)
    return load_dataset(dataset, revision=revision, split=split, streaming=True,
                        columns=columns, fragment_scan_options=options).shuffle(
                            seed=seed, buffer_size=buffer_size)


@contextmanager
def closing_iterator(iterable):
    """Release an early-stopped generator while Python is still running.

Lists/local manifests need no cleanup. A close error remains an error; never
convert an incomplete/failed read into a successful preparation stage.
"""
    iterator = iter(iterable)
    try:
        yield iterator
    finally:
        close = getattr(iterator, 'close', None)
        if callable(close):
            close()
