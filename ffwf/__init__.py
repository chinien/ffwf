from __future__ import annotations

import importlib.metadata
import warnings
from typing import TYPE_CHECKING, Sequence

from ._fwf import DType, ErrorStrategy, FwfParser, FwfReader, PyFieldSpec

try:
    __version__ = importlib.metadata.version("ffwf")
except importlib.metadata.PackageNotFoundError:
    __version__ = "unknown"

if TYPE_CHECKING:
    import pyarrow as pa

    from ._fwf import PyFieldSpec as FieldSpec

__all__ = [
    "__version__",
    "FwfParser",
    "FieldSpec",
    "DType",
    "ErrorStrategy",
    "read_fwf_arrow",
    "ArrowCapsule",
]


def FieldSpec(
    name: str,
    offset: int,
    length: int,
    dtype: DType | str,
    padding: int | None = None,
    error_strategy: ErrorStrategy = ErrorStrategy.PushNull(),
) -> PyFieldSpec:
    """
    Define a field specification for a fixed-width file.

    Parameters
    ----------
    name : str
        The name of the column.
    offset : int
        The starting byte offset of the field.
    length : int
        The length of the field in bytes.
        For strings, this is the **byte length**, not the character count.
    dtype : DType | str
        The data type of the field. Can be a DType enum or a string alias
        like 'str', 'int', 'f64', etc.
    padding : int | None, optional
        Optional padding byte. Defaults to space.
    error_strategy : ErrorStrategy, optional
        How to handle parsing errors for this field. Defaults to `PushNull()`.
        If using `Fill(bytes)`, the value must be a byte string valid for the
        target dtype and fit within the field length.

    Returns
    -------
    PyFieldSpec
        An internal field specification object.

    Examples
    --------
    >>> import ffwf as fw
    >>> # Basic integer field
    >>> s1 = fw.FieldSpec("id", 0, 5, "int")
    >>> # Integer with Fill strategy (uses 0 as fallback)
    >>> s2 = fw.FieldSpec("val", 5, 5, "int", error_strategy=fw.ErrorStrategy.Fill(b"0    "))
    >>> # String with Fill strategy (uses "N/A" as fallback)
    >>> s3 = fw.FieldSpec("tag", 10, 5, "str", error_strategy=fw.ErrorStrategy.Fill(b"N/A  "))
    """
    if isinstance(dtype, str):
        dtype_lower = dtype.lower()
        if dtype_lower in ("str", "string"):
            resolved_dtype = DType.String
        elif dtype_lower in ("int", "integer", "i32"):
            resolved_dtype = DType.I32
        elif dtype_lower == "i8":
            resolved_dtype = DType.I8
        elif dtype_lower == "i16":
            resolved_dtype = DType.I16
        elif dtype_lower == "i64":
            resolved_dtype = DType.I64
        elif dtype_lower == "u8":
            resolved_dtype = DType.U8
        elif dtype_lower == "u16":
            resolved_dtype = DType.U16
        elif dtype_lower == "u32":
            resolved_dtype = DType.U32
        elif dtype_lower == "u64":
            resolved_dtype = DType.U64
        elif dtype_lower in ("f32", "float"):
            resolved_dtype = DType.F32
        elif dtype_lower in ("f64", "double"):
            resolved_dtype = DType.F64
        else:
            raise ValueError(f"Unknown DType alias: {dtype}")
    else:
        resolved_dtype = dtype

    if length <= 0:
        raise ValueError(f"FieldSpec width must be positive, got {length}")

    # Integer width capacity validation
    max_w = resolved_dtype.max_width()
    if max_w is not None and length > max_w:
        warnings.warn(
            f"Width {length} exceeds maximum capacity for {resolved_dtype} "
            f"(max {max_w} characters). This may cause overflow or parsing errors.",
            UserWarning,
            stacklevel=2,
        )

    return PyFieldSpec(name, offset, length, resolved_dtype, padding, error_strategy)


class ArrowCapsule:
    """
    Internal adapter to bridge Arrow C Data Interface capsules with Arrow/Polars.
    """

    def __init__(self, capsules: tuple):
        """
        Initialize the adapter with a tuple of (array_capsule, schema_capsule).

        Parameters
        ----------
        capsules : tuple
            A tuple containing the Arrow C Data Interface capsules.
        """
        self.array_capsule, self.schema_capsule = capsules

    def __arrow_c_array__(self, requested_schema=None):
        """
        Implement the Arrow C Data Interface protocol.
        """
        return self.schema_capsule, self.array_capsule


def _check_read_args(path: str, chunk_size: int | None) -> None:
    """
    Shared argument checks for the readers.

    Raises FileNotFoundError for a missing path (rather than silently returning
    an empty result) and ValueError for a chunk_size below 1.
    """
    import os

    if not os.path.exists(path):
        raise FileNotFoundError(f"No such file: {path!r}")
    if chunk_size is not None and chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, got {chunk_size}")


def _newline_bytes(newline: str | bytes) -> bytes:
    return newline if isinstance(newline, bytes) else newline.encode("utf-8")


def _empty_parser(specs: Sequence[PyFieldSpec], newline_bytes: bytes) -> FwfParser:
    """A parser used only to produce a zero-row batch with the real schema."""
    stride = max((s.offset + s.length for s in specs), default=1) + len(newline_bytes)
    return FwfParser(list(specs), max(stride, 1))


def read_fwf_arrow(
    path: str,
    specs: Sequence[PyFieldSpec],
    line_length: int | None = None,
    newline: str | bytes = "\n",
    chunk_size: int | None = None,
    parallel: bool = True,
) -> pa.Table:
    """
    Read a fixed-width file into a PyArrow Table using zero-copy Arrow transfer.

    Parameters
    ----------
    path : str
        Path to the FWF file.
    specs : Sequence[PyFieldSpec]
        List of field specifications defining column names, offsets, lengths, and types.
    line_length : int | None, optional
        The total length of each line in bytes (including newline). If None, it is
        automatically detected.
    newline : str | bytes, default "\\n"
        The newline character(s) used in the file. Every line is checked to end
        with it, and a ValueError names the first line that does not (a short or
        long line). Pass ``""`` with an explicit ``line_length`` for files whose
        records have no separator. A final line without a trailing newline is
        read normally.
    chunk_size : int | None, optional
        The number of rows to parse per batch (at least 1). If None, it's inferred
        by the core parser.
    parallel : bool, default True
        Whether to use multi-threaded parsing in the Rust core.

    Returns
    -------
    pa.Table

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If a spec exceeds the line length, or a line is malformed.
        A PyArrow Table containing the parsed data.
    """

    import os

    import pyarrow as pa

    _check_read_args(path, chunk_size)
    newline_bytes = _newline_bytes(newline)

    def _empty_table() -> pa.Table:
        # Built by the Rust parser so the schema (e.g. string_view) matches
        # tables read from non-empty files.
        empty = pa.record_batch(ArrowCapsule(_empty_parser(specs, newline_bytes).empty_batch()))
        return pa.Table.from_batches([empty])

    if os.path.getsize(path) == 0:
        return _empty_table()

    if line_length is not None:
        actual_stride = line_length
    else:
        actual_stride, _ = FwfParser.detect_line_length(path, newline_bytes)
    actual_data_len = actual_stride - len(newline_bytes)

    # Validate that all specs are within bounds
    for s in specs:
        if s.offset + s.length > actual_data_len:
            raise ValueError(
                f"FieldSpec '{s.name}' (offset={s.offset}, length={s.length}) "
                f"exceeds data length ({actual_data_len})."
            )

    parser = FwfParser(
        list(specs),
        actual_stride,
        parallel=parallel,
        chunk_size=chunk_size,
        newline=newline_bytes,
    )

    capsule_tuples = parser._parse_path(path)

    if not capsule_tuples:
        return _empty_table()

    batches = [pa.record_batch(ArrowCapsule(c)) for c in capsule_tuples]
    return pa.Table.from_batches(batches)


# Polars support
try:
    from .polars import read_fwf_pl, scan_fwf_pl, sink_fwf_pl, write_fwf_pl

    __all__ += ["read_fwf_pl", "scan_fwf_pl", "write_fwf_pl", "sink_fwf_pl"]
except ImportError:
    pass

# Pandas support
try:
    from .pandas import read_fwf_pd

    __all__ += ["read_fwf_pd"]
except ImportError:
    pass
