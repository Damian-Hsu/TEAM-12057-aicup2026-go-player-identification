"""Map uncompressed numeric NPZ arrays without expanding a feature shard."""
from pathlib import Path
import struct
import zipfile

import numpy as np


def read_arrays(path, *, mmap_stored=False):
    path = Path(path)
    if not mmap_stored:
        with np.load(path, allow_pickle=False) as arrays:
            return {name: arrays[name] for name in arrays.files}
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if any(item.compress_type != zipfile.ZIP_STORED for item in entries):
            return read_arrays(path)
        names = [item.filename for item in entries]
        if len(set(names)) != len(names) or any(not name.endswith('.npy') for name in names):
            raise ValueError('Expected unique NPY entries in a feature shard')
        result = {}
        with path.open('rb') as handle:
            for item in entries:
                handle.seek(item.header_offset)
                header = handle.read(30)
                if len(header) != 30:
                    raise ValueError('Truncated NPZ local header')
                fields = struct.unpack('<4s5H3I2H', header)
                if fields[0] != b'PK\x03\x04' or item.flag_bits & 1:
                    raise ValueError('Invalid or encrypted feature shard')
                handle.seek(fields[-2]+fields[-1], 1)
                entry_start = handle.tell()
                version = np.lib.format.read_magic(handle)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(handle)
                else:
                    raise ValueError('Unsupported mapped NPY header version')
                if dtype.hasobject:
                    raise ValueError('Object arrays cannot be mapped as feature data')
                size = int(np.prod(shape, dtype=np.int64))*dtype.itemsize
                if handle.tell()-entry_start+size != item.file_size or handle.tell()+size > path.stat().st_size:
                    raise ValueError('NPZ array size differs from its recorded layout')
                if size:
                    result[item.filename[:-4]] = np.memmap(path, mode='r', dtype=dtype,
                        shape=shape, offset=handle.tell(), order='F' if fortran else 'C')
                else:
                    result[item.filename[:-4]] = np.empty(shape, dtype=dtype)
        return result
