"""Generate tiny independent lossless J2K-in-TIFF fixtures (not needed to run tests).
Requires numpy, tifffile, imagecodecs. Pixel formulae are asserted in C++.
"""
import argparse
from pathlib import Path
import numpy as np
import tifffile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=Path(__file__).parent,
                    help='directory the .tif fixtures are written to')
root = parser.parse_args().output
root.mkdir(parents=True, exist_ok=True)
y, x = np.indices((33, 35))
gray = np.stack([x * 3 + y * 50 + page * 2000 for page in range(2)]).astype('uint16')
tifffile.imwrite(root / 'gray16.tif', gray, photometric='minisblack', tile=(16, 16),
                 compression='jpeg2000', compressionargs={'reversible': True}, metadata=None)
# Reuse the encoded codestreams when changing TIFF directory byte order:
# passing big-endian uint16 pixels to some imagecodecs versions byte-swaps
# their numeric values before JPEG 2000 encoding.
with tifffile.TiffFile(root / 'gray16.tif') as tif, open(root / 'gray16.tif', 'rb') as src:
    tiles = []
    for page in tif.pages:
        for offset, size in zip(page.dataoffsets, page.databytecounts):
            src.seek(offset)
            tiles.append(src.read(size))
tifffile.imwrite(root / 'gray16be.tif', iter(tiles), shape=gray.shape, dtype=gray.dtype,
                 photometric='minisblack', tile=(16, 16), compression='jpeg2000',
                 byteorder='>', metadata=None)
y, x = np.indices((17, 19))
rgb = np.stack([x + y + k * 20 for k in range(3)], axis=-1).astype('uint8')
tifffile.imwrite(root / 'rgb8.tif', rgb, photometric='rgb', tile=(16, 16),
                 compression='jpeg2000', compressionargs={'reversible': True}, metadata=None)
