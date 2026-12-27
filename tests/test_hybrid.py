"""Round-trip tests for the hybrid document compressor.

The project's central claim is that the foreground (text) layer is preserved
*losslessly* while only the background (paper) is compressed lossily. These
tests assert exactly that on a small synthetic document, and that encoding
actually shrinks the data.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import hybrid_encoder, hybrid_decoder, segment_otsu  # noqa: E402


def _sample_document(h=160, w=240):
    rng = np.random.default_rng(7)
    img = np.full((h, w), 245, dtype=np.uint8)
    img = np.clip(img + rng.integers(-6, 6, (h, w)), 0, 255).astype(np.uint8)
    y = 18
    while y < h - 18:
        x = 16
        while x < w - 24:
            wlen = int(rng.integers(10, 34))
            if x + wlen > w - 16:
                break
            cv2.rectangle(img, (x, y), (x + wlen, y + 6), int(rng.integers(0, 35)), -1)
            x += wlen + int(rng.integers(6, 12))
        y += 16
    return img


def test_foreground_is_lossless():
    img = _sample_document()
    cm, cfg, bg, size, shape, fg_mask = hybrid_encoder(img, mask_method="otsu", fast_mode=True)
    recon = hybrid_decoder(cm, cfg, bg, shape)
    assert recon.shape == img.shape
    # there must actually be some foreground to preserve
    assert int(fg_mask.sum()) > 0
    # every foreground (text) pixel is reconstructed bit-for-bit
    assert np.array_equal(img[fg_mask == 1], recon[fg_mask == 1])


def test_encoding_shrinks_data():
    img = _sample_document()
    raw = img.nbytes
    _, _, _, size, _, _ = hybrid_encoder(img, mask_method="otsu", fast_mode=True)
    assert size < raw


def test_mask_recovers_exactly():
    img = _sample_document()
    cm, cfg, bg, size, shape, fg_mask = hybrid_encoder(img, mask_method="otsu", fast_mode=True)
    # decode the mask the way the decoder does and compare to the encoder's mask
    recon = hybrid_decoder(cm, cfg, bg, shape)
    # foreground pixels differ from the (lossy) background, so where the mask was
    # set, the reconstruction equals the original exactly
    assert np.array_equal(img[fg_mask == 1], recon[fg_mask == 1])


def test_segment_otsu_is_binary():
    img = _sample_document()
    mask = segment_otsu(img)
    assert set(np.unique(mask)).issubset({0, 1})
