import cv2
import numpy as np
import zlib
import time
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from skimage.filters import threshold_sauvola
def segment_otsu(img):
    _, binary_inv = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return (binary_inv == 255).astype(np.uint8)
def segment_adaptive(img):
    binary_inv = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY_INV, 21, 10)
    return (binary_inv == 255).astype(np.uint8)
def segment_sauvola(img):
    window_size = 25
    thresh_sauvola = threshold_sauvola(img, window_size=window_size)
    binary_inv = (img < thresh_sauvola).astype(np.uint8)
    return binary_inv
def hybrid_encoder(img, mask_method='otsu', bg_downsample_factor=4, bg_jpeg_quality=15, fast_mode=False):
    """
    Encodes the image preserving exact grayscale foreground pixels.
    If fast_mode is True, skips Telea Inpainting (runs 1000x faster, gives ~98% accurate file sizes).
    """
    if mask_method == 'otsu':
        fg_mask = segment_otsu(img)
    elif mask_method == 'adaptive':
        fg_mask = segment_adaptive(img)
    elif mask_method == 'sauvola':
        fg_mask = segment_sauvola(img)
    else:
        raise ValueError("Unknown mask method")
    flat_fg = fg_mask.flatten()
    n = len(flat_fg)
    if n > 0:
        changes = np.nonzero(flat_fg[1:] != flat_fg[:-1])[0] + 1
        run_lengths = np.diff(np.concatenate(([0], changes, [n])))
        if flat_fg[0] == 1:
            run_lengths = np.concatenate(([0], run_lengths))
        run_lengths = run_lengths.astype(np.uint32)
        compressed_mask = zlib.compress(run_lengths.tobytes())
    else:
        compressed_mask = b''
    fg_pixels = img[fg_mask == 1]
    compressed_fg_pixels = zlib.compress(fg_pixels.tobytes())
    kernel = np.ones((5, 5), np.uint8)
    dilated_mask = cv2.dilate(fg_mask, kernel, iterations=1)
    new_w = img.shape[1] // bg_downsample_factor
    new_h = img.shape[0] // bg_downsample_factor
    bg_no_ink = img.copy()
    bg_no_ink[dilated_mask == 1] = 255
    bg_small_orig = cv2.resize(bg_no_ink, (new_w, new_h), interpolation=cv2.INTER_AREA)
    mask_small = cv2.resize(dilated_mask * 255, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    if fast_mode:
        bg_small = bg_small_orig
    else:
        bg_small = cv2.inpaint(bg_small_orig, mask_small, 3, cv2.INPAINT_TELEA)
    _, bg_encoded = cv2.imencode('.jpg', bg_small, [int(cv2.IMWRITE_JPEG_QUALITY), bg_jpeg_quality])
    total_bytes = len(compressed_mask) + len(compressed_fg_pixels) + len(bg_encoded)
    return compressed_mask, compressed_fg_pixels, bg_encoded, total_bytes, img.shape, fg_mask
def hybrid_decoder(compressed_mask, compressed_fg_pixels, bg_encoded, orig_shape):
    h, w = orig_shape
    total_size = h * w
    bg_small = cv2.imdecode(bg_encoded, cv2.IMREAD_GRAYSCALE)
    bg_recovered = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    run_lengths_bytes = zlib.decompress(compressed_mask)
    run_lengths = np.frombuffer(run_lengths_bytes, dtype=np.uint32)
    ends = np.cumsum(run_lengths)
    fg_mask_recovered = np.zeros(total_size, dtype=np.uint8)
    for i in range(1, len(ends), 2):
        start = ends[i-1]
        end = ends[i]
        fg_mask_recovered[start:end] = 1
    fg_mask_recovered = fg_mask_recovered.reshape((h, w))
    fg_pixels_bytes = zlib.decompress(compressed_fg_pixels)
    fg_pixels = np.frombuffer(fg_pixels_bytes, dtype=np.uint8)
    reconstructed = bg_recovered.copy()
    reconstructed[fg_mask_recovered == 1] = fg_pixels
    return reconstructed
def get_jpeg_at_matching_size(img, target_size_bytes):
    best_quality = 1
    best_diff = float('inf')
    best_encoded = None
    for q in range(1, 101):
        _, encoded = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        diff = abs(len(encoded) - target_size_bytes)
        if diff < best_diff:
            best_diff = diff
            best_quality = q
            best_encoded = encoded
    jpeg_img = cv2.imdecode(best_encoded, cv2.IMREAD_GRAYSCALE)
    return jpeg_img, len(best_encoded), best_quality
def calculate_regional_ssim(orig, recon, mask):
    if np.sum(mask) == 0:
        return 1.0
    _, ssim_map = ssim(orig, recon, full=True, data_range=255)
    return np.mean(ssim_map[mask == 1])
