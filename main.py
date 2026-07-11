import os
import io
import time
import zlib
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from rich.console import Console
from rich.table import Table
from rich import box
from utils import hybrid_encoder, hybrid_decoder, get_jpeg_at_matching_size, calculate_regional_ssim
def format_size(size_bytes):
    """Converts raw bytes into a human-readable string (KB, MB)."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.2f} MB"
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid Document Compression Forensics")
    parser.add_argument('--image', type=str, default='dataset/qit05f00-page2_20.png', help="Path to document image")
    args = parser.parse_args()
    sample_img_path = args.image
    if not os.path.exists(sample_img_path):
        raise FileNotFoundError(f"Image not found at {sample_img_path}. Did you provide the correct path?")
    orig_img = cv2.imread(sample_img_path, cv2.IMREAD_GRAYSCALE)
    print(f"Loaded image: {os.path.basename(sample_img_path)} with dimensions {orig_img.shape}")
    uncompressed_size = orig_img.nbytes
    _, png_encoded = cv2.imencode('.png', orig_img)
    png_size = len(png_encoded)
    print("\nStep 3: Compressing using Proposed Hybrid Predictive Model...")
    start_time = time.time()
    comp_mask, comp_fg_pixels, comp_bg, hybrid_size, orig_shape, fg_mask = hybrid_encoder(orig_img, mask_method='otsu')
    encoding_time = time.time() - start_time
    print("Step 4: Decompressing Proposed Hybrid Predictive Model...")
    dec_start = time.time()
    hybrid_recon = hybrid_decoder(comp_mask, comp_fg_pixels, comp_bg, orig_shape)
    decoding_time = time.time() - dec_start
    print("Step 5: Generating Baselines for Comparison...")
    jpeg_recon, jpeg_size, jpeg_q = get_jpeg_at_matching_size(orig_img, hybrid_size)
    png_recon = cv2.imdecode(png_encoded, cv2.IMREAD_GRAYSCALE)
    print("\nStep 6: Evaluating Forensic and Compression Metrics...")
    cr_hybrid = uncompressed_size / hybrid_size
    cr_png = uncompressed_size / png_size
    cr_jpeg = uncompressed_size / jpeg_size
    total_pixels = orig_img.shape[0] * orig_img.shape[1]
    bpp_png = (png_size * 8) / total_pixels
    bpp_jpeg = (jpeg_size * 8) / total_pixels
    bpp_hybrid = (hybrid_size * 8) / total_pixels
    psnr_hybrid = psnr(orig_img, hybrid_recon, data_range=255)
    psnr_jpeg = psnr(orig_img, jpeg_recon, data_range=255)
    ssim_hybrid = ssim(orig_img, hybrid_recon, data_range=255)
    ssim_jpeg = ssim(orig_img, jpeg_recon, data_range=255)
    local_ssim_hybrid = calculate_regional_ssim(orig_img, hybrid_recon, fg_mask)
    local_ssim_jpeg = calculate_regional_ssim(orig_img, jpeg_recon, fg_mask)
    tag_hybrid = "(PERFECT)" if abs(local_ssim_hybrid - 1.0) < 1e-3 else f"(DEGRADED: {local_ssim_hybrid:.3f})"
    console = Console()
    table = Table(title="PERFORMANCE REPORT", show_header=True, header_style="bold cyan", title_style="bold yellow", box=box.ROUNDED)
    table.add_column("Metric", style="bold white", width=25)
    table.add_column("Baseline PNG", style="white", width=15)
    table.add_column("Baseline JPEG", style="white", width=15)
    table.add_column("Proposed Hybrid Model", style="bold green", width=25)
    table.add_row("Compressed Size", format_size(png_size), format_size(jpeg_size), format_size(hybrid_size))
    table.add_row("Efficiency (Bits Per Pixel)", f"{bpp_png:.3f}", f"{bpp_jpeg:.3f}", f"{bpp_hybrid:.3f}")
    table.add_row("Compression Ratio (CR)", f"{cr_png:.2f}x", f"{cr_jpeg:.2f}x", f"{cr_hybrid:.2f}x")
    table.add_row("Global PSNR (dB)", "Infinite", f"{psnr_jpeg:.2f}", f"{psnr_hybrid:.2f}")
    table.add_row("Global SSIM", "1.000", f"{ssim_jpeg:.3f}", f"{ssim_hybrid:.3f}")
    hybrid_ssim_str = f"{local_ssim_hybrid:.3f} {tag_hybrid}"
    if "(PERFECT)" in tag_hybrid:
        hybrid_ssim_str = f"[bold green]{hybrid_ssim_str}[/bold green]"
    else:
        hybrid_ssim_str = f"[bold red]{hybrid_ssim_str}[/bold red]"
    table.add_row("Forensic Text SSIM", "1.000", f"{local_ssim_jpeg:.3f}", hybrid_ssim_str)
    table.add_row("Algorithm Speed (Encoding)", "N/A", "N/A", f"{encoding_time:.4f}s")
    console.print("\n")
    console.print(table)
    console.print(f"[dim]Note: Baseline JPEG used Quality={jpeg_q} to achieve an equal file size.[/dim]\n")
    print("Step 7: Saving reconstructed files to Output/ and rendering verification charts...")
    os.makedirs("Output", exist_ok=True)
    base_name = os.path.splitext(os.path.basename(sample_img_path))[0]
    cv2.imwrite(f"Output/{base_name}_hybrid_recon.png", hybrid_recon)
    cv2.imwrite(f"Output/{base_name}_jpeg_baseline.jpg", jpeg_recon)
    crop_top = 0.3      
    crop_bottom = 0.5   
    crop_left = 0.15     
    crop_right = 0.65
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    fig.suptitle("Forensic Visual Comparison", fontsize=16, fontweight='bold')
    axes[0].imshow(orig_img, cmap='gray')
    axes[0].set_title("Original Document (Tobacco800)")
    axes[0].axis('off')
    h, w = orig_img.shape
    crop_box = [int(h*crop_top), int(h*crop_bottom), int(w*crop_left), int(w*crop_right)] 
    axes[1].imshow(jpeg_recon[crop_box[0]:crop_box[1], crop_box[2]:crop_box[3]], cmap='gray')
    axes[1].set_title(f"Standard JPEG Zoom (Q={jpeg_q})\nText Blur / Ghosting Artifacts")
    axes[1].axis('off')
    axes[2].imshow(hybrid_recon[crop_box[0]:crop_box[1], crop_box[2]:crop_box[3]], cmap='gray')
    axes[2].set_title(f"Proposed Hybrid Model Zoom\nPixel-Perfect Forensics (SSIM: {local_ssim_hybrid:.2f})")
    axes[2].axis('off')
    plt.tight_layout()
    plot_path = f"Output/{base_name}_comparison_plot.png"
    plt.savefig(plot_path, dpi=300)
    print(f"✅ Saved plot to {plot_path}")
    print("Close the plot window to exit.")
    plt.show()
