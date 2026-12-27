# Foreground-Preserving Hybrid Image Compression via Background Downsampling

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

An academic digital image processing project focusing on a **Semantic Hybrid Compression Model** for archival documents. This project was developed as a final academic submission at the Rajshahi University of Engineering & Technology (RUET).

---

## 📖 The Archival Dilemma
When digitizing documents, archivists face a strict trade-off:
- **PNG (Lossless):** Perfectly sharp text, but massive file sizes.
- **JPEG (Lossy):** Small file sizes, but introduces blurry text and compression artifacts.

## 🚀 Our Solution: The Hybrid Methodology
We built a pipeline that separates a document into two semantic layers:
1. **Foreground (Text):** Extracted using Otsu's Thresholding and compressed losslessly via Run-Length Encoding (RLE) and `zlib`. Text remains 100% mathematically perfect (SSIM = 1.0).
2. **Background (Paper):** Text is erased using Telea Inpainting, then the background is heavily downsampled and compressed using standard JPEG. 

By treating the text and the paper differently, we push **compression ratios beyond 60x** while maintaining completely pristine, forensic-quality text—vastly outperforming standard global JPEG compression.

---

## 🛠️ Project Structure

The repository is organized for clarity:

- `main.py`: The core implementation of the Hybrid Compression algorithm.
- `utils.py`: Helper functions for image processing and compression math.
- `IMAGE_Project_Report.pdf`: The final, academic thesis report detailing all mathematical findings.
- `Foreground-Preserving Hybrid Image Compression via Background Downsampling.pptx`: The final slide deck used for the project defense.

---

## ⚙️ Installation & Usage

### 1. Install Dependencies
Ensure you have Python 3.9+ installed. Set up a virtual environment and install the required packages:

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Core Algorithm
A small sample document is bundled at `dataset/sample_document.png`, so the demo
runs out of the box:
```bash
python main.py                         # uses the bundled sample
python main.py --image path/to/doc.png # or your own grayscale document
```

### 3. Run the Tests
A small pytest suite verifies the central guarantee — that the foreground (text)
layer is reconstructed bit-for-bit while the data still shrinks:
```bash
pip install pytest
python -m pytest -q
```

---

## 📊 Key Findings & Results
- **SSIM ≈ 1.0:** Confirmed lossless text preservation across all clean documents.
- **Extreme Compression:** Achieved up to 680x compression on pure, high-resolution digital scans.
- **Limitation:** The current Otsu-based model struggles with heavy scanner noise and dirty backgrounds, inflating file sizes due to noise misclassification. Future work involves Deep Learning (U-Net) or Adaptive Thresholding (Sauvola).

## 👨‍💻 Team
- **Shoaib Bin Rashid** (Roll: 2103025)
- **Md. Oly Hossen** (Roll: 2103007)

*Supervised by Utsha Das, Assistant Professor, Dept. of CSE, RUET.*
