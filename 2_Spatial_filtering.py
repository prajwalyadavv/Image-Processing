import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Load the image in grayscale mode
input_path = 'output img/prajwal.jpeg'
img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    # Fallback: Generate a high-contrast synthetic image if the file does not exist
    img = np.zeros((400, 400), dtype=np.uint8)
    cv2.rectangle(img, (60, 60), (340, 340), 255, -1)
    cv2.circle(img, (200, 200), (75), 128, -1)
    cv2.putText(img, "IPCV LAB", (120, 375), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 255, 3)
    print("[Warning] File not found. Running the script with a synthetic test image.")

# A. SMOOTHING: LINEAR MEAN (BOX) FILTER
img_mean = cv2.blur(img, (5, 5))

# B. SMOOTHING: GAUSSIAN BLUR FILTER
img_gaussian = cv2.GaussianBlur(img, (5, 5), sigmaX=0)

# C. SHARPENING: LAPLACIAN OPERATOR
# Use cv2.CV_64F to preserve negative values generated during subtraction
laplacian_map = cv2.Laplacian(img, cv2.CV_64F, ksize=3)
# Sharpened image = Original image - Laplacian gradient (for negative center mask)
img_laplacian_sharp = img.astype(np.float64) - laplacian_map
# Ensure pixel intensities are restricted to standard [0, 255] bounds
img_laplacian_sharp = np.clip(img_laplacian_sharp, 0, 255).astype(np.uint8)

# D. SHARPENING: UNSHARP MASKING
# Step 1: Smooth the original image
img_smooth = cv2.GaussianBlur(img, (5, 5), sigmaX=1.5)
# Step 2: Subtract the smoothed image from the original to isolate high-frequency components
mask_high_freq = cv2.subtract(img, img_smooth)
# Step 3: Add the mask back to the original image (using a gain parameter k = 1.0)
k_gain = 1.0
img_unsharp_sharp = img.astype(np.float64) + (k_gain * mask_high_freq.astype(np.float64))
img_unsharp_sharp = np.clip(img_unsharp_sharp, 0, 255).astype(np.uint8)

# VISUALIZATION PIPELINE: Side-by-Side Comparison
fig, axes = plt.subplots(1, 5, figsize=(24, 5))
display_list = [img, img_mean, img_gaussian, img_laplacian_sharp, img_unsharp_sharp]
title_list = [
    'Original Image', 
    'Mean Blur (5x5)', 
    'Gaussian Blur (5x5)', 
    'Laplacian Sharpened', 
    'Unsharp Masking'
]

for idx in range(5):
    axes[idx].imshow(display_list[idx], cmap='gray', vmin=0, vmax=255)
    axes[idx].set_title(title_list[idx], fontsize=13, fontweight='bold')
    axes[idx].axis('off')

plt.tight_layout()
plt.show()