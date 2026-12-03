import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Ingest text/image data asset
input_path = 'output img/prajwal.jpeg'
img_gray = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)

if img_gray is None:
    # Fallback: Generate a high-contrast synthetic image containing holes, cracks, and noise
    img_gray = np.zeros((400, 400), dtype=np.uint8)
    # Main foreground objects
    cv2.rectangle(img_gray, (50, 50), (180, 180), 180, -1)
    cv2.circle(img_gray, (300, 115), 65, 220, -1)
    cv2.rectangle(img_gray, (100, 240), (300, 340), 150, -1)
    # Add internal holes (background noise inside objects)
    cv2.circle(img_gray, (115, 115), 10, 0, -1)
    cv2.rectangle(img_gray, (180, 280), (200, 300), 0, -1)
    # Add external salt-and-pepper noise spikes
    img_gray[20, 20] = 255
    img_gray[350, 40] = 255
    img_gray[80, 350] = 0
    print("[Warning] File asset missing. Generated synthetic geometric matrix.")

# Step 2: Establish strict Binary Image via Otsu Thresholding
_, img_binary = cv2.threshold(img_gray, 127, 255, cv2.THRESH_BINARY)

# Step 3: Define a 5x5 Rectangular Structuring Element (Kernel)
se_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

# ----------------------------------------------------
# BINARY MORPHOLOGICAL OPERATIONS
# ----------------------------------------------------
bin_erosion  = cv2.erode(img_binary, se_kernel, iterations=1)
bin_dilation = cv2.dilate(img_binary, se_kernel, iterations=1)
bin_opening  = cv2.morphologyEx(img_binary, cv2.MORPH_OPEN, se_kernel)
bin_closing  = cv2.morphologyEx(img_binary, cv2.MORPH_CLOSE, se_kernel)

# ----------------------------------------------------
# GRAYSCALE MORPHOLOGICAL OPERATIONS
# ----------------------------------------------------
gray_erosion  = cv2.erode(img_gray, se_kernel, iterations=1)
gray_dilation = cv2.dilate(img_gray, se_kernel, iterations=1)
gray_opening  = cv2.morphologyEx(img_gray, cv2.MORPH_OPEN, se_kernel)
gray_closing  = cv2.morphologyEx(img_gray, cv2.MORPH_CLOSE, se_kernel)

# ----------------------------------------------------
# VISUALIZATION PIPELINE: BINARY SUITE
# ----------------------------------------------------
fig, axes = plt.subplots(2, 5, figsize=(20, 8))

axes[0, 0].imshow(img_binary, cmap='gray')
axes[0, 0].set_title('Original Binary', fontsize=11, fontweight='bold')
axes[0, 1].imshow(bin_erosion, cmap='gray')
axes[0, 1].set_title('Binary Erosion', fontsize=11, fontweight='bold')
axes[0, 2].imshow(bin_dilation, cmap='gray')
axes[0, 2].set_title('Binary Dilation', fontsize=11, fontweight='bold')
axes[0, 3].imshow(bin_opening, cmap='gray')
axes[0, 3].set_title('Binary Opening', fontsize=11, fontweight='bold')
axes[0, 4].imshow(bin_closing, cmap='gray')
axes[0, 4].set_title('Binary Closing', fontsize=11, fontweight='bold')

# ----------------------------------------------------
# VISUALIZATION PIPELINE: GRAYSCALE SUITE
# ----------------------------------------------------
axes[1, 0].imshow(img_gray, cmap='gray', vmin=0, vmax=255)
axes[1, 0].set_title('Original Grayscale', fontsize=11, fontweight='bold')
axes[1, 1].imshow(gray_erosion, cmap='gray', vmin=0, vmax=255)
axes[1, 1].set_title('Grayscale Erosion', fontsize=11, fontweight='bold')
axes[1, 2].imshow(gray_dilation, cmap='gray', vmin=0, vmax=255)
axes[1, 2].set_title('Grayscale Dilation', fontsize=11, fontweight='bold')
axes[1, 3].imshow(gray_opening, cmap='gray', vmin=0, vmax=255)
axes[1, 3].set_title('Grayscale Opening', fontsize=11, fontweight='bold')
axes[1, 4].imshow(gray_closing, cmap='gray', vmin=0, vmax=255)
axes[1, 4].set_title('Grayscale Closing', fontsize=11, fontweight='bold')

# Format axes clean layout
for row in axes:
    for ax in row:
        ax.axis('off')

plt.tight_layout()
plt.show()