import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the input image in grayscale mode
input_image_path = 'output img/prajwal.jpeg'
img = cv2.imread(input_image_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    # Fallback: Create an artificial low-contrast dark synthetic image grid if no file exists
    img = np.random.randint(20, 80, size=(400, 400), dtype=np.uint8)
    print("[Warning] Target image file not found. Processing synthetic low-contrast matrix instead.")

# ----------------------------------------------------
# A. LOGARITHMIC TRANSFORMATION
# ----------------------------------------------------
# Convert to float to avoid arithmetic overflow/underflow errors
img_float = img.astype(np.float64)
# Calculate maximum intensity value to define scaling constant 'c'
r_max = np.max(img_float)
c_log = 255.0 / np.log(1.0 + r_max)
# Apply the transformation formula: s = c * log(1 + r)
img_log = c_log * np.log1p(img_float)
# Cast back safely to standard 8-bit unsigned integer data structure
img_log = img_log.astype(np.uint8)

# ----------------------------------------------------
# B. POWER-LAW (GAMMA) TRANSFORMATION (gamma = 0.4 and gamma = 2.5)
# ----------------------------------------------------
# Scale inputs down to normalized [0.0, 1.0] domain
img_normalized = img.astype(np.float64) / 255.0

gamma_bright = 0.4  # Enhances shadow details
gamma_dark = 2.5    # Compresses low-range values, darkens image

out_gamma_bright = np.power(img_normalized, gamma_bright) * 255.0
img_gamma_bright = out_gamma_bright.astype(np.uint8)

out_gamma_dark = np.power(img_normalized, gamma_dark) * 255.0
img_gamma_dark = out_gamma_dark.astype(np.uint8)

# ----------------------------------------------------
# C. HISTOGRAM EQUALIZATION
# ----------------------------------------------------
img_equalized = cv2.equalizeHist(img)

# ----------------------------------------------------
# VISUALIZATION & COMPARISON PIPELINE
# ----------------------------------------------------
# Configure plot grid layout: Row 1 = Images, Row 2 = Corresponding Histograms
fig, axs = plt.subplots(2, 5, figsize=(22, 10))

titles = [
    'Original Image', 
    'Log Transform', 
    'Gamma (0.4) Bright', 
    'Gamma (2.5) Dark', 
    'Hist Equalized'
]
images = [img, img_log, img_gamma_bright, img_gamma_dark, img_equalized]

for i in range(5):
    # Plot Image
    axs[0, i].imshow(images[i], cmap='gray', vmin=0, vmax=255)
    axs[0, i].set_title(titles[i], fontsize=12, fontweight='bold')
    axs[0, i].axis('off')
    
    # Compute and Plot Histogram
    axs[1, i].hist(images[i].ravel(), bins=256, range=[0, 256], color='indigo', alpha=0.7)
    axs[1, i].set_title(f'Histogram {i+1}', fontsize=10)
    axs[1, i].set_xlim([0, 256])
    axs[1, i].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()