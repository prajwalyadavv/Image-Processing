import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image in grayscale mode
input_path = 'output img/prajwal.jpeg'
img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    # Fallback: Generate a high-contrast synthetic grid pattern if file is missing
    img = np.zeros((512, 512), dtype=np.uint8)
    for i in range(16, 512, 64):
        cv2.line(img, (i, 0), (i, 512), 255, 4)
        cv2.line(img, (0, i), (512, i), 255, 4)
    cv2.circle(img, (256, 256), 90, 192, -1)
    print("[Warning] Target file missing. Processing synthetic structural matrix instead.")

rows, cols = img.shape
crow, ccol = rows // 2, cols // 2

# Step 2: Compute 2-D Fast Fourier Transform and shift the zero-frequency component to center
f_transform = np.fft.fft2(img)
f_transform_shifted = np.fft.fftshift(f_transform)

# Calculate the compressed log-magnitude spectrum for visualization
magnitude_spectrum = 20 * np.log(1 + np.abs(f_transform_shifted))

# Step 3: Set up the mesh-grid coordinate system to calculate distances from the center
u = np.arange(rows)
v = np.arange(cols)
U, V = np.meshgrid(u, v, indexing='ij')
D = np.sqrt((U - crow)**2 + (V - ccol)**2)

# Step 4: Define the filter parameters
D0 = 40.0  # Cutoff frequency radius
filter_order = 2  # Order of the Butterworth filter

# ----------------------------------------------------
# DESIGN FILTER MASKS H(u,v)
# ----------------------------------------------------
# A. Ideal Low-Pass Filter (ILPF)
H_ILPF = np.where(D <= D0, 1.0, 0.0)

# B. Ideal High-Pass Filter (IHPF)
H_IHPF = np.where(D > D0, 1.0, 0.0)

# C. Butterworth Low-Pass Filter (BLPF)
H_BLPF = 1.0 / (1.0 + (D / D0) ** (2 * filter_order))

# D. Butterworth High-Pass Filter (BHPF)
# Avoid division by zero at the exact center where D = 0
D_avoid_zero = np.where(D == 0, 1e-5, D)
H_BHPF = 1.0 / (1.0 + (D0 / D_avoid_zero) ** (2 * filter_order))

# ----------------------------------------------------
# APPLY FILTERS AND RECONSTRUCT SPATIAL IMAGES
# ----------------------------------------------------
filter_masks = [H_ILPF, H_IHPF, H_BLPF, H_BHPF]
reconstructed_images = []

for mask in filter_masks:
    # Apply mask element-wise to the centered complex Fourier spectrum
    filtered_spectrum_shifted = f_transform_shifted * mask
    
    # Inverse shift and inverse 2-D FFT
    filtered_spectrum = np.fft.ifftshift(filtered_spectrum_shifted)
    spatial_complex = np.fft.ifft2(filtered_spectrum)
    
    # Extract the real part and clip to valid uint8 intensity bounds
    spatial_real = np.real(spatial_complex)
    spatial_uint8 = np.clip(spatial_real, 0, 255).astype(np.uint8)
    reconstructed_images.append(spatial_uint8)

# ----------------------------------------------------
# VISUALIZATION PIPELINE
# ----------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(18, 11))

# Row 1: Baselines and Ideal Operations
axes[0, 0].imshow(img, cmap='gray')
axes[0, 0].set_title('Original Grayscale Image', fontsize=12, fontweight='bold')
axes[0, 0].axis('off')

axes[0, 1].imshow(magnitude_spectrum, cmap='gray')
axes[0, 1].set_title('Centered Log-Magnitude Spectrum', fontsize=12, fontweight='bold')
axes[0, 1].axis('off')

axes[0, 2].imshow(reconstructed_images[0], cmap='gray')
axes[0, 2].set_title(f'Ideal Lowpass Filter (D0={D0})', fontsize=12, fontweight='bold')
axes[0, 2].axis('off')

# Row 2: Ideal Highpass and Butterworth Alternatives
axes[1, 0].imshow(reconstructed_images[1], cmap='gray')
axes[1, 0].set_title(f'Ideal Highpass Filter (D0={D0})', fontsize=12, fontweight='bold')
axes[1, 0].axis('off')

axes[1, 1].imshow(reconstructed_images[2], cmap='gray')
axes[1, 1].set_title(f'Butterworth Lowpass (D0={D0}, n={filter_order})', fontsize=12, fontweight='bold')
axes[1, 1].axis('off')

axes[1, 2].imshow(reconstructed_images[3], cmap='gray')
axes[1, 2].set_title(f'Butterworth Highpass (D0={D0}, n={filter_order})', fontsize=12, fontweight='bold')
axes[1, 2].axis('off')

plt.tight_layout()
plt.show()