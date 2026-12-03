import cv2
import numpy as np
import matplotlib.pyplot as plt

def custom_region_growing(image, seed, threshold_val):
    """
    Performs region growing segmentation on a grayscale image.
    
    Parameters:
        image: 2D numpy array representing the grayscale image.
        seed: Tuple (x, y) indicating the starting coordinate.
        threshold_val: Maximum allowed intensity difference for grouping.
    """
    h, w = image.shape
    segmented_mask = np.zeros((h, w), dtype=np.uint8)
    
    # List to manage the coordinates of pixels to check
    pixel_queue = [seed]
    seed_intensity = float(image[seed[1], seed[0]])
    segmented_mask[seed[1], seed[0]] = 255
    
    # Define 8-connected neighborhood relative offsets
    neighborhood_offsets = [(-1, -1), (-1, 0), (-1, 1), 
                            (0, -1),           (0, 1), 
                            (1, -1),  (1, 0),  (1, 1)]
    
    while len(pixel_queue) > 0:
        cx, cy = pixel_queue.pop(0)
        
        for dx, dy in neighborhood_offsets:
            nx, ny = cx + dx, cy + dy
            
            # Verify neighbor is within the image boundaries
            if 0 <= nx < w and 0 <= ny < h:
                # Check if the pixel has already been processed
                if segmented_mask[ny, nx] == 0:
                    pixel_intensity = float(image[ny, nx])
                    
                    # Evaluate similarity criterion
                    if abs(pixel_intensity - seed_intensity) <= threshold_val:
                        segmented_mask[ny, nx] = 255
                        pixel_queue.append((nx, ny))
                        
    return segmented_mask

# Step 1: Read image in grayscale mode
input_path = 'output img/prajwal.jpeg'
img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    # Fallback: Generate a high-contrast synthetic image with distinct regional shapes
    img = np.ones((400, 400), dtype=np.uint8) * 50
    cv2.circle(img, (200, 200), 80, 180, -1)     # Central object 
    cv2.rectangle(img, (40, 40), (140, 140), 220, -1) # Top-left object
    # Add mild smoothing to simulate realistic gradient transitions
    img = cv2.GaussianBlur(img, (5, 5), 0)
    print("[Warning] Target asset missing. Processing synthetic scene instead.")

# Step 2: Implement Otsu Automated Thresholding
otsu_thresh, img_otsu = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print(f"[Info] Otsu dynamically calculated threshold limit: {otsu_thresh}")

# Step 3: Implement Canny Edge Detection
canny_low = 60
canny_high = 160
img_canny = cv2.Canny(img, canny_low, canny_high)

# Step 4: Implement Region-Based Segmentation (Region Growing)
# Seed point chosen near the center of the image to target the circular object
chosen_seed = (200, 200) 
similarity_tolerance = 15.0
img_region_grown = custom_region_growing(img, chosen_seed, similarity_tolerance)

# Step 5: Visualization Pipeline
fig, axes = plt.subplots(1, 4, figsize=(22, 5))

axes[0].imshow(img, cmap='gray')
axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
# Mark the seed position visually on the original frame
axes[0].plot(chosen_seed[0], chosen_seed[1], 'r+', markersize=12, markeredgewidth=2)

axes[1].imshow(img_otsu, cmap='gray')
axes[1].set_title(f'Otsu Thresholding (T={int(otsu_thresh)})', fontsize=12, fontweight='bold')

axes[2].imshow(img_canny, cmap='gray')
axes[2].set_title('Canny Edge Detection', fontsize=12, fontweight='bold')

axes[3].imshow(img_region_grown, cmap='gray')
axes[3].set_title('Region Growing Segmentation', fontsize=12, fontweight='bold')

for ax in axes:
    ax.axis('off')

plt.tight_layout()
plt.show()