import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Ingest primary and secondary images for matching
# Replace these with actual local image paths as needed
img1_path = 'scene_base.jpg'
img2_path = 'scene_transformed.jpg'

img1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread(img2_path, cv2.IMREAD_GRAYSCALE)

if img1 is None or img2 is None:
    # Fallback: Generate a high-contrast synthetic base image if files are missing
    img1 = np.zeros((400, 400), dtype=np.uint8)
    # Add geometric shapes and distinct text for feature extraction
    cv2.putText(img1, "GTU-IPCV", (60, 210), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 255, 4, cv2.LINE_AA)
    cv2.rectangle(img1, (40, 40), (140, 140), 200, -1)
    cv2.circle(img1, (300, 300), 50, 180, -1)
    cv2.rectangle(img1, (260, 60), (340, 140), 230, 3)
    
    # Generate Image 2 by applying an affine transformation (30-degree rotation + translation)
    h, w = img1.shape
    rotation_matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 30.0, 0.9)
    img2 = cv2.warpAffine(img1, rotation_matrix, (w, h))
    print("[Warning] Image files missing. Created a synthetic image pair with a 30-degree rotation.")

# ----------------------------------------------------
# PART A: HARRIS CORNER DETECTION (Performed on Image 1)
# ----------------------------------------------------
# Parameters: input image, neighborhood block size (2), Sobel aperture (3), Harris parameter k (0.04)
harris_dst = cv2.cornerHarris(img1, blockSize=2, ksize=3, k=0.04)

# Dilate the response map to visually emphasize the localized corner peaks
harris_dst = cv2.dilate(harris_dst, None)

# Threshold to isolate the strongest corner responses (e.g., above 1% of the maximum value)
harris_corners_overlay = cv2.cvtColor(img1, cv2.COLOR_GRAY2RGB)
harris_corners_overlay[harris_dst > 0.01 * harris_dst.max()] = [255, 0, 0] # Highlight corners in Red

# ----------------------------------------------------
# PART B: SIFT FEATURE EXTRACTION AND KEYPOINT MATCHING
# ----------------------------------------------------
# Initialize the SIFT detector
sift = cv2.SIFT_create()

# Detect keypoints and compute their descriptors for both images
kp1, des1 = sift.detectAndCompute(img1, None)
kp2, des2 = sift.detectAndCompute(img2, None)
print(f"[Info] SIFT Features Extracted - Image 1: {len(kp1)} points, Image 2: {len(kp2)} points")

# Initialize a Brute-Force Matcher using default L2 norm Euclidean distance
bf_matcher = cv2.BFMatcher(cv2.NORM_L2)

# Find the k=2 nearest neighbors for each descriptor
raw_matches = bf_matcher.knnMatch(des1, des2, k=2)

# Filter the matches using Lowe's ratio test
robust_matches = []
ratio_threshold = 0.75

for m, n in raw_matches:
    if m.distance < ratio_threshold * n.distance:
        robust_matches.append(m)

print(f"[Info] Robust matches retained after Lowe's Ratio Test: {len(robust_matches)}")

# Draw the validated feature correspondences across the two frames
matched_visualization = cv2.drawMatches(
    img1, kp1, img2, kp2, robust_matches, None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    matchColor=(0, 255, 0), singlePointColor=(0, 0, 255)
)

# ----------------------------------------------------
# VISUALIZATION PIPELINE
# ----------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(18, 8))

axes[0].imshow(harris_corners_overlay)
axes[0].set_title('Harris Corner Detection (Image 1)', fontsize=13, fontweight='bold')
axes[0].axis('off')

axes[1].imshow(matched_visualization)
axes[1].set_title(f'SIFT Feature Matching (Matches: {len(robust_matches)})', fontsize=13, fontweight='bold')
axes[1].axis('off')

plt.tight_layout()
plt.show()