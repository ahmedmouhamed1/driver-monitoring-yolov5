import cv2
import numpy as np
import os
import zipfile
import random
from PIL import Image, ImageEnhance, ImageFilter
from scipy import ndimage

# =======================
# AUGMENTATION FUNCTIONS
# =======================

def geometric_augment(img):
    # Random rotation (-15 to 15 degrees)
    if random.random() > 0.3:
        angle = random.uniform(-15, 15)
        img = ndimage.rotate(img, angle, reshape=False, mode='reflect')
    
    # Random scaling (80% to 120%)
    if random.random() > 0.3:
        scale = random.uniform(0.8, 1.2)
        h, w = img.shape[:2]
        img = cv2.resize(img, (int(w*scale), int(h*scale)))
        img = cv2.resize(img, (w, h))  # Return to original size
    
    # Perspective warp
    if random.random() > 0.7:
        h, w = img.shape[:2]
        pts1 = np.float32([[0,0],[w,0],[0,h],[w,h]])
        pts2 = np.float32([[random.randint(-50,50), random.randint(-50,50)],
                          [w+random.randint(-50,50), random.randint(-50,50)],
                          [random.randint(-50,50), h+random.randint(-50,50)],
                          [w+random.randint(-50,50), h+random.randint(-50,50)]])
        M = cv2.getPerspectiveTransform(pts1, pts2)
        img = cv2.warpPerspective(img, M, (w,h))
    
    return img

def color_augment(img):
    # Convert to PIL for color operations
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    
    # Random brightness/contrast
    enhancer = ImageEnhance.Brightness(pil_img)
    pil_img = enhancer.enhance(random.uniform(0.7, 1.3))
    
    enhancer = ImageEnhance.Contrast(pil_img)
    pil_img = enhancer.enhance(random.uniform(0.7, 1.3))
    
    # Random color balance
    r, g, b = pil_img.split()
    r = r.point(lambda i: i * random.uniform(0.8, 1.2))
    g = g.point(lambda i: i * random.uniform(0.8, 1.2))
    b = b.point(lambda i: i * random.uniform(0.8, 1.2))
    pil_img = Image.merge('RGB', (r, g, b))
    
    # Convert back to OpenCV
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    
    # HSV augmentations
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[...,0] = (hsv[...,0] + random.randint(-20, 20)) % 180  # Hue
    hsv[...,1] = np.clip(hsv[...,1] * random.uniform(0.5, 1.5), 0, 255)  # Saturation
    hsv[...,2] = np.clip(hsv[...,2] * random.uniform(0.7, 1.3), 0, 255)  # Value
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    return img

def noise_augment(img):
    # Gaussian noise
    if random.random() > 0.5:
        noise = np.random.normal(0, random.uniform(0, 15), img.shape)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
    
    # Salt & pepper noise
    if random.random() > 0.7:
        amount = random.uniform(0, 0.01)
        s_vs_p = random.uniform(0.3, 0.7)
        
        # Salt
        num_salt = np.ceil(amount * img.size * s_vs_p)
        coords = [np.random.randint(0, i-1, int(num_salt)) for i in img.shape]
        img[tuple(coords)] = 255
        
        # Pepper
        num_pepper = np.ceil(amount * img.size * (1. - s_vs_p))
        coords = [np.random.randint(0, i-1, int(num_pepper)) for i in img.shape]
        img[tuple(coords)] = 0
    
    return img

def advanced_augment(img):
    # Motion blur
    if random.random() > 0.8:
        size = random.randint(5, 15)
        kernel = np.zeros((size, size))
        kernel[int((size-1)/2), :] = np.ones(size)
        kernel /= size
        img = cv2.filter2D(img, -1, kernel)
    
    # Elastic deformations
    if random.random() > 0.9:
        alpha = random.randint(100, 200)
        sigma = random.randint(8, 12)
        random_state = np.random.RandomState(None)
        
        shape = img.shape[:2]
        dx = ndimage.gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma) * alpha
        dy = ndimage.gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma) * alpha
        
        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        indices = np.reshape(y+dy, (-1, 1)), np.reshape(x+dx, (-1, 1))
        
        for c in range(img.shape[2]):
            img[..., c] = ndimage.map_coordinates(img[..., c], indices, order=1).reshape(shape)
    
    return img

# =======================
# MAIN GENERATION CODE
# =======================

def generate_augmented_image(input_path, output_path):
    img = cv2.imread(input_path)
    
    # Apply all augmentations with random probabilities
    if random.random() > 0.1: img = geometric_augment(img)
    if random.random() > 0.1: img = color_augment(img)
    if random.random() > 0.3: img = noise_augment(img)
    if random.random() > 0.5: img = advanced_augment(img)
    
    cv2.imwrite(output_path, img)

# Generate 3000 samples
base_image = "fainting_driver_0001.jpg"  # Your source image
output_dir = "augmented_samples"
os.makedirs(output_dir, exist_ok=True)

for i in range(3000):
    output_path = f"{output_dir}/faint_aug_{i:04d}.jpg"
    generate_augmented_image(base_image, output_path)
    print(f"Generated sample {i+1}/3000", end='\r')

# Create ZIP archive
print("\nCreating ZIP file...")
with zipfile.ZipFile('fainting_augmented_dataset.zip', 'w', zipfile.ZIP_DEFLATED) as zipf:
    for root, _, files in os.walk(output_dir):
        for file in files:
            zipf.write(os.path.join(root, file), file)

print("Done! 3000 augmented samples created in fainting_augmented_dataset.zip")