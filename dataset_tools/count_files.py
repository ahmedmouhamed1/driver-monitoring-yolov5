import os

# Set the path to your folder of images
folder_path = "dataset/train"

# Define common image extensions
image_extensions = ('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp')

# Count image files
image_count = sum(
    1 for filename in os.listdir(folder_path)
    if filename.lower().endswith(image_extensions)
)

print(f"Number of images in the folder: {image_count}")
