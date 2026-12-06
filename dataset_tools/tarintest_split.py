import os
import shutil
import random

# Set your original image folder
source_folder = "augmented_samples"

# Set destination folders
train_folder = 'augmented_samples/train'
test_folder = 'augmented_samples/test'

# Create destination folders if they don't exist
os.makedirs(train_folder, exist_ok=True)
os.makedirs(test_folder, exist_ok=True)

# Define image extensions to filter
image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp')

# Get all image files from the source folder
all_images = [f for f in os.listdir(source_folder) if f.lower().endswith(image_extensions)]

# Shuffle the list randomly
random.shuffle(all_images)

# Split into 80% train and 20% test
split_index = int(0.8 * len(all_images))
train_images = all_images[:split_index]
test_images = all_images[split_index:]

# Move the files
for image in train_images:
    shutil.copy(os.path.join(source_folder, image), os.path.join(train_folder, image))

for image in test_images:
    shutil.copy(os.path.join(source_folder, image), os.path.join(test_folder, image))

print(f"Total images: {len(all_images)}")
print(f"Training set: {len(train_images)}")
print(f"Testing set: {len(test_images)}")
