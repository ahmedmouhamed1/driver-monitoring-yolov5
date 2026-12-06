from PIL import Image
import os

def resize_image(input_path, output_path, size=(640, 640)):
    try:
        # Open the image
        img = Image.open(input_path)
        
        # Calculate aspect ratio
        img_width, img_height = img.size
        aspect_ratio = min(size[0]/img_width, size[1]/img_height)
        
        # Resize while maintaining aspect ratio
        new_width = int(img_width * aspect_ratio)
        new_height = int(img_height * aspect_ratio)
        img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Create a new blank image with the target size and white background
        new_img = Image.new('RGB', size, (255, 255, 255))
        
        # Paste the resized image in the center
        offset = ((size[0] - new_width) // 2, (size[1] - new_height) // 2)
        new_img.paste(img, offset)
        
        # Save the output image
        new_img.save(output_path, 'JPEG', quality=95)
        print(f"Image resized and saved to {output_path}")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    input_image = "input.jpg"  # Replace with your input image path
    output_image = "output.jpg"  # Output image path
    if os.path.exists(input_image):
        resize_image(input_image, output_image)
    else:
        print(f"Input image {input_image} not found")