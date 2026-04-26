import os
import shutil
import random

# advanced data merging & balancing script

# your raw datasets
BASE_DATASET_DIR = 'dataset'
OUTPUT_DIR = 'dataset_balanced'
TRAIN_SPLIT = 0.8

# mapping folder names across different datasets to our standard 5 classes
CLASS_MAPPING = {
    'anger': 'angry',     # CK+ uses 'anger'
    'angry': 'angry',
    'happy': 'happy',
    'neutral': 'neutral',
    'sadness': 'sad',     # CK+ uses 'sadness'
    'sad': 'sad',
    'surprise': 'surprise'
}

# we want these exactly
TARGET_CLASSES = ['angry', 'happy', 'neutral', 'sad', 'surprise']

def collect_images():
    collected_data = {cls: [] for cls in TARGET_CLASSES}
    
    # let's walk through the entire 'dataset' directory recursively
    for root, dirs, files in os.walk(BASE_DATASET_DIR):
        folder_name = os.path.basename(root).lower().strip()
        
        # if this folder is one of our target emotions (or mapped to one)
        if folder_name in CLASS_MAPPING:
            target_class = CLASS_MAPPING[folder_name]
            
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff')):
                    full_path = os.path.join(root, file)
                    collected_data[target_class].append(full_path)
                    
    return collected_data

def process_and_split():
    # 1. create output structure
    for split in ['train', 'validation']:
        for cls in TARGET_CLASSES:
            os.makedirs(os.path.join(OUTPUT_DIR, split, cls), exist_ok=True)
            
    print("Gathering images from FER, KDEF, and CK+...")
    image_dict = collect_images()
    
    # find the minimum count across classes to balance the dataset exactly
    # (since you have ~2800 to ~3000 images per class, let's just balance them to the smallest number)
    min_count = min([len(images) for cls, images in image_dict.items()])
    print(f"\nBalancing all classes perfectly to: {min_count} images per class\n")

    # 2. process each class
    for cls in TARGET_CLASSES:
        all_images = image_dict[cls]
        
        # shuffle for randomness
        random.shuffle(all_images)
        
        # limit to min_count to ensure perfect balance
        selected_images = all_images[:min_count]
        
        # split into training and validation
        train_count = int(min_count * TRAIN_SPLIT)
        train_images = selected_images[:train_count]
        val_images = selected_images[train_count:]
        
        print(f"Class '{cls}' -> Train: {len(train_images)}, Val: {len(val_images)}")
        
        # 3. copy files to the new balanced directories
        for img_path in train_images:
            dst = os.path.join(OUTPUT_DIR, 'train', cls, os.path.basename(img_path))
            # just in case of filename collisions across datasets, prefix with a random number
            random_prefix = str(random.randint(10000, 99999)) + "_"
            dst = os.path.join(OUTPUT_DIR, 'train', cls, random_prefix + os.path.basename(img_path))
            shutil.copy2(img_path, dst)
            
        for img_path in val_images:
            dst = os.path.join(OUTPUT_DIR, 'validation', cls, os.path.basename(img_path))
            random_prefix = str(random.randint(10000, 99999)) + "_"
            dst = os.path.join(OUTPUT_DIR, 'validation', cls, random_prefix + os.path.basename(img_path))
            shutil.copy2(img_path, dst)

    print(f"\nDone! Your balanced and combined dataset is ready in '{OUTPUT_DIR}'.")
    print("You can now zip the 'dataset_balanced' folder and upload it to Google Colab!")

if __name__ == "__main__":
    if not os.path.exists(BASE_DATASET_DIR):
        print(f"Error: Could not find '{BASE_DATASET_DIR}'. Please ensure it exists.")
    else:
        process_and_split()
