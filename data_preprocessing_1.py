import os
import shutil
import random

# raf-db + ck+ + kdef data merging script

BASE_DATASET_DIR = 'dataset'
OUTPUT_DIR = 'dataset_rafd_balanced'
TRAIN_SPLIT = 0.8

# raf-db specific folder mappings (1=surprise, 4=happy, 5=sad, 6=angry, 7=neutral)
# (2=fear and 3=disgust are intentionally ignored)
RAF_DB_MAP = {
    '1': 'surprise',
    '4': 'happy',
    '5': 'sad',
    '6': 'angry',
    '7': 'neutral'
}

# ck+ / kdef standard mapping
CLASS_MAPPING = {
    'anger': 'angry',
    'angry': 'angry',
    'happy': 'happy',
    'neutral': 'neutral',
    'sadness': 'sad',
    'sad': 'sad',
    'surprise': 'surprise'
}

TARGET_CLASSES = ['angry', 'happy', 'neutral', 'sad', 'surprise']

def collect_images():
    collected_data = {cls: [] for cls in TARGET_CLASSES}
    
    # walk through the dataset
    for root, dirs, files in os.walk(BASE_DATASET_DIR):
        folder_name = os.path.basename(root).lower().strip()
        parent_folder_name = os.path.basename(os.path.dirname(root)).upper()
        
        target_class = None
        
        # 1. handle raf-db numeric folders (which might be inside 'train' or 'test')
        if parent_folder_name in ['TRAIN', 'TEST'] or 'RAFD' in root.upper():
            if folder_name in RAF_DB_MAP:
                target_class = RAF_DB_MAP[folder_name]
        
        # 2. handle ck+ and kdef text-based folders
        elif folder_name in CLASS_MAPPING:
            target_class = CLASS_MAPPING[folder_name]
            
        # ignore fer_clean folder completely if it exists to keep our data very clean
        if 'fer_clean' in root.lower():
            continue
            
        # add files if we found a match
        if target_class:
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
            
    print("Gathering pure lab/real-world images from RAF-DB, CK+, and KDEF (Ignoring FER2013)...")
    image_dict = collect_images()
    
    # balance based just on the smallest class to ensure perfect parity
    min_count = min([len(images) for cls, images in image_dict.items()])
    print(f"\nBalancing all classes perfectly to: {min_count} images per class\n")

    # 2. process each class
    for cls in TARGET_CLASSES:
        all_images = image_dict[cls]
        random.shuffle(all_images)
        
        selected_images = all_images[:min_count]
        
        train_count = int(min_count * TRAIN_SPLIT)
        train_images = selected_images[:train_count]
        val_images = selected_images[train_count:]
        
        print(f"Class '{cls}' -> Train: {len(train_images)}, Val: {len(val_images)}")
        
        # 3. copy files to the new balanced directories
        for img_path in train_images:
            random_prefix = str(random.randint(10000, 99999)) + "_"
            dst = os.path.join(OUTPUT_DIR, 'train', cls, random_prefix + os.path.basename(img_path))
            shutil.copy2(img_path, dst)
            
        for img_path in val_images:
            random_prefix = str(random.randint(10000, 99999)) + "_"
            dst = os.path.join(OUTPUT_DIR, 'validation', cls, random_prefix + os.path.basename(img_path))
            shutil.copy2(img_path, dst)

    print(f"\nDone! Your ultra-clean RAF-DB combined dataset is ready in '{OUTPUT_DIR}'.")
    print("Zip 'dataset_rafd_balanced' and upload it to Colab to hit those 90%+ accuracies!")

if __name__ == "__main__":
    process_and_split()
