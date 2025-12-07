"""
Simple Baby Cry Dataset Organizer
Processes the already-downloaded Donate-a-Cry dataset
"""

import os
import shutil
import random
from pathlib import Path

class SimpleDatasetOrganizer:
    def __init__(self):
        self.base_dir = Path("baby_cry_datasets")
        self.raw_dir = self.base_dir / "raw" / "donate_a_cry"
        self.processed_dir = self.base_dir / "processed"
        
        # Create processed directory
        self.processed_dir.mkdir(exist_ok=True)
        
        self.categories = ['belly_pain', 'burping', 'discomfort', 'hungry', 'tired']
    
    def organize(self):
        """Organize the dataset"""
        print("="*60)
        print("ORGANIZING BABY CRY DATASET")
        print("="*60)
        
        # Check if raw directory exists
        if not self.raw_dir.exists():
            print(f"✗ Error: Directory not found: {self.raw_dir}")
            print("\nPlease make sure your dataset is in:")
            print(f"  {self.raw_dir}")
            return False
        
        print(f"\n✓ Found dataset at: {self.raw_dir}")
        
        # Create category folders in processed directory
        for category in self.categories:
            (self.processed_dir / category).mkdir(exist_ok=True)
        
        # Copy files from each category
        total_files = 0
        for category in self.categories:
            source_path = self.raw_dir / category
            dest_path = self.processed_dir / category
            
            if not source_path.exists():
                print(f"⚠ Warning: Category folder not found: {source_path}")
                continue
            
            # Find all audio files
            audio_files = []
            for ext in ['*.wav', '*.mp3', '*.ogg', '*.flac']:
                audio_files.extend(list(source_path.glob(ext)))
            
            # Copy files
            copied = 0
            for audio_file in audio_files:
                dest_file = dest_path / audio_file.name
                shutil.copy2(audio_file, dest_file)
                copied += 1
            
            total_files += copied
            print(f"  ✓ {category:15s}: {copied:4d} files")
        
        print("-" * 60)
        print(f"  TOTAL:           {total_files:4d} files")
        print("="*60)
        
        if total_files == 0:
            print("\n✗ Error: No audio files found!")
            print("Please check that your audio files are in the category folders.")
            return False
        
        print(f"\n✓ Dataset organized successfully!")
        return True
    
    def create_splits(self, test_size=0.2, val_size=0.1):
        """Create train/validation/test splits"""
        print("\n" + "="*60)
        print("CREATING TRAIN/VALIDATION/TEST SPLITS")
        print("="*60)
        
        train_list = []
        val_list = []
        test_list = []
        
        for category in self.categories:
            category_dir = self.processed_dir / category
            
            if not category_dir.exists():
                continue
            
            # Find all audio files
            audio_files = []
            for ext in ['*.wav', '*.mp3', '*.ogg', '*.flac']:
                audio_files.extend(list(category_dir.glob(ext)))
            
            # Shuffle files
            random.seed(42)  # For reproducibility
            random.shuffle(audio_files)
            
            # Calculate split indices
            n_files = len(audio_files)
            test_idx = int(n_files * (1 - test_size - val_size))
            val_idx = int(n_files * (1 - test_size))
            
            # Split files
            train_files = audio_files[:test_idx]
            val_files = audio_files[test_idx:val_idx]
            test_files = audio_files[val_idx:]
            
            # Add to lists with labels
            train_list.extend([(str(f.relative_to(self.base_dir)), category) for f in train_files])
            val_list.extend([(str(f.relative_to(self.base_dir)), category) for f in val_files])
            test_list.extend([(str(f.relative_to(self.base_dir)), category) for f in test_files])
            
            print(f"  {category:15s}: Train={len(train_files):3d}, Val={len(val_files):3d}, Test={len(test_files):3d}")
        
        # Save to files
        with open(self.base_dir / "train_list.txt", 'w') as f:
            for filepath, label in train_list:
                f.write(f"{filepath},{label}\n")
        
        with open(self.base_dir / "val_list.txt", 'w') as f:
            for filepath, label in val_list:
                f.write(f"{filepath},{label}\n")
        
        with open(self.base_dir / "test_list.txt", 'w') as f:
            for filepath, label in test_list:
                f.write(f"{filepath},{label}\n")
        
        print("-" * 60)
        print(f"  TOTAL:           Train={len(train_list):3d}, Val={len(val_list):3d}, Test={len(test_list):3d}")
        print("="*60)
        
        print(f"\n✓ Splits saved to:")
        print(f"    {self.base_dir / 'train_list.txt'}")
        print(f"    {self.base_dir / 'val_list.txt'}")
        print(f"    {self.base_dir / 'test_list.txt'}")
    
    def print_summary(self):
        """Print dataset summary"""
        print("\n" + "="*60)
        print("DATASET SUMMARY")
        print("="*60)
        
        print(f"\nDataset location: {self.processed_dir}")
        print(f"\nCategories:")
        for category in self.categories:
            print(f"  - {category}")
        
        print(f"\nReady for training! 🚀")
        print("\nNext steps:")
        print("  1. Use data augmentation to expand your dataset")
        print("  2. Implement the DeepInfant model architecture")
        print("  3. Train the model on this dataset")


def main():
    organizer = SimpleDatasetOrganizer()
    
    # Organize the dataset
    success = organizer.organize()
    
    if success:
        # Create train/val/test splits
        organizer.create_splits(test_size=0.2, val_size=0.1)
        
        # Print summary
        organizer.print_summary()
    else:
        print("\n✗ Failed to organize dataset. Please check the error messages above.")


if __name__ == "__main__":
    main()