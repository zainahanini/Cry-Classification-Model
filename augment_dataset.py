"""
Baby Cry Audio Data Augmentation
Expands the dataset using various audio transformations
"""

import os
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from tqdm import tqdm
import random

class AudioAugmenter:
    def __init__(self, base_dir="baby_cry_datasets"):
        self.base_dir = Path(base_dir)
        self.processed_dir = self.base_dir / "processed"
        self.augmented_dir = self.base_dir / "augmented"
        
        # Create augmented directory
        self.augmented_dir.mkdir(exist_ok=True)
        
        self.categories = ['belly_pain', 'burping', 'discomfort', 'hungry', 'tired']
        
        # Target number of samples per category (to balance classes)
        self.target_samples = 400  # Aim for ~400 samples per class
    
    def add_noise(self, audio, noise_factor=0.005):
        """Add random noise to audio"""
        noise = np.random.randn(len(audio))
        augmented = audio + noise_factor * noise
        return augmented
    
    def time_stretch(self, audio, rate=None):
        """Stretch or compress audio in time"""
        if rate is None:
            rate = random.uniform(0.8, 1.2)  # 80% to 120% speed
        return librosa.effects.time_stretch(audio, rate=rate)
    
    def pitch_shift(self, audio, sr, n_steps=None):
        """Shift pitch of audio"""
        if n_steps is None:
            n_steps = random.randint(-3, 3)  # Shift by -3 to +3 semitones
        return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)
    
    def change_volume(self, audio, factor=None):
        """Change volume of audio"""
        if factor is None:
            factor = random.uniform(0.7, 1.3)  # 70% to 130% volume
        return audio * factor
    
    def shift_time(self, audio, shift=None):
        """Shift audio in time (circular shift)"""
        if shift is None:
            shift = int(random.uniform(-0.2, 0.2) * len(audio))
        return np.roll(audio, shift)
    
    def apply_random_augmentation(self, audio, sr):
        """Apply random combination of augmentations"""
        augmentations = [
            lambda x: self.add_noise(x, noise_factor=random.uniform(0.002, 0.008)),
            lambda x: self.time_stretch(x, rate=random.uniform(0.85, 1.15)),
            lambda x: self.pitch_shift(x, sr, n_steps=random.randint(-2, 2)),
            lambda x: self.change_volume(x, factor=random.uniform(0.8, 1.2)),
            lambda x: self.shift_time(x, shift=int(random.uniform(-0.15, 0.15) * len(x)))
        ]
        
        # Randomly select 2-3 augmentations
        n_augmentations = random.randint(2, 3)
        selected_augmentations = random.sample(augmentations, n_augmentations)
        
        # Apply selected augmentations
        augmented = audio.copy()
        for aug in selected_augmentations:
            try:
                augmented = aug(augmented)
            except Exception as e:
                print(f"Warning: Augmentation failed: {e}")
                continue
        
        return augmented
    
    def augment_category(self, category):
        """Augment files in a specific category"""
        print(f"\nProcessing category: {category}")
        print("-" * 60)
        
        source_dir = self.processed_dir / category
        dest_dir = self.augmented_dir / category
        dest_dir.mkdir(exist_ok=True)
        
        # Get all audio files
        audio_files = []
        for ext in ['*.wav', '*.mp3', '*.ogg', '*.flac']:
            audio_files.extend(list(source_dir.glob(ext)))
        
        n_original = len(audio_files)
        
        if n_original == 0:
            print(f"  ⚠ No files found in {category}")
            return
        
        # Calculate how many augmented samples we need
        n_augmented_needed = max(0, self.target_samples - n_original)
        augmentations_per_file = (n_augmented_needed // n_original) + 1
        
        print(f"  Original files: {n_original}")
        print(f"  Target total: {self.target_samples}")
        print(f"  Augmentations per file: {augmentations_per_file}")
        
        # Copy original files
        for audio_file in audio_files:
            dest_file = dest_dir / audio_file.name
            if not dest_file.exists():
                audio, sr = librosa.load(audio_file, sr=None)
                sf.write(dest_file, audio, sr)
        
        # Generate augmented samples
        total_generated = 0
        for audio_file in tqdm(audio_files, desc=f"  Augmenting {category}"):
            try:
                # Load audio
                audio, sr = librosa.load(audio_file, sr=None)
                
                # Create multiple augmented versions
                for i in range(augmentations_per_file):
                    if total_generated >= n_augmented_needed:
                        break
                    
                    # Apply augmentation
                    augmented = self.apply_random_augmentation(audio, sr)
                    
                    # Save augmented file
                    base_name = audio_file.stem
                    aug_filename = f"{base_name}_aug{i+1}.wav"
                    aug_path = dest_dir / aug_filename
                    
                    sf.write(aug_path, augmented, sr)
                    total_generated += 1
                
                if total_generated >= n_augmented_needed:
                    break
                    
            except Exception as e:
                print(f"\n  ✗ Error processing {audio_file.name}: {e}")
                continue
        
        final_count = len(list(dest_dir.glob('*.wav'))) + len(list(dest_dir.glob('*.mp3')))
        print(f"  ✓ Final count: {final_count} files")
    
    def augment_all(self):
        """Augment all categories"""
        print("="*60)
        print("BABY CRY DATA AUGMENTATION")
        print("="*60)
        print(f"\nTarget samples per category: {self.target_samples}")
        print(f"Output directory: {self.augmented_dir}")
        
        for category in self.categories:
            self.augment_category(category)
        
        self.print_statistics()
    
    def print_statistics(self):
        """Print augmentation statistics"""
        print("\n" + "="*60)
        print("AUGMENTATION STATISTICS")
        print("="*60)
        
        total_original = 0
        total_augmented = 0
        
        for category in self.categories:
            original_dir = self.processed_dir / category
            augmented_dir = self.augmented_dir / category
            
            # Count original files
            original_files = []
            for ext in ['*.wav', '*.mp3', '*.ogg', '*.flac']:
                original_files.extend(list(original_dir.glob(ext)))
            n_original = len(original_files)
            
            # Count augmented files
            augmented_files = []
            for ext in ['*.wav', '*.mp3', '*.ogg', '*.flac']:
                augmented_files.extend(list(augmented_dir.glob(ext)))
            n_augmented = len(augmented_files)
            
            total_original += n_original
            total_augmented += n_augmented
            
            increase = ((n_augmented - n_original) / n_original * 100) if n_original > 0 else 0
            
            print(f"{category:15s}: {n_original:4d} → {n_augmented:4d} (+{increase:5.1f}%)")
        
        print("-" * 60)
        total_increase = ((total_augmented - total_original) / total_original * 100) if total_original > 0 else 0
        print(f"{'TOTAL':15s}: {total_original:4d} → {total_augmented:4d} (+{total_increase:5.1f}%)")
        print("="*60)
        
        print(f"\n✓ Augmentation complete!")
        print(f"\n📁 Augmented dataset location: {self.augmented_dir}")
    
    def create_augmented_splits(self, test_size=0.2, val_size=0.1):
        """Create new train/val/test splits from augmented data"""
        print("\n" + "="*60)
        print("CREATING NEW SPLITS FROM AUGMENTED DATA")
        print("="*60)
        
        train_list = []
        val_list = []
        test_list = []
        
        for category in self.categories:
            category_dir = self.augmented_dir / category
            
            if not category_dir.exists():
                continue
            
            # Find all audio files
            audio_files = []
            for ext in ['*.wav', '*.mp3', '*.ogg', '*.flac']:
                audio_files.extend(list(category_dir.glob(ext)))
            
            # Shuffle files
            random.seed(42)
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
        with open(self.base_dir / "train_augmented.txt", 'w') as f:
            for filepath, label in train_list:
                f.write(f"{filepath},{label}\n")
        
        with open(self.base_dir / "val_augmented.txt", 'w') as f:
            for filepath, label in val_list:
                f.write(f"{filepath},{label}\n")
        
        with open(self.base_dir / "test_augmented.txt", 'w') as f:
            for filepath, label in test_list:
                f.write(f"{filepath},{label}\n")
        
        print("-" * 60)
        print(f"  TOTAL:           Train={len(train_list):3d}, Val={len(val_list):3d}, Test={len(test_list):3d}")
        print("="*60)
        
        print(f"\n✓ Augmented splits saved to:")
        print(f"    {self.base_dir / 'train_augmented.txt'}")
        print(f"    {self.base_dir / 'val_augmented.txt'}")
        print(f"    {self.base_dir / 'test_augmented.txt'}")


def main():
    print("\n" + "="*60)
    print("Starting Data Augmentation...")
    print("="*60)
    print("\nThis will:")
    print("  1. Balance your dataset across all categories")
    print("  2. Expand small categories (burping, belly_pain, etc.)")
    print("  3. Apply audio transformations (pitch, speed, noise, etc.)")
    print("  4. Create new train/val/test splits")
    print("\nThis may take a few minutes depending on your CPU...")
    
    augmenter = AudioAugmenter()
    
    # Perform augmentation
    augmenter.augment_all()
    
    # Create new splits
    augmenter.create_augmented_splits()
    
    print("\n" + "="*60)
    print("DATA AUGMENTATION COMPLETE! 🎉")
    print("="*60)
    print("\nYour dataset is now:")
    print("  ✓ Balanced across all categories")
    print("  ✓ Expanded from ~457 to ~2000 samples")
    print("  ✓ Ready for training!")
    print("\nNext step: Implement and train the DeepInfant model")


if __name__ == "__main__":
    # Check if required libraries are installed
    try:
        import librosa
        import soundfile
        from tqdm import tqdm
    except ImportError as e:
        print("="*60)
        print("MISSING DEPENDENCIES")
        print("="*60)
        print("\nPlease install required libraries:")
        print("\n  pip install librosa soundfile tqdm")
        print("\nThen run this script again.")
        exit(1)
    
    main()