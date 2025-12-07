"""
Baby Cry Dataset Downloader and Combiner
This script downloads multiple baby cry datasets and combines them for training.
"""

import os
import zipfile
import requests
from pathlib import Path
import shutil

class BabyCryDatasetDownloader:
    def __init__(self, base_dir="baby_cry_datasets"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)
        
        # Create subdirectories
        self.raw_dir = self.base_dir / "raw"
        self.processed_dir = self.base_dir / "processed"
        self.raw_dir.mkdir(exist_ok=True)
        self.processed_dir.mkdir(exist_ok=True)
        
    def download_file(self, url, destination):
        """Download a file from URL to destination"""
        print(f"Downloading from {url}...")
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            block_size = 8192
            downloaded = 0
            
            with open(destination, 'wb') as f:
                for chunk in response.iter_content(chunk_size=block_size):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0:
                            progress = (downloaded / total_size) * 100
                            print(f"\rProgress: {progress:.1f}%", end='')
            
            print(f"\n✓ Downloaded to {destination}")
            return True
        except Exception as e:
            print(f"\n✗ Error downloading: {e}")
            return False
    
    def extract_zip(self, zip_path, extract_to):
        """Extract a zip file"""
        print(f"Extracting {zip_path}...")
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(extract_to)
            print(f"✓ Extracted to {extract_to}")
            return True
        except Exception as e:
            print(f"✗ Error extracting: {e}")
            return False
    
    def download_donate_a_cry(self):
        """Download Donate-a-Cry dataset from GitHub"""
        print("\n" + "="*60)
        print("DOWNLOADING: Donate-a-Cry Dataset")
        print("="*60)
        
        # GitHub raw URL for the dataset
        urls = {
            "belly_pain": "https://github.com/gveres/donateacry-corpus/tree/master/donateacry_corpus_cleaned_and_updated_data/belly_pain",
            "burping": "https://github.com/gveres/donateacry-corpus/tree/master/donateacry_corpus_cleaned_and_updated_data/burping",
            "discomfort": "https://github.com/gveres/donateacry-corpus/tree/master/donateacry_corpus_cleaned_and_updated_data/discomfort",
            "hungry": "https://github.com/gveres/donateacry-corpus/tree/master/donateacry_corpus_cleaned_and_updated_data/hungry",
            "tired": "https://github.com/gveres/donateacry-corpus/tree/master/donateacry_corpus_cleaned_and_updated_data/tired"
        }
        
        print("\nNote: You'll need to manually download Donate-a-Cry from:")
        print("https://github.com/gveres/donateacry-corpus")
        print("\nSteps:")
        print("1. Visit the URL above")
        print("2. Click 'Code' -> 'Download ZIP'")
        print("3. Extract it to:", self.raw_dir / "donate_a_cry")
        print("\nPress Enter when done (or type 'skip' to skip this dataset)...")
        
        user_input = input().strip().lower()
        if user_input == 'skip':
            print("⊘ Skipped Donate-a-Cry dataset")
            return False
        
        # Check if user extracted it
        donate_dir = self.raw_dir / "donate_a_cry"
        if donate_dir.exists():
            print("✓ Donate-a-Cry dataset found!")
            return True
        else:
            print("✗ Dataset not found. Please extract it to the correct location.")
            return False
    
    def download_kaggle_datasets(self):
        """Guide user to download Kaggle datasets"""
        print("\n" + "="*60)
        print("DOWNLOADING: Kaggle Baby Cry Datasets")
        print("="*60)
        
        kaggle_datasets = [
            {
                "name": "Baby Cry Sense Dataset",
                "url": "https://www.kaggle.com/datasets/your-dataset-url-here",
                "dir_name": "baby_cry_sense"
            }
        ]
        
        print("\nFor Kaggle datasets, you need to:")
        print("1. Install Kaggle API: pip install kaggle")
        print("2. Set up Kaggle API credentials")
        print("3. Download datasets using: kaggle datasets download -d <dataset-id>")
        print("\nOr manually download from Kaggle website and extract to:")
        print(f"  {self.raw_dir}")
        print("\nPopular baby cry datasets on Kaggle:")
        print("- Search 'baby cry' on kaggle.com/datasets")
        print("\nPress Enter when done (or type 'skip' to skip)...")
        
        user_input = input().strip().lower()
        if user_input == 'skip':
            print("⊘ Skipped Kaggle datasets")
            return False
        
        return True
    
    def organize_datasets(self):
        """Organize all downloaded datasets into a unified structure"""
        print("\n" + "="*60)
        print("ORGANIZING DATASETS")
        print("="*60)
        
        # Create category folders
        categories = ['belly_pain', 'burping', 'discomfort', 'hungry', 'tired']
        
        for category in categories:
            category_dir = self.processed_dir / category
            category_dir.mkdir(exist_ok=True)
        
        # Copy files from Donate-a-Cry if it exists
        donate_dir = self.raw_dir / "donate_a_cry"
        if donate_dir.exists():
            print(f"\nProcessing Donate-a-Cry dataset...")
            self._copy_donate_a_cry(donate_dir)
        
        # Process other datasets
        for subdir in self.raw_dir.iterdir():
            if subdir.is_dir() and subdir.name != "donate_a_cry":
                print(f"\nProcessing {subdir.name}...")
                self._copy_generic_dataset(subdir)
        
        # Print statistics
        self._print_statistics()
    
    def _copy_donate_a_cry(self, source_dir):
        """Copy Donate-a-Cry files to organized structure"""
        # Look for the actual data directory
        possible_paths = [
            source_dir / "donateacry_corpus_cleaned_and_updated_data",
            source_dir / "donateacry-corpus-master" / "donateacry_corpus_cleaned_and_updated_data",
            source_dir
        ]
        
        data_dir = None
        for path in possible_paths:
            if path.exists():
                data_dir = path
                break
        
        if not data_dir:
            print(f"⚠ Could not find data directory in {source_dir}")
            return
        
        categories = ['belly_pain', 'burping', 'discomfort', 'hungry', 'tired']
        
        for category in categories:
            category_path = data_dir / category
            if category_path.exists():
                dest_path = self.processed_dir / category
                
                # Copy all .wav or .mp3 files
                audio_files = list(category_path.glob('*.wav')) + list(category_path.glob('*.mp3'))
                
                for audio_file in audio_files:
                    dest_file = dest_path / f"donate_{audio_file.name}"
                    shutil.copy2(audio_file, dest_file)
                
                print(f"  ✓ Copied {len(audio_files)} files to {category}")
    
    def _copy_generic_dataset(self, source_dir):
        """Copy files from generic dataset structure"""
        # This is a generic handler for other datasets
        # You may need to customize this based on the actual structure
        
        for root, dirs, files in os.walk(source_dir):
            audio_files = [f for f in files if f.endswith(('.wav', '.mp3', '.ogg', '.flac'))]
            
            if audio_files:
                # Try to infer category from directory name
                dir_name = Path(root).name.lower()
                
                # Map directory names to our categories
                category_mapping = {
                    'belly_pain': 'belly_pain',
                    'pain': 'belly_pain',
                    'burping': 'burping',
                    'burp': 'burping',
                    'discomfort': 'discomfort',
                    'uncomfortable': 'discomfort',
                    'hungry': 'hungry',
                    'hunger': 'hungry',
                    'tired': 'tired',
                    'sleepy': 'tired',
                }
                
                category = None
                for key, value in category_mapping.items():
                    if key in dir_name:
                        category = value
                        break
                
                if category:
                    dest_path = self.processed_dir / category
                    for audio_file in audio_files:
                        source_file = Path(root) / audio_file
                        dest_file = dest_path / f"{source_dir.name}_{audio_file}"
                        shutil.copy2(source_file, dest_file)
    
    def _print_statistics(self):
        """Print dataset statistics"""
        print("\n" + "="*60)
        print("DATASET STATISTICS")
        print("="*60)
        
        total_files = 0
        for category_dir in self.processed_dir.iterdir():
            if category_dir.is_dir():
                audio_files = list(category_dir.glob('*.wav')) + \
                             list(category_dir.glob('*.mp3')) + \
                             list(category_dir.glob('*.ogg')) + \
                             list(category_dir.glob('*.flac'))
                
                count = len(audio_files)
                total_files += count
                print(f"{category_dir.name:20s}: {count:4d} files")
        
        print("-" * 60)
        print(f"{'TOTAL':20s}: {total_files:4d} files")
        print("="*60)
        
        if total_files == 0:
            print("\n⚠ WARNING: No audio files found!")
            print("Please make sure you've downloaded and extracted datasets correctly.")
        else:
            print(f"\n✓ Success! Your dataset is ready at: {self.processed_dir}")
    
    def create_train_test_split(self, test_size=0.2):
        """Create train/test split and save file lists"""
        print("\n" + "="*60)
        print("CREATING TRAIN/TEST SPLIT")
        print("="*60)
        
        import random
        
        train_list = []
        test_list = []
        
        for category_dir in self.processed_dir.iterdir():
            if category_dir.is_dir():
                audio_files = list(category_dir.glob('*.wav')) + \
                             list(category_dir.glob('*.mp3')) + \
                             list(category_dir.glob('*.ogg')) + \
                             list(category_dir.glob('*.flac'))
                
                # Shuffle files
                random.shuffle(audio_files)
                
                # Split
                split_idx = int(len(audio_files) * (1 - test_size))
                train_files = audio_files[:split_idx]
                test_files = audio_files[split_idx:]
                
                # Add to lists with labels
                category = category_dir.name
                train_list.extend([(str(f), category) for f in train_files])
                test_list.extend([(str(f), category) for f in test_files])
        
        # Save to files
        with open(self.base_dir / "train_list.txt", 'w') as f:
            for filepath, label in train_list:
                f.write(f"{filepath},{label}\n")
        
        with open(self.base_dir / "test_list.txt", 'w') as f:
            for filepath, label in test_list:
                f.write(f"{filepath},{label}\n")
        
        print(f"✓ Train set: {len(train_list)} files")
        print(f"✓ Test set: {len(test_list)} files")
        print(f"✓ Split saved to {self.base_dir}")


def main():
    print("="*60)
    print("BABY CRY DATASET DOWNLOADER")
    print("="*60)
    print("\nThis script will help you download and organize baby cry datasets.")
    print("You'll need to manually download some datasets due to terms of service.")
    
    downloader = BabyCryDatasetDownloader()
    
    # Download datasets
    downloader.download_donate_a_cry()
    downloader.download_kaggle_datasets()
    
    # Organize everything
    downloader.organize_datasets()
    
    # Create train/test split
    downloader.create_train_test_split(test_size=0.2)
    
    print("\n" + "="*60)
    print("DOWNLOAD COMPLETE!")
    print("="*60)
    print(f"\nYour organized dataset is located at:")
    print(f"  {downloader.processed_dir}")
    print(f"\nTrain/test split files:")
    print(f"  {downloader.base_dir / 'train_list.txt'}")
    print(f"  {downloader.base_dir / 'test_list.txt'}")
    print("\nNext steps:")
    print("1. Review the dataset statistics above")
    print("2. Use the organized dataset for training your model")
    print("3. Consider data augmentation to expand your dataset further")


if __name__ == "__main__":
    main()