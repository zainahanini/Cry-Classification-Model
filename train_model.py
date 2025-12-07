"""
Complete Training Pipeline for Baby Cry Classification
Trains the DeepInfant model on augmented dataset
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import librosa
import numpy as np
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# Import the model (make sure deepinfant_model.py is in the same directory)
from deepinfant_model import DeepInfantModel, LightweightDeepInfant


class BabyCryDataset(Dataset):
    """Dataset class for baby cry audio files"""
    
    def __init__(self, file_list_path, base_dir="baby_cry_datasets", 
                 sr=16000, duration=3.0, n_mels=128):
        """
        Args:
            file_list_path: Path to file list (train/val/test)
            base_dir: Base directory containing the dataset
            sr: Sample rate for audio
            duration: Duration to pad/truncate audio to
            n_mels: Number of mel bands for spectrogram
        """
        self.base_dir = Path(base_dir)
        self.sr = sr
        self.duration = duration
        self.n_mels = n_mels
        self.max_len = int(sr * duration)
        
        # Load file list
        self.samples = []
        self.labels = []
        self.label_to_idx = {
            'belly_pain': 0,
            'burping': 1,
            'discomfort': 2,
            'hungry': 3,
            'tired': 4
        }
        self.idx_to_label = {v: k for k, v in self.label_to_idx.items()}
        
        with open(file_list_path, 'r') as f:
            for line in f:
                filepath, label = line.strip().split(',')
                self.samples.append(self.base_dir / filepath)
                self.labels.append(self.label_to_idx[label])
    
    def __len__(self):
        return len(self.samples)
    
    def load_audio(self, filepath):
        """Load and preprocess audio file"""
        try:
            # Load audio
            audio, _ = librosa.load(filepath, sr=self.sr, duration=self.duration)
            
            # Pad or truncate to fixed length
            if len(audio) < self.max_len:
                audio = np.pad(audio, (0, self.max_len - len(audio)))
            else:
                audio = audio[:self.max_len]
            
            return audio
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return np.zeros(self.max_len)
    
    def audio_to_melspectrogram(self, audio):
        """Convert audio to mel-spectrogram"""
        # Compute mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sr,
            n_mels=self.n_mels,
            n_fft=2048,
            hop_length=512
        )
        
        # Convert to log scale (dB)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Normalize to [0, 1]
        mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)
        
        return mel_spec_db
    
    def __getitem__(self, idx):
        """Get a single sample"""
        # Load audio
        audio = self.load_audio(self.samples[idx])
        
        # Convert to mel-spectrogram
        mel_spec = self.audio_to_melspectrogram(audio)
        
        # Add channel dimension: (n_mels, time) -> (1, n_mels, time)
        mel_spec = torch.FloatTensor(mel_spec).unsqueeze(0)
        
        # Get label
        label = torch.LongTensor([self.labels[idx]])[0]
        
        return mel_spec, label


class Trainer:
    """Training class for the model"""
    
    def __init__(self, model, train_loader, val_loader, device, 
                 learning_rate=0.001, weight_decay=1e-4):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Loss and optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )
        
        # History
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        
        self.best_val_acc = 0.0
        self.best_model_path = "best_model.pth"
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc="Training")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': running_loss / (pbar.n + 1),
                'acc': 100. * correct / total
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in tqdm(self.val_loader, desc="Validation"):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self, num_epochs):
        """Train the model for multiple epochs"""
        print("="*60)
        print("STARTING TRAINING")
        print("="*60)
        print(f"Device: {self.device}")
        print(f"Epochs: {num_epochs}")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")
        print("="*60)
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print("-"*60)
            
            # Train
            train_loss, train_acc = self.train_epoch()
            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            
            # Validate
            val_loss, val_acc = self.validate()
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)
            
            # Update learning rate
            self.scheduler.step(val_loss)
            
            print(f"\nTrain Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            
            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                torch.save(self.model.state_dict(), self.best_model_path)
                print(f"✓ Saved best model (Val Acc: {val_acc:.2f}%)")
        
        print("\n" + "="*60)
        print("TRAINING COMPLETE!")
        print("="*60)
        print(f"Best Validation Accuracy: {self.best_val_acc:.2f}%")
    
    def plot_history(self, save_path="training_history.png"):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot loss
        ax1.plot(self.train_losses, label='Train Loss')
        ax1.plot(self.val_losses, label='Val Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Plot accuracy
        ax2.plot(self.train_accs, label='Train Acc')
        ax2.plot(self.val_accs, label='Val Acc')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Training history saved to {save_path}")
        plt.close()


def evaluate_model(model, test_loader, device, label_names):
    """Evaluate model on test set"""
    model.eval()
    all_preds = []
    all_labels = []
    
    print("\n" + "="*60)
    print("EVALUATING ON TEST SET")
    print("="*60)
    
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Testing"):
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    # Classification report
    print("\nClassification Report:")
    print("-"*60)
    print(classification_report(all_labels, all_preds, 
                               target_names=label_names,
                               digits=3))
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_names,
                yticklabels=label_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    print("\n✓ Confusion matrix saved to confusion_matrix.png")
    plt.close()
    
    # Calculate accuracy
    accuracy = 100. * sum([1 for p, l in zip(all_preds, all_labels) if p == l]) / len(all_labels)
    print(f"\nTest Accuracy: {accuracy:.2f}%")
    
    return accuracy


def main():
    # Configuration
    BASE_DIR = "baby_cry_datasets"
    BATCH_SIZE = 16
    NUM_EPOCHS = 50
    LEARNING_RATE = 0.001
    USE_LIGHTWEIGHT = False  # Set to True for Raspberry Pi model
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create datasets
    print("\nLoading datasets...")
    train_dataset = BabyCryDataset(f"{BASE_DIR}/train_augmented.txt", BASE_DIR)
    val_dataset = BabyCryDataset(f"{BASE_DIR}/val_augmented.txt", BASE_DIR)
    test_dataset = BabyCryDataset(f"{BASE_DIR}/test_augmented.txt", BASE_DIR)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, 
                             shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, 
                           shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, 
                            shuffle=False, num_workers=0)
    
    # Create model
    if USE_LIGHTWEIGHT:
        print("\nUsing Lightweight DeepInfant (for Raspberry Pi)")
        model = LightweightDeepInfant(input_shape=(128, 94), num_classes=5)
    else:
        print("\nUsing Full DeepInfant Model")
        model = DeepInfantModel(input_shape=(128, 94), num_classes=5)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")
    
    # Create trainer
    trainer = Trainer(model, train_loader, val_loader, device, 
                     learning_rate=LEARNING_RATE)
    
    # Train
    trainer.train(NUM_EPOCHS)
    
    # Plot history
    trainer.plot_history()
    
    # Load best model
    model.load_state_dict(torch.load("best_model.pth"))
    
    # Evaluate on test set
    label_names = ['belly_pain', 'burping', 'discomfort', 'hungry', 'tired']
    test_accuracy = evaluate_model(model, test_loader, device, label_names)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"Best model saved to: best_model.pth")
    print(f"Final test accuracy: {test_accuracy:.2f}%")
    print("\nCompare this to your previous 38% accuracy! 🎉")


if __name__ == "__main__":
    main()