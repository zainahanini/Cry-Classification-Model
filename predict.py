"""
Inference Script for Baby Cry Classification
Use the trained model to predict on new audio files
"""

import torch
import librosa
import numpy as np
from pathlib import Path
import argparse

from deepinfant_model import DeepInfantModel, LightweightDeepInfant


class BabyCryPredictor:
    """Predictor class for baby cry classification"""
    
    def __init__(self, model_path, model_type='full', device=None):
        """
        Args:
            model_path: Path to trained model weights
            model_type: 'full' or 'lightweight'
            device: torch device (auto-detect if None)
        """
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load model
        if model_type == 'lightweight':
            self.model = LightweightDeepInfant(input_shape=(128, 94), num_classes=5)
        else:
            self.model = DeepInfantModel(input_shape=(128, 94), num_classes=5)
        
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        # Label mapping
        self.idx_to_label = {
            0: 'belly_pain',
            1: 'burping',
            2: 'discomfort',
            3: 'hungry',
            4: 'tired'
        }
        
        # Audio parameters
        self.sr = 16000
        self.duration = 3.0
        self.max_len = int(self.sr * self.duration)
        self.n_mels = 128
        
        print(f"✓ Model loaded on {self.device}")
        print(f"✓ Model type: {model_type}")
    
    def preprocess_audio(self, audio_path):
        """Preprocess audio file for model input"""
        # Load audio
        audio, _ = librosa.load(audio_path, sr=self.sr, duration=self.duration)
        
        # Pad or truncate
        if len(audio) < self.max_len:
            audio = np.pad(audio, (0, self.max_len - len(audio)))
        else:
            audio = audio[:self.max_len]
        
        # Compute mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sr,
            n_mels=self.n_mels,
            n_fft=2048,
            hop_length=512
        )
        
        # Convert to log scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Normalize
        mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)
        
        # Convert to tensor
        mel_spec_tensor = torch.FloatTensor(mel_spec_db).unsqueeze(0).unsqueeze(0)
        
        return mel_spec_tensor
    
    def predict(self, audio_path, return_probabilities=False):
        """
        Predict the cry type for an audio file
        
        Args:
            audio_path: Path to audio file
            return_probabilities: If True, return probabilities for all classes
        
        Returns:
            If return_probabilities=False: predicted label (string)
            If return_probabilities=True: (predicted_label, probabilities_dict)
        """
        # Preprocess
        input_tensor = self.preprocess_audio(audio_path)
        input_tensor = input_tensor.to(self.device)
        
        # Predict
        with torch.no_grad():
            output = self.model(input_tensor)
            probabilities = torch.softmax(output, dim=1)
            predicted_idx = output.argmax(dim=1).item()
        
        predicted_label = self.idx_to_label[predicted_idx]
        
        if return_probabilities:
            probs_dict = {
                self.idx_to_label[i]: probabilities[0][i].item() 
                for i in range(5)
            }
            return predicted_label, probs_dict
        
        return predicted_label
    
    def predict_batch(self, audio_paths):
        """Predict for multiple audio files"""
        results = []
        
        for audio_path in audio_paths:
            try:
                label, probs = self.predict(audio_path, return_probabilities=True)
                results.append({
                    'file': str(audio_path),
                    'prediction': label,
                    'probabilities': probs
                })
            except Exception as e:
                print(f"Error processing {audio_path}: {e}")
                results.append({
                    'file': str(audio_path),
                    'prediction': 'ERROR',
                    'probabilities': {}
                })
        
        return results


def main():
    parser = argparse.ArgumentParser(description='Baby Cry Classification Inference')
    parser.add_argument('--audio', type=str, required=True, 
                       help='Path to audio file or directory')
    parser.add_argument('--model', type=str, default='best_model.pth',
                       help='Path to model weights')
    parser.add_argument('--type', type=str, default='full', 
                       choices=['full', 'lightweight'],
                       help='Model type')
    args = parser.parse_args()
    
    # Create predictor
    predictor = BabyCryPredictor(args.model, model_type=args.type)
    
    audio_path = Path(args.audio)
    
    # Check if single file or directory
    if audio_path.is_file():
        # Single file prediction
        print("\n" + "="*60)
        print("PREDICTION")
        print("="*60)
        print(f"File: {audio_path}")
        
        label, probs = predictor.predict(audio_path, return_probabilities=True)
        
        print(f"\n✓ Predicted: {label.upper()}")
        print("\nProbabilities:")
        for cry_type, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
            bar = "█" * int(prob * 50)
            print(f"  {cry_type:15s}: {prob:6.2%} {bar}")
    
    elif audio_path.is_dir():
        # Batch prediction
        audio_files = []
        for ext in ['*.wav', '*.mp3', '*.ogg', '*.flac']:
            audio_files.extend(list(audio_path.glob(ext)))
        
        if not audio_files:
            print(f"No audio files found in {audio_path}")
            return
        
        print("\n" + "="*60)
        print(f"BATCH PREDICTION ({len(audio_files)} files)")
        print("="*60)
        
        results = predictor.predict_batch(audio_files)
        
        # Print results
        for result in results:
            print(f"\n{result['file']}")
            print(f"  → {result['prediction']}")
    
    else:
        print(f"Error: {audio_path} not found")


# Quick test function
def quick_test():
    """Quick test with a sample from the dataset"""
    print("="*60)
    print("QUICK TEST")
    print("="*60)
    
    # Check if model exists
    if not Path("best_model.pth").exists():
        print("Error: best_model.pth not found")
        print("Please train the model first using train_model.py")
        return
    
    # Find a test audio file
    test_dir = Path("baby_cry_datasets/processed")
    test_file = None
    
    for category in ['belly_pain', 'burping', 'discomfort', 'hungry', 'tired']:
        category_dir = test_dir / category
        if category_dir.exists():
            audio_files = list(category_dir.glob('*.wav')) + list(category_dir.glob('*.mp3'))
            if audio_files:
                test_file = audio_files[0]
                true_label = category
                break
    
    if test_file is None:
        print("Error: No test audio file found")
        return
    
    # Create predictor and predict
    predictor = BabyCryPredictor("best_model.pth", model_type='full')
    
    print(f"\nTest file: {test_file}")
    print(f"True label: {true_label}")
    
    label, probs = predictor.predict(test_file, return_probabilities=True)
    
    print(f"\nPredicted: {label}")
    print("\nProbabilities:")
    for cry_type, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
        bar = "█" * int(prob * 50)
        marker = " ✓" if cry_type == true_label else ""
        print(f"  {cry_type:15s}: {prob:6.2%} {bar}{marker}")
    
    if label == true_label:
        print("\n✓ Correct prediction!")
    else:
        print(f"\n✗ Incorrect (expected {true_label})")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) == 1:
        # No arguments - run quick test
        quick_test()
    else:
        # Run with command line arguments
        main()