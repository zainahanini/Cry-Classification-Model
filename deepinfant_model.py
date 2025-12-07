"""
DeepInfant: CNN-LSTM Hybrid Model for Baby Cry Classification
Based on the DeepInfant architecture that achieves 89% accuracy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class DeepInfantModel(nn.Module):
    """
    Hybrid CNN-LSTM architecture for baby cry classification
    
    Architecture:
    1. Convolutional layers for feature extraction from spectrograms
    2. LSTM layers for temporal modeling
    3. Fully connected layers for classification
    """
    
    def __init__(self, input_shape=(128, 128), num_classes=5, dropout=0.3):
        """
        Args:
            input_shape: Shape of input spectrogram (height, width)
            num_classes: Number of output classes (5 for baby cry types)
            dropout: Dropout rate for regularization
        """
        super(DeepInfantModel, self).__init__()
        
        self.input_shape = input_shape
        self.num_classes = num_classes
        
        # CNN Feature Extractor
        # Conv Block 1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout2d(dropout)
        
        # Conv Block 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout2 = nn.Dropout2d(dropout)
        
        # Conv Block 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.dropout3 = nn.Dropout2d(dropout)
        
        # Conv Block 4
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2, 2)
        self.dropout4 = nn.Dropout2d(dropout)
        
        # Calculate size after convolutions
        conv_output_height = input_shape[0] // 16  # 4 pooling layers
        conv_output_width = input_shape[1] // 16
        
        # LSTM for temporal modeling
        self.lstm_input_size = 256 * conv_output_width
        self.lstm_hidden_size = 128
        self.lstm_layers = 2
        
        self.lstm = nn.LSTM(
            input_size=self.lstm_input_size,
            hidden_size=self.lstm_hidden_size,
            num_layers=self.lstm_layers,
            batch_first=True,
            dropout=dropout if self.lstm_layers > 1 else 0,
            bidirectional=True
        )
        
        # Fully Connected Layers
        self.fc1 = nn.Linear(self.lstm_hidden_size * 2, 128)  # *2 for bidirectional
        self.bn_fc1 = nn.BatchNorm1d(128)
        self.dropout_fc1 = nn.Dropout(dropout)
        
        self.fc2 = nn.Linear(128, 64)
        self.bn_fc2 = nn.BatchNorm1d(64)
        self.dropout_fc2 = nn.Dropout(dropout)
        
        self.fc3 = nn.Linear(64, num_classes)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch, 1, height, width)
        
        Returns:
            Output tensor of shape (batch, num_classes)
        """
        batch_size = x.size(0)
        
        # CNN Feature Extraction
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        x = self.dropout1(x)
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        x = self.dropout2(x)
        
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        x = self.dropout3(x)
        
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool4(x)
        x = self.dropout4(x)
        
        # Reshape for LSTM: (batch, channels, height, width) -> (batch, height, channels*width)
        # This treats each time step as a row of the spectrogram
        x = x.permute(0, 2, 1, 3)  # (batch, height, channels, width)
        x = x.reshape(batch_size, x.size(1), -1)  # (batch, height, channels*width)
        
        # LSTM
        x, _ = self.lstm(x)
        
        # Take the last output from LSTM
        x = x[:, -1, :]
        
        # Fully Connected Layers
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout_fc1(x)
        
        x = F.relu(self.bn_fc2(self.fc2(x)))
        x = self.dropout_fc2(x)
        
        x = self.fc3(x)
        
        return x


class LightweightDeepInfant(nn.Module):
    """
    Lightweight version of DeepInfant for Raspberry Pi deployment
    Reduced parameters while maintaining good accuracy
    """
    
    def __init__(self, input_shape=(128, 128), num_classes=5, dropout=0.3):
        super(LightweightDeepInfant, self).__init__()
        
        self.input_shape = input_shape
        self.num_classes = num_classes
        
        # Lightweight CNN
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        # Calculate size after convolutions
        conv_output_height = input_shape[0] // 8
        conv_output_width = input_shape[1] // 8
        
        # Smaller LSTM
        self.lstm_input_size = 64 * conv_output_width
        self.lstm_hidden_size = 64
        
        self.lstm = nn.LSTM(
            input_size=self.lstm_input_size,
            hidden_size=self.lstm_hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False
        )
        
        # Fully Connected
        self.fc1 = nn.Linear(self.lstm_hidden_size, 32)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, num_classes)
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # CNN
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        
        # Reshape for LSTM
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(batch_size, x.size(1), -1)
        
        # LSTM
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        
        # FC
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


def count_parameters(model):
    """Count trainable parameters in the model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_model():
    """Test the model with dummy data"""
    print("="*60)
    print("TESTING DEEPINFANT MODEL")
    print("="*60)
    
    # Test full model
    model = DeepInfantModel(input_shape=(128, 128), num_classes=5)
    dummy_input = torch.randn(4, 1, 128, 128)  # Batch of 4
    output = model(dummy_input)
    
    print(f"\nFull DeepInfant Model:")
    print(f"  Input shape: {dummy_input.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Parameters: {count_parameters(model):,}")
    
    # Test lightweight model
    lightweight_model = LightweightDeepInfant(input_shape=(128, 128), num_classes=5)
    output_light = lightweight_model(dummy_input)
    
    print(f"\nLightweight Model (for Raspberry Pi):")
    print(f"  Input shape: {dummy_input.shape}")
    print(f"  Output shape: {output_light.shape}")
    print(f"  Parameters: {count_parameters(lightweight_model):,}")
    
    reduction = (1 - count_parameters(lightweight_model) / count_parameters(model)) * 100
    print(f"  Size reduction: {reduction:.1f}%")
    
    print("\n✓ Model test successful!")


if __name__ == "__main__":
    test_model()