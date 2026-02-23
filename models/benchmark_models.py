"""
Benchmark Model Architectures for IDS Comparison Study

All models share the same interface:
    __init__(input_dim, d_model=128, n_layers=2)
    forward(x) -> logits  # x: (batch, seq_len, features), logits: (batch, 1)

Models:
    1. MambaClassifier   - State Space Model (from tabular_models.py)
    2. LSTMClassifier    - Long Short-Term Memory (from tabular_models.py)
    3. GRUClassifier     - Gated Recurrent Unit
    4. CNNLSTMClassifier - 1D-CNN + LSTM Hybrid
"""

import torch
import torch.nn as nn

from models.tabular_models import MambaClassifier, LSTMClassifier


# ============================================================
# GRU Classifier
# ============================================================
class GRUClassifier(nn.Module):
    def __init__(self, input_dim, d_model=128, n_layers=2):
        super().__init__()
        self.embedding = nn.Linear(input_dim, d_model)
        # Use n_layers+1 to compensate for fewer params per layer vs Mamba
        self.gru = nn.GRU(d_model, d_model, num_layers=n_layers + 1, batch_first=True)
        # 2-layer MLP projection to reach parity (GRU has 3 gates vs LSTM's 4)
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
    
    def forward(self, x):
        x = self.embedding(x)
        out, _ = self.gru(x)
        out = self.proj(out)
        out = self.norm(out)
        return self.head(out[:, -1, :])


# ============================================================
# CNN-LSTM Classifier
# ============================================================
class CNNLSTMClassifier(nn.Module):
    """1D-CNN for local feature extraction -> LSTM for temporal modeling."""
    def __init__(self, input_dim, d_model=128, n_layers=2, kernel_size=3):
        super().__init__()
        # CNN feature extractor (3 conv layers for richer features)
        self.conv1 = nn.Conv1d(input_dim, d_model, kernel_size=kernel_size, padding=kernel_size // 2)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2)
        self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2)
        self.conv_norm = nn.BatchNorm1d(d_model)
        self.conv_act = nn.GELU()
        
        # LSTM sequence modeler
        self.lstm = nn.LSTM(d_model, d_model, num_layers=n_layers, batch_first=True)
        self.proj = nn.Linear(d_model, d_model)  # Projection for capacity parity
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
    
    def forward(self, x):
        # x: (batch, seq_len, features)
        # Conv1d expects (batch, channels, seq_len)
        x = x.transpose(1, 2)
        x = self.conv_act(self.conv1(x))
        x = self.conv_act(self.conv2(x))
        x = self.conv_act(self.conv_norm(self.conv3(x)))
        x = x.transpose(1, 2)  # Back to (batch, seq_len, d_model)
        
        # LSTM
        out, _ = self.lstm(x)
        out = self.proj(out)
        out = self.norm(out)
        return self.head(out[:, -1, :])


# ============================================================
# Model Registry
# ============================================================
MODEL_REGISTRY = {
    'Mamba': MambaClassifier,
    'LSTM': LSTMClassifier,
    'GRU': GRUClassifier,
    'CNN-LSTM': CNNLSTMClassifier,
}


def get_model(name, input_dim, d_model=128, n_layers=2):
    """
    Factory function to get a model by name.
    
    Args:
        name (str): Model name
        input_dim (int): Number of input features
        d_model (int): Hidden dimension
        n_layers (int): Number of layers
    
    Returns:
        nn.Module instance
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY.keys())}")
    
    return MODEL_REGISTRY[name](input_dim=input_dim, d_model=d_model, n_layers=n_layers)


def count_params(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def list_models():
    """List all available models."""
    return list(MODEL_REGISTRY.keys())
