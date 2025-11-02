# Transformer Implementation: Attention is All You Need

This repository contains a PyTorch implementation of the Transformer model as described in the paper ["Attention is All You Need"](https://arxiv.org/abs/1706.03762). The implementation focuses on neural machine translation between English and Italian using the opus_books dataset.

## Architecture

The implementation follows the original paper's architecture:

- Multi-head Self-Attention mechanism
- Positional Encoding
- Encoder-Decoder structure
- Layer Normalization
- Feed-Forward Networks
- Residual Connections

Key components:
- `model.py`: Contains the complete Transformer architecture implementation
- `dataset.py`: Implements data loading and preprocessing
- `train.py`: Training loop and validation
- `config.py`: Configuration settings
- `inference.ipynb`: Notebook for model inference
- `attention_visual.ipynb`: Notebook for visualizing attention patterns

## Model Configuration

Default hyperparameters (configurable in `config.py`):
```python
{
    "batch_size": 8,
    "num_epochs": 20,
    "lr": 1e-4,
    "seq_len": 350,
    "d_model": 512,
    "lang_src": "en",
    "lang_tgt": "it"
}
```

## Features

- **Tokenization**: Uses WordLevel tokenizer with special tokens ([PAD], [SOS], [EOS], [UNK])
- **Training Visualization**: TensorBoard integration for monitoring training progress
- **Metrics**: Implements BLEU score, Character Error Rate (CER), and Word Error Rate (WER)
- **Checkpoint Management**: Automatic model checkpointing and ability to resume training
- **GPU Support**: Automatically utilizes available CUDA devices

## Getting Started

### Prerequisites
- Python 3.x
- PyTorch
- Hugging Face Datasets and Tokenizers
- TorchMetrics
- TensorBoard

### Training

```bash
python train.py
```

The training script will:
1. Load/create tokenizers for source and target languages
2. Initialize the Transformer model
3. Train using the opus_books dataset
4. Save model checkpoints periodically
5. Log metrics to TensorBoard

### Inference

Use `inference.ipynb` to:
- Load trained model weights
- Translate text between English and Italian
- Evaluate model performance

### Attention Visualization

Use `attention_visual.ipynb` to:
- Visualize attention patterns
- Analyze model behavior
- Debug attention mechanisms

## Model Training

The model is trained using:
- Cross-Entropy Loss with label smoothing (0.1)
- Adam optimizer
- Learning rate: 1e-4
- Batch size: 8
- Maximum sequence length: 350
- Dimension of model: 512

