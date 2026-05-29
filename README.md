# Text Classification on AG News Dataset — Comparison of Sequential Models

**Author:** Igor Wadas

This notebook implements and compares multiple deep learning architectures for text classification on the **AG News** dataset. The goal is to evaluate different text encoding methods and sequence models in terms of accuracy, F1-score, and training efficiency.

## Dataset

**AG News** is a popular benchmark for text classification containing news article headlines and descriptions divided into **4 categories**:

| Class | Category   |
|-------|------------|
| 0     | World      |
| 1     | Sports     |
| 2     | Business   |
| 3     | Sci/Tech   |

A subset of **10,000** training, **1,500** validation, and **2,000** test samples is used.

## Models Compared

| Model                         | Encoding         | Test Accuracy | Test F1 | Training Time |
|-------------------------------|------------------|---------------|---------|---------------|
| SimpleRNN                     | One-Hot          | 0.2605        | 0.1034  | 6.4s          |
| LSTM                          | Word Embeddings  | 0.6870        | 0.6920  | 13.3s         |
| GRU                           | Word Embeddings  | 0.7955        | 0.7972  | 5.3s          |
| Conv1D TextCNN                | Word Embeddings  | 0.8290        | 0.8300  | 6.7s          |
| **DistilBERT** (Transformer)  | BERT WordPiece   | **0.9070**    | **0.9079** | 292.2s     |

## Key Findings

1. **One-Hot vs Word Embeddings**: Word Embeddings significantly outperform One-Hot encoding (+42.7 pp accuracy) while being 312× more memory-efficient.
2. **RNN Variants**: GRU outperforms LSTM with fewer parameters and faster training on this dataset.
3. **Conv1D TextCNN**: Surprisingly competitive — nearly matches best recurrent models while being highly parallelizable.
4. **DistilBERT**: Achieves the highest accuracy (90.7%) thanks to pre-training and self-attention, but at a much higher computational cost.

## Practical Recommendations

- **Limited compute budget** → TextCNN or GRU
- **Quality priority** → DistilBERT / BERT
- **Interpretability / simplicity** → Bidirectional LSTM
- **Baseline only** → One-Hot encoding (avoid in production)

## Requirements

- Python 3.10+
- PyTorch
- Transformers (HuggingFace)
- Datasets (HuggingFace)
- scikit-learn, matplotlib, seaborn
- CUDA (recommended for BERT fine-tuning)
