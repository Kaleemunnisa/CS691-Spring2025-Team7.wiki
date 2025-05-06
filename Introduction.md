
# Mental Health Support Network

## Overview  
This project provides **real-time, accessible, and empathetic mental health support** using AI moderation and peer volunteers. 

## Key Features  
- **Live Chat & Calls**: Real-time text, voice, and video support.  
- **AI Moderation**: Automatic detection of crisis situations.  
- **Community Support**: Anonymous group discussions.  

# Mental Health Analysis Using Ensemble of BiLSTM and GPT-2 Models

## Project Overview

This project implements mental health analysis using an ensemble approach combining BiLSTM and GPT-2 models. Our team has fine-tuned both models on a custom mental health dataset to classify text into mental health categories. The ensemble approach aims to leverage the strengths of both traditional recurrent neural networks and transformer-based models.

## Dataset

We used a custom mental health dataset with texts categorized into classes (LABEL_0, LABEL_1, LABEL_2). The dataset contains approximately 823 examples split into training (80%) and validation (20%) sets.

## Models Implementation

### 1. BiLSTM Model

We implemented a bidirectional LSTM model with the following architecture:
- Embedding layer with dimension 128
- 2-layer BiLSTM with hidden dimension 256
- Dropout regularization (0.3)
- Linear classification layer

The BiLSTM model provides strong sequence modeling capabilities and is particularly efficient with limited data. Our implementation includes:
- Custom vocabulary building with frequency-based filtering
- Proper padding and packing of sequences
- Dynamic batch processing with variable length handling

### 2. GPT-2 Model

We fine-tuned the GPT-2 (125M) model using the Hugging Face Transformers library with:
- Sequence classification head on top of the base model
- Proper tokenization with maximum sequence length of 128
- AdamW optimizer with learning rate 2e-5
- Batch size of 8 over 4 epochs

GPT-2 leverages transformer architecture with self-attention mechanisms, which is particularly effective for capturing long-range dependencies in text.

## Performance

### BiLSTM Performance:
- Best validation accuracy: 89.1%
- Strong performance on majority class (LABEL_0): 94% F1-score
- Moderate performance on LABEL_1: 58% F1-score
- Challenges with LABEL_2 (minority class)

### GPT-2 Performance:
- Best validation accuracy: 88.5%
- Strong performance on majority class (LABEL_0): 94% F1-score
- Better performance on LABEL_1: 64% F1-score
- Challenges with LABEL_2 (minority class)

## Ensemble Approach (Planned)

Our team is currently working on implementing an ensemble method that combines predictions from both models. The ensemble will aim to leverage:
- BiLSTM's efficiency with sequential patterns
- GPT-2's strength in capturing semantic context
- Voting or weighted averaging of predictions

The ensemble implementation will include:
1. Independent predictions from both models
2. Confidence score normalization
3. Weighted combination strategy based on model strengths
4. Final prediction based on the combined scores

We anticipate this ensemble approach will improve performance particularly on the challenging minority class (LABEL_2) and provide more robust predictions overall.

## Technical Implementation

Our codebase is structured into separate modules:
1. Data preprocessing and dataset creation
2. Model definition and training loops
3. Evaluation metrics and visualization
4. Inference pipeline for production use

Both models are implemented with PyTorch, with the BiLSTM being a custom implementation and GPT-2 leveraging the Transformers library.

## Future Improvements

Our team has identified several areas for improvement:
1. Data augmentation techniques to address class imbalance
2. Hyperparameter optimization for both individual models
3. Exploration of different ensemble strategies
4. Improved tokenization and preprocessing
5. Distillation techniques to reduce ensemble deployment size

## Usage

The models can be used for inference as shown in these examples:

For BiLSTM:
```python
def predict(text):
    ids = [VOCAB[t] for t in tokenize(text)[:MAX_LEN]] or [VOCAB["<unk>"]]
    tensor = torch.tensor(ids, device=DEVICE).unsqueeze(0)
    length = torch.tensor([len(ids)], device=DEVICE)
    with torch.no_grad():
        logits = model(tensor, length)
    idx = logits.argmax(1).item()
    conf = torch.softmax(logits, 1).max().item()
    return train_ds.id2label[idx], conf
```

For GPT-2:
```python
clf = pipeline("mental-health-analysis", model=output_dir, tokenizer=output_dir)
result = clf("I've been feeling extremely anxious lately.")
```

Our planned ensemble will provide a unified interface combining both approaches for optimal performance.

## Conclusion

Our mental health analysis approach demonstrates how combining traditional RNN architectures with modern transformer models can yield robust performance. The BiLSTM provides efficiency and strong sequence modeling, while GPT-2 contributes contextual understanding. The planned ensemble will further improve accuracy and reliability, particularly for challenging examples and minority classes.

## Tech Stack  
- **Frontend**: React.js (Web), React Native (Mobile).  
- **Backend**: Firebase (Auth & Database), Node.js, Socket.IO.  
- **Real-Time Communication**: WebRTC & Socket.IO.  
- **AI Moderation**: OpenAI, TensorFlow, or spaCy.  
  

## Deployment
- **Frontend**: Hosted on **Vercel**.  
- **Backend**: Firebase Functions.  
- **CI/CD**: GitHub Actions for automatic deployments.  
