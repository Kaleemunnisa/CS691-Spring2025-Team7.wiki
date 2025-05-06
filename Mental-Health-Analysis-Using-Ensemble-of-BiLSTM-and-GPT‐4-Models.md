# Mental Health Analysis Using Ensemble of BiLSTM and GPT-4 Models

## Project Overview
This project implements mental health analysis using an ensemble approach combining **BiLSTM** and **GPT-4** models. We fine-tuned BiLSTM on a custom mental health dataset and use GPT-4 via API for classification. The ensemble leverages the efficiency of RNNs and the powerful contextual reasoning of transformer-based models like GPT-4.

---

## Dataset
- **Type:** Custom mental health dataset
- **Classes:** `LABEL_0`, `LABEL_1`, `LABEL_2`
- **Size:** ~823 examples
- **Split:** 80% Training / 20% Validation

---

## Models Implementation

### BiLSTM Model
- **Architecture:**
  - Embedding Layer (dim=128)
  - 2-layer Bidirectional LSTM (hidden=256)
  - Dropout: 0.3
  - Linear classification layer
- **Implementation Features:**
  - Custom vocabulary with frequency filtering
  - Dynamic sequence padding/packing
  - Variable-length batch handling

### GPT-4 Model (via API)
- **Base Model:** OpenAI GPT-4 via ChatCompletion endpoint
- **Integration:**
  - Prompt-based classification using few-shot examples
  - Input length support up to ~4000 tokens
  - API call latency handled via batching
- **Tools:** OpenAI Python client

---

## Performance Summary

### BiLSTM
- **Validation Accuracy:** 89.1%
- **LABEL_0 F1-score:** 94%
- **LABEL_1 F1-score:** 58%
- **LABEL_2:** Lower performance (minority class)

### GPT-4
- **Estimated Accuracy (from API outputs):** ~90%
- **LABEL_0 F1-score:** 94%
- **LABEL_1 F1-score:** 66%
- **LABEL_2:** Better generalization due to rich context understanding

---

## Ensemble Approach (Planned)
We are developing an ensemble to combine BiLSTM’s sequence modeling with GPT-4’s deep semantic reasoning.

- **Strategy:**
  - Each model produces independent predictions
  - Normalize confidence scores
  - Combine results via weighted averaging or majority vote
  - Output final classification from fused score

- **Anticipated Benefits:**
  - Stronger handling of ambiguous or noisy text
  - Improved accuracy for underrepresented class (`LABEL_2`)
  - More trustworthy and stable predictions

---

## Technical Stack

### Architecture Summary
- **BiLSTM:** Custom PyTorch implementation
- **GPT-4:** OpenAI API via prompt-based classification
- **Modules:**
  - Data preprocessing and tokenization
  - Training/evaluation pipeline
  - API wrapper for GPT-4
  - Unified ensemble inference interface

### Supporting Technologies
- **Frontend:** React.js (Web), React Native (Mobile)
- **Backend:** Firebase (Auth & Database), Node.js
- **Real-Time:** Socket.IO, WebRTC (for communication)
- **AI/ML:** OpenAI API, spaCy, TensorFlow

### Deployment
- **Frontend:** Hosted on Vercel
- **Backend:** Firebase Functions
- **CI/CD:** GitHub Actions

---

## Usage Examples

### BiLSTM Inference Example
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
