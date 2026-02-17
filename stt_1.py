# -------------------------------
# PyTorch LSTM for Mini Speech Commands (Digits) using librosa
# -------------------------------

import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import librosa
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader

# -------------------------------
# 1. Load Dataset
# -------------------------------
data_path = "/home/msci2304/Downloads/free-spoken-digit-dataset-master/recordings"
rows = []

for file in os.listdir(data_path):
    if file.endswith(".wav"):
        label = file[0]  # first character is digit
        rows.append([os.path.join(data_path, file), label])

df = pd.DataFrame(rows, columns=["path", "label"])
print("Total samples:", len(df))
print(df['label'].value_counts())

# -------------------------------
# 2. Encode Labels
# -------------------------------
le = LabelEncoder()
y = torch.tensor(le.fit_transform(df["label"]))  # integer labels
num_classes = len(le.classes_)

# -------------------------------
# 3. Train/Test Split
# -------------------------------
train_df, test_df, y_train, y_test = train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)

# -------------------------------
# 4. Feature Extraction: MFCC with librosa
# -------------------------------
def extract_mfcc(path, n_mfcc=13, max_len=32):
    waveform, sr = librosa.load(path, sr=16000)  # load as mono
    waveform = waveform / (np.max(np.abs(waveform)) + 1e-6)  # normalize
    
    mfcc = librosa.feature.mfcc(y=waveform, sr=sr, n_mfcc=n_mfcc)
    mfcc = mfcc.T  # shape: (time, n_mfcc)
    
    # pad or truncate
    if mfcc.shape[0] < max_len:
        pad = max_len - mfcc.shape[0]
        mfcc = np.pad(mfcc, ((0,pad),(0,0)), mode='constant')
    else:
        mfcc = mfcc[:max_len, :]
    
    mfcc = torch.tensor(mfcc, dtype=torch.float)
    # normalize per sample
    mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-6)
    
    return mfcc

# Prepare features
X_train = torch.stack([extract_mfcc(p) for p in train_df['path']])
X_test = torch.stack([extract_mfcc(p) for p in test_df['path']])
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

# -------------------------------
# 5. Weighted Loss for Class Imbalance
# -------------------------------
classes = np.unique(y_train.numpy())
weights = compute_class_weight('balanced', classes=classes, y=y_train.numpy())
class_weights = torch.tensor(weights, dtype=torch.float)
criterion = nn.CrossEntropyLoss(weight=class_weights)

# -------------------------------
# 6. LSTM Model
# -------------------------------
class LSTMClassifier(nn.Module):
    def __init__(self, input_dim=13, hidden_dim=128, output_dim=num_classes):
        super(LSTMClassifier, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc1 = nn.Linear(hidden_dim, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, output_dim)
    
    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # last time step
        out = self.relu(self.fc1(out))
        out = self.fc2(out)
        return out

model = LSTMClassifier()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# -------------------------------
# 7. DataLoader for Mini-batch Training
# -------------------------------
train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

# -------------------------------
# 8. Training Loop
# -------------------------------
epochs = 30

for epoch in range(epochs):
    model.train()
    epoch_loss = 0
    correct = 0
    total = 0
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == y_batch).sum().item()
        total += y_batch.size(0)
    print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}, Train Acc: {correct/total*100:.2f}%")

# -------------------------------
# 9. Test Accuracy
# -------------------------------
model.eval()
with torch.no_grad():
    outputs_test = model(X_test)
    preds_test = torch.argmax(outputs_test, dim=1)
    test_acc = (preds_test == y_test).float().mean()
print(f"Test Accuracy: {test_acc*100:.2f}%")

# -------------------------------
# 10. Predicted Distribution
# -------------------------------
unique, counts = np.unique(preds_test.numpy(), return_counts=True)
print("Predicted class distribution:", dict(zip(unique, counts)))

