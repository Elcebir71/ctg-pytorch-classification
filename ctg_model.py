import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

# 1. Data
cardiotocography = fetch_ucirepo(id=193)
X = cardiotocography.data.features
y = cardiotocography.data.targets['NSP']

# Suspicious (2) olanları ele -- sadece Normal(1) ve Pathological(3)
mask = y != 2
X = X[mask].values
y = y[mask].values
y = (y == 3).astype(int)  # 0=Normal, 1=Pathological

print(f"Dataset boyutu: {X.shape}")
print(f"Normal: {(y == 0).sum()}, Pathological: {(y == 1).sum()}")

# 2. Split & Scale
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 3. Tensor
X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)


# 4. Model
class CTGNet(nn.Module):
    def __init__(self):
        super(CTGNet, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(21, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.network(x)


model = CTGNet()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 5. Train
print("\nEğitim başlıyor...")
for epoch in range(200):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}/100 - Loss: {loss.item():.4f}")

# 6. Test
model.eval()
with torch.no_grad():
    predictions = model(X_test)
    predicted = torch.argmax(predictions, dim=1)
    acc = accuracy_score(y_test.numpy(), predicted.numpy())
    print(f"\n=== SONUÇ ===")
    print(f"Accuracy: {acc * 100:.2f}%")
    print(classification_report(y_test.numpy(), predicted.numpy(),
                                target_names=['Normal', 'Pathological']))