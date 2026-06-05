from ucimlrepo import fetch_ucirepo
import pandas as pd

# Dataset indir
cardiotocography = fetch_ucirepo(id=193)

X = cardiotocography.data.features
y = cardiotocography.data.targets

print("=== DATASET BILGISI ===")
print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"\nFeature kolonları:\n{X.columns.tolist()}")
print(f"\nTarget kolonları:\n{y.columns.tolist()}")
print(f"\nClass dağılımı:\n{y.value_counts()}")
print(f"\nİlk 5 satır:\n{X.head()}")