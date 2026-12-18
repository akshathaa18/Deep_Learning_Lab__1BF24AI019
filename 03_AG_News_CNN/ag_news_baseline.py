# Minimal AG News CNN baseline using Hugging Face Datasets.
# Install: pip install datasets torch
import re
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from collections import Counter

MAX_VOCAB = 20000
MAX_LEN = 80
BATCH_SIZE = 64
EPOCHS = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

raw = load_dataset("ag_news")
def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

counter = Counter()
for row in raw["train"]:
    counter.update(tokenize(row["text"]))
vocab = {"<pad>": 0, "<unk>": 1}
for word, _ in counter.most_common(MAX_VOCAB - 2):
    vocab[word] = len(vocab)

def encode(text):
    ids = [vocab.get(w, 1) for w in tokenize(text)][:MAX_LEN]
    return ids + [0] * (MAX_LEN - len(ids))

class NewsDataset(Dataset):
    def __init__(self, split):
        self.rows = raw[split]
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        row = self.rows[i]
        return torch.tensor(encode(row["text"])), torch.tensor(row["label"])

train_dl = DataLoader(NewsDataset("train"), batch_size=BATCH_SIZE, shuffle=True)
test_dl = DataLoader(NewsDataset("test"), batch_size=BATCH_SIZE)

class TextCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(vocab), 100, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(100, 100, k) for k in (3, 4, 5)])
        self.fc = nn.Linear(300, 4)
    def forward(self, x):
        x = self.embedding(x).transpose(1, 2)
        pooled = [torch.relu(conv(x)).amax(dim=2) for conv in self.convs]
        return self.fc(torch.cat(pooled, dim=1))

model = TextCNN().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

for epoch in range(EPOCHS):
    model.train()
    for x, y in train_dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
    print(f"Completed epoch {epoch+1}")

model.eval()
correct = total = 0
with torch.no_grad():
    for x, y in test_dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.size(0)
print(f"Test accuracy: {100*correct/total:.2f}%")
