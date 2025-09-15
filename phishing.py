import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW  # <-- Use this instead


df = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset.csv")
print("Initial columns:", df.columns)

df = df.rename(columns={df.columns[0]: 'URL', df.columns[1]: 'Label'})
df = df[['URL', 'Label']].dropna()

label_encoder = LabelEncoder()
df['Label'] = label_encoder.fit_transform(df['Label'])

X_train, X_test, y_train, y_test = train_test_split(
    df['URL'], df['Label'], test_size=0.2, random_state=42
)

#Tokenizer and model
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForSequenceClassification.from_pretrained(
    'bert-base-uncased', num_labels=2
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

#Dataset class
class URLDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


train_encodings = tokenizer(X_train.tolist(), truncation=True, padding=True, max_length=64)
train_data = URLDataset(train_encodings, y_train.tolist())
test_data = URLDataset(X_test.tolist(), y_test.tolist())

train_loader = DataLoader(train_data, batch_size=4, shuffle=True)
test_loader = DataLoader(test_data, batch_size=4)
#Optimizer
optimizer = AdamW(model.parameters(), lr=3e-5)

#Training loop
model.train()
for epoch in range(3):
    total_loss = 0
    for batch in train_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(batch)
        loss = outputs.loss
        total_loss += loss.item()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    print(f"Epoch {epoch+1} | Loss: {total_loss:.4f}")

#Evaluation
model.eval()
all_preds, all_labels = [], []

with torch.no_grad():
    for batch in test_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(batch)
        preds = torch.argmax(outputs.logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch['labels'].cpu().numpy())

print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=label_encoder.classes))

#Predict on new URLs
def predict_urls(url_list):
    model.eval()
    encodings = tokenizer(url_list, return_tensors='pt', padding=True, truncation=True, max_length=64)
    encodings = {k: v.to(device) for k, v in encodings.items()}
    with torch.no_grad():
        outputs = model(**encodings)
        predictions = torch.argmax(outputs.logits, dim=1)
    return [label_encoder.classes[pred] for pred in predictions.cpu().numpy()]

#Example prediction
new_urls = [
    "http://secure-health-update.com/login",
    "https://telemedicine.org/portal",
    "http://fake-healthcare-alert.net/login"
]

predictions = predict_urls(new_urls)
for url, label in zip(new_urls, predictions):
    print(f"{url} ➜ {label}")
