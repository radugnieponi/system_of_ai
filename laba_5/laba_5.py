# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import time

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

from datasets import load_dataset
from sklearn.metrics import confusion_matrix, classification_report

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используемое устройство: {device}")

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("pastel")

# =========================================================
# ШАГ 1. Данные
# =========================================================

print("Загрузка датасета IMDb...")

MODEL_NAME_BASE = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME_BASE)

MAX_LENGTH = 128

# берем маленький датасет чтобы код запускался быстрее
train_raw = load_dataset("imdb", split="train[:3000]")
test_raw = load_dataset("imdb", split="test[:1000]")


class TransformerSeqDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=128):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # превращаем текст в токены
        encoding = self.tokenizer(
            item["text"],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(item["label"], dtype=torch.long)
        }


def collate_fn(batch):
    input_ids = [item["input_ids"] for item in batch]
    attention_masks = [item["attention_mask"] for item in batch]
    labels = torch.stack([item["labels"] for item in batch])

    padded = tokenizer.pad(
        {
            "input_ids": input_ids,
            "attention_mask": attention_masks
        },
        padding=True,
        return_tensors="pt"
    )

    return {
        "input_ids": padded["input_ids"],
        "attention_mask": padded["attention_mask"],
        "labels": labels
    }


train_dataset = TransformerSeqDataset(train_raw, tokenizer, MAX_LENGTH)
test_dataset = TransformerSeqDataset(test_raw, tokenizer, MAX_LENGTH)

BATCH_SIZE = 16

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn
)

# =========================================================
# ШАГ 2. Модели
# =========================================================

def load_transformer_model(model_name, freeze_backbone=False):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2
    )

    if freeze_backbone:
        for name, param in model.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False

    return model


MODELS_CONFIG = {
    "DistilBERT_Frozen": {
        "name": "distilbert-base-uncased",
        "freeze": True,
        "lr": 5e-4
    },

    "BERT_Full": {
        "name": "bert-base-uncased",
        "freeze": False,
        "lr": 2e-5
    }
}

# =========================================================
# ШАГ 3. Обучение
# =========================================================

def train_epoch(model, loader, optimizer, scheduler, criterion):
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids,
            attention_mask=attention_mask
        )

        loss = criterion(outputs.logits, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

        _, predicted = outputs.logits.max(1)

        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return total_loss / len(loader), 100 * correct / total


def evaluate(model, loader, criterion):
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []
    all_lengths = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids,
                attention_mask=attention_mask
            )

            loss = criterion(outputs.logits, labels)

            total_loss += loss.item()

            _, predicted = outputs.logits.max(1)

            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_lengths.extend(attention_mask.sum(1).cpu().numpy())

    return (
        total_loss / len(loader),
        100 * correct / total,
        all_preds,
        all_labels,
        all_lengths
    )

# =========================================================
# ШАГ 4. Эксперимент
# =========================================================

EPOCHS = 2
criterion = nn.CrossEntropyLoss()

results_summary = []

best_model = None
best_acc = 0

for model_name, cfg in MODELS_CONFIG.items():
    print(f"\nОбучение: {model_name}")

    model = load_transformer_model(
        cfg["name"],
        cfg["freeze"]
    ).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg["lr"]
    )

    total_steps = len(train_loader) * EPOCHS
    warmup_steps = total_steps // 10

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    train_losses = []
    test_accs = []

    start_time = time.time()

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            criterion
        )

        test_loss, test_acc, _, _, _ = evaluate(
            model,
            test_loader,
            criterion
        )

        train_losses.append(train_loss)
        test_accs.append(test_acc)

        print(
            f"Epoch {epoch+1}: "
            f"Train Loss={train_loss:.4f} "
            f"Test Acc={test_acc:.2f}%"
        )

    training_time = time.time() - start_time

    if test_accs[-1] > best_acc:
        best_acc = test_accs[-1]
        best_model = model

    results_summary.append({
        "Model": model_name,
        "Final Accuracy": test_accs[-1],
        "Train Time": round(training_time, 2)
    })

    plt.figure(figsize=(6,4))
    plt.plot(train_losses, label="Train Loss")
    plt.title(model_name)
    plt.legend()
    plt.show()

# =========================================================
# ШАГ 5. Сравнение моделей
# =========================================================

df = pd.DataFrame(results_summary)

print("\nТаблица результатов:")
print(df)

plt.figure(figsize=(8,5))
plt.bar(df["Model"], df["Final Accuracy"])
plt.title("Сравнение accuracy")
plt.ylabel("Accuracy (%)")
plt.show()

# =========================================================
# ШАГ 6. Attention
# =========================================================

print("\nПолучение attention map...")

sample = test_raw[0]

tokens = tokenizer(
    sample["text"],
    return_tensors="pt",
    truncation=True,
    max_length=MAX_LENGTH
)

input_ids = tokens["input_ids"].to(device)
attention_mask = tokens["attention_mask"].to(device)

with torch.no_grad():
    outputs = best_model(
        input_ids,
        attention_mask=attention_mask,
        output_attentions=True
    )

# attention есть не у всех моделей одинаково
if outputs.attentions is not None:
    last_attention = outputs.attentions[-1][0].cpu().numpy()

    avg_attention = np.mean(last_attention, axis=0)

    real_len = attention_mask[0].sum().item()

    avg_attention = avg_attention[:real_len, :real_len]

    tokens_decoded = tokenizer.convert_ids_to_tokens(
        input_ids[0]
    )[:real_len]

    plt.figure(figsize=(8,6))
    sns.heatmap(
        avg_attention,
        xticklabels=tokens_decoded,
        yticklabels=tokens_decoded
    )
    plt.title("Attention map")
    plt.show()

# =========================================================
# ШАГ 7. Анализ ошибок
# =========================================================

_, _, preds, labels, lengths = evaluate(
    best_model,
    test_loader,
    criterion
)

cm = confusion_matrix(labels, preds)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)
plt.title("Confusion Matrix")
plt.show()

print("\nClassification Report:")

print(
    classification_report(
        labels,
        preds,
        labels=[0,1],
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)

# =========================================================
# Зависимость accuracy от длины текста
# =========================================================

lengths = np.array(lengths)
preds = np.array(preds)
labels = np.array(labels)

bins = [0, 20, 40, 60, 80, 100, 128]
accs = []

for i in range(len(bins)-1):
    mask = (lengths > bins[i]) & (lengths <= bins[i+1])

    if mask.sum() > 0:
        acc = np.mean(preds[mask] == labels[mask]) * 100
    else:
        acc = 0

    accs.append(acc)

plt.figure(figsize=(8,5))
plt.plot(accs, marker="o")
plt.title("Accuracy vs длина текста")
plt.xlabel("Бины длины")
plt.ylabel("Accuracy (%)")
plt.show()

print("\nЛабораторная работа завершена")