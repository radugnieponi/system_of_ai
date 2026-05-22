# -*- coding: utf-8 -*-
"""
Практическое задание №5
Исследование и тонкая настройка предобученных Трансформеров (Transformers) на PyTorch

Цель задания:
1. Познакомиться с экосистемой Hugging Face `transformers` и интеграцией с PyTorch
2. Научиться использовать предобученные модели (BERT, DistilBERT, RoBERTa) для классификации текста
3. Освоить техники эффективной настройки: заморозка слоёв, warmup, gradient clipping, attention masks
4. Проанализировать влияние размера модели, стратегии обучения и длины последовательности на метрики
5. Научиться извлекать и визуализировать карты внимания (attention weights) для интерпретируемости

Инструменты: torch, transformers, datasets, matplotlib, pandas, numpy, scikit-learn
Установка зависимостей: pip install torch transformers datasets scikit-learn matplotlib pandas numpy
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import time
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from datasets import load_dataset
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# Проверка доступности GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используемое устройство: {device}")

# Установка стиля визуализации
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("pastel")

# ============================================================================
# ШАГ 1: Загрузка данных и токенизация с помощью Hugging Face Tokenizer
# ============================================================================

print("Загрузка датасета IMDb и подготовка токенизатора...")

# Загружаем предобученный токенизатор (по умолчанию используем DistilBERT для скорости)
MODEL_NAME_BASE = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME_BASE)
MAX_LENGTH = 128  # Трансформеры имеют ограничение на длину, обычно 128-512

# Загрузка подмножества данных для ускорения обучения
raw_data = load_dataset("imdb", split="train[:6000]+test[:1000]")
train_raw = raw_data.select(range(5000))
test_raw = raw_data.select(range(5000, 6000))

# Custom Dataset для трансформеров
class TransformerSeqDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=128):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        # ЗАДАНИЕ 1.1: Используйте tokenizer.__call__() для преобразования текста в
        # input_ids и attention_mask. Установите truncation=True и max_length.
        # Возвращайте словарь: {"input_ids": ..., "attention_mask": ..., "labels": ...}
        # ВАШ КОД ЗДЕСЬ
        encoding = self.tokenizer(
            item['text'],
            truncation=True,
            max_length=self.max_len,
            padding='max_length',  # Для простоты в __getitem__, в collate_fn лучше динамический
            return_tensors='pt'
        )
        label = 1 if item['label'] == 'pos' else 0
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }

# Collate function для динамического паддинга (экономит память и время)
def collate_fn(batch):
    input_ids = [item["input_ids"] for item in batch]
    attention_mask = [item["attention_mask"] for item in batch]
    labels = torch.stack([item["labels"] for item in batch])
    
    # ЗАДАНИЕ 1.2: Примените tokenizer.pad() к списку input_ids и attention_mask
    # с batch_first=True. Верните тензоры (batch, seq_len)
    # ВАШ КОД ЗДЕСЬ
    padded = tokenizer.pad(
        {"input_ids": input_ids, "attention_mask": attention_mask},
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

BATCH_SIZE = 32
# ЗАДАНИЕ 1.3: Создайте DataLoader с collate_fn
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=0)

# ============================================================================
# ШАГ 2: Загрузка и конфигурация моделей
# ============================================================================

# Функция для настройки модели (заморозка слоёв, добавление классификатора)
def load_transformer_model(model_name, freeze_backbone=False, num_labels=2):
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    
    if freeze_backbone:
        # Замораживаем все веса предобученной части, кроме классификатора
        for name, param in model.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False
                
    return model

# Конфигурации для эксперимента
MODELS_CONFIG = {
    "DistilBERT_Frozen": {"name": "distilbert-base-uncased", "freeze": True, "lr": 5e-3},
    "BERT_Full": {"name": "bert-base-uncased", "freeze": False, "lr": 2e-5},
    "RoBERTa_Full": {"name": "roberta-base", "freeze": False, "lr": 2e-5}
}

# ============================================================================
# ШАГ 3: Функции обучения и оценки
# ============================================================================

def train_epoch(model, loader, optimizer, scheduler, criterion, device, clip_grad=1.0):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        
        optimizer.zero_grad()
        
        # ЗАДАНИЕ 3.1: Выполните forward pass. 
        # Важно: для последующего анализа внимания добавьте output_attentions=True
        # outputs = model(input_ids, attention_mask=..., output_attentions=...)
        # ВАШ КОД ЗДЕСЬ
        outputs = model(input_ids, attention_mask=attention_mask)
        
        loss = criterion(outputs.logits, labels)
        loss.backward()
        
        # Gradient clipping (критично для трансформеров, предотвращает взрыв градиентов)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        
        optimizer.step()
        scheduler.step()  # LR scheduler шагает после каждого батча в Transformers
        
        running_loss += loss.item()
        _, predicted = outputs.logits.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
    return running_loss / len(loader), 100. * correct / total

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds, all_labels, all_lens = [], [], []
    
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            outputs = model(input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_lens.extend(attention_mask.sum(1).cpu().numpy())  # Реальная длина без PAD
            
    return running_loss / len(loader), 100. * correct / total, all_preds, all_labels, all_lens

# ============================================================================
# ШАГ 4: Эксперимент и обучение моделей
# ============================================================================

print("\nЗапуск эксперимента по тонкой настройке трансформеров...")

EPOCHS = 3  # Трансформеры сходятся быстро при full fine-tuning
criterion = nn.CrossEntropyLoss()

results_summary = []

for config_name, cfg in MODELS_CONFIG.items():
    print(f"\n--- Настройка модели: {config_name} ---")
    
    # Загрузка модели
    model = load_transformer_model(cfg["name"], freeze_backbone=cfg["freeze"])
    model = model.to(device)
    
    # Оптимизатор и LR Scheduler (Warmup + Decay - стандарт для Transformers)
    # ЗАДАНИЕ 4.1: Создайте AdamW optimizer и LinearScheduleWithWarmup
    # total_steps = len(train_loader) * EPOCHS
    # warmup_steps = total_steps // 10
    # scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    # ВАШ КОД ЗДЕСЬ
    optimizer = optim.AdamW(model.parameters(), lr=cfg["lr"])
    total_steps = len(train_loader) * EPOCHS
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    
    train_losses, test_losses = [], []
    train_accs, test_accs = [], []
    
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        t_loss, t_acc = train_epoch(model, train_loader, optimizer, scheduler, criterion, device)
        v_loss, v_acc, _, _, _ = evaluate(model, test_loader, criterion, device)
        
        train_losses.append(t_loss)
        test_losses.append(v_loss)
        train_accs.append(t_acc)
        test_accs.append(v_acc)
        
        print(f"Эпоха {epoch+1}/{EPOCHS} | Train Loss: {t_loss:.4f} | Test Acc: {v_acc:.2f}% | LR: {scheduler.get_last_lr()[0]:.2e}")
            
    training_time = time.time() - start_time
    params_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    results_summary.append({
        "Model": config_name,
        "Base Architecture": cfg["name"].split("-")[0].upper(),
        "Frozen Backbone": cfg["freeze"],
        "Final Test Acc": test_accs[-1],
        "Best Test Acc": max(test_accs),
        "Train Time (s)": round(training_time, 2),
        "Trainable Params (M)": round(params_count / 1e6, 2)
    })
    
    # ЗАДАНИЕ 4.2: Постройте график динамики Loss и Accuracy для текущей модели
    # Используйте subplots (1, 2). Не забудьте подписи осей и легенду.
    # ВАШ КОД ЗДЕСЬ

# ============================================================================
# ШАГ 5: Сравнительный анализ
# ============================================================================

df_results = pd.DataFrame(results_summary)
print("\n📊 Сводная таблица результатов:")
print(df_results.to_string(index=False))

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.barplot(data=df_results, x="Model", y="Final Test Acc", palette="viridis")
plt.title("Точность на тестовой выборке")
plt.ylabel("Accuracy (%)")
plt.ylim(70, 100)

plt.subplot(1, 2, 2)
# ЗАДАНИЕ 5.1: Постройте scatter-plot: Trainable Params (x) vs Final Test Acc (y)
# Размер точек = Train Time, цвет = Frozen Backbone
# Добавьте аннотации с названиями моделей
# ВАШ КОД ЗДЕСЬ

plt.tight_layout()
plt.show()

# ============================================================================
# ШАГ 6: Интерпретируемость: Карты внимания (Attention Maps)
# ============================================================================

print("\n🔍 Извлечение карт внимания лучшей модели...")

best_model_name = df_results.loc[df_results["Final Test Acc"].idxmax()]["Model"]
best_cfg = MODELS_CONFIG[best_model_name]
best_model = load_transformer_model(best_cfg["name"], freeze_backbone=best_cfg["freeze"]).to(device)
best_model.eval()

# Берем один пример из тестовой выборки
sample = test_raw[0]
tokens = tokenizer(sample['text'], return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
input_ids = tokens["input_ids"].to(device)
attention_mask = tokens["attention_mask"].to(device)

with torch.no_grad():
    # ЗАДАНИЕ 6.1: Выполните forward pass с output_attentions=True
    # Извлеките attentions из outputs (обычно tuple of tuples)
    # Возьмите последний слой и первый пример из батча
    # ВАШ КОД ЗДЕСЬ
    outputs = best_model(input_ids, attention_mask=attention_mask, output_attentions=True)
    # attentions shape: (num_layers, batch, num_heads, seq_len, seq_len)
    last_layer_attentions = outputs.attentions[-1][0].cpu().numpy()  # (num_heads, seq_len, seq_len)

# Визуализация усреднённого внимания по всем головам
avg_attention = np.mean(last_layer_attentions, axis=0)  # (seq_len, seq_len)
decoded_tokens = tokenizer.convert_ids_to_tokens(input_ids[0].cpu())

# Обрезаем токены до реальных (убираем PAD)
real_len = attention_mask[0].sum().item()
decoded_tokens = decoded_tokens[:real_len]
avg_attention = avg_attention[:real_len, :real_len]

plt.figure(figsize=(8, 7))
sns.heatmap(avg_attention, xticklabels=decoded_tokens, yticklabels=decoded_tokens, cmap="viridis", cbar_kws={"shrink": 0.8})
plt.title(f"Усреднённая карта внимания (последний слой) | {best_model_name}")
plt.xlabel("Tokens (Key)")
plt.ylabel("Tokens (Value)")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# ============================================================================
# ШАГ 7: Анализ ошибок и влияние длины последовательности
# ============================================================================

# Полная оценка лучшей модели для сбора метрик
_, _, preds, labels, seq_lens = evaluate(best_model, test_loader, criterion, device)

print(f"\n📈 Отчёт по классификации ({best_model_name}):")
print(classification_report(labels, preds, target_names=['Negative', 'Positive']))

# ЗАДАНИЕ 7.1: Постройте график зависимости Accuracy от длины последовательности (бины по 20 токенов)
# Сделайте вывод: теряют ли трансформеры качество на длинных текстах?
# ВАШ КОД ЗДЕСЬ

# ЗАДАНИЕ 7.2: Найдите 3 примера с наибольшей уверенностью (confidence > 0.95), 
# но неправильным предсказанием. Выведите текст, предсказанный класс и реальную метку.
# Проанализируйте: сарказм, двойное отрицание, контекст?
# ВАШ КОД ЗДЕСЬ

print("\n✅ Практическое задание завершено. Проанализируйте полученные графики и отчёт.")