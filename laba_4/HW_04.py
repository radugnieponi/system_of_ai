# -*- coding: utf-8 -*-
"""
Практическое задание №4
Разработка и исследование Рекуррентных Нейронных Сетей (RNN) на PyTorch

Цель задания:
1. Освоить синтаксис PyTorch для работы с последовательностями и рекуррентными слоями
2. Реализовать и сравнить архитектуры: Vanilla RNN, LSTM, GRU, Bidirectional RNN
3. Провести эксперимент по обучению моделей на задаче классификации тональности текста
4. Проанализировать влияние длины последовательности, типа ячейки и регуляризации на качество
5. Сформировать навыки работы с embeddings, padding, hidden states и метриками NLP

Инструменты: torch, torchvision (опционально), matplotlib, pandas, numpy, scikit-learn, datasets
"""

# Импорт необходимых библиотек
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import time
import re
from collections import Counter
from sklearn.metrics import confusion_matrix, classification_report
from datasets import load_dataset  # pip install datasets

# Проверка доступности GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используемое устройство: {device}")

# Установка стиля визуализации
plt.style.use('seaborn-v0_8-whitegrid')

# ============================================================================
# ШАГ 1: Загрузка, токенизация и подготовка данных (IMDb Sentiment)
# ============================================================================

print("Загрузка и подготовка датасета IMDb...")

# Базовая функция токенизации
def simple_tokenize(text):
    return re.findall(r'\b\w+\b', text.lower())

# Создание словаря (Vocabulary)
def build_vocab(dataset, max_vocab=20000):
    counter = Counter()
    for item in dataset:
        counter.update(simple_tokenize(item['text']))
    # 0: PAD, 1: UNK
    vocab = {word: i+2 for i, (word, _) in enumerate(counter.most_common(max_vocab))}
    return vocab

# Custom Dataset для последовательностей
class TextSeqDataset(Dataset):
    def __init__(self, data, vocab, max_len=200):
        self.data = data
        self.vocab = vocab
        self.max_len = max_len
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        tokens = simple_tokenize(item['text'])[:self.max_len]
        # ЗАДАНИЕ 1.1: Преобразуйте токены в числовые индексы словаря.
        # Используйте 1 для неизвестных слов (UNK)
        # ВАШ КОД ЗДЕСЬ
        # indices = [...]
        indices = [self.vocab.get(t, 1) for t in tokens]
        label = 1 if item['label'] == 'pos' else 0
        return torch.tensor(indices, dtype=torch.long), torch.tensor(label, dtype=torch.long)

# Collate function для динамического padding
def collate_fn(batch):
    texts, labels = zip(*batch)
    # ЗАДАНИЕ 1.2: Примените pad_sequence с batch_first=True и padding_value=0
    # ВАШ КОД ЗДЕСЬ
    # padded_texts = ...
    padded_texts = pad_sequence(texts, batch_first=True, padding_value=0)
    return padded_texts, torch.stack(labels)

# Загрузка данных
raw_data = load_dataset("imdb", split="train[:10000]+test[:2000]")  # Подмножество для ускорения
vocab = build_vocab(raw_data)

train_raw = raw_data.filter(lambda x: x['split'] == 'train'[:8000]) # Пример фильтрации, адаптируйте под реальную структуру
# Для простоты используем срез напрямую (в реальном коде лучше разделить train/test корректно)
train_texts = raw_data.select(range(8000))
test_texts = raw_data.select(range(8000, 10000))

train_dataset = TextSeqDataset(train_texts, vocab)
test_dataset = TextSeqDataset(test_texts, vocab)

BATCH_SIZE = 64
# ЗАДАНИЕ 1.3: Создайте DataLoader с collate_fn
# ВАШ КОД ЗДЕСЬ
# train_loader = ...
# test_loader = ...
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=0)

# Визуализация распределения длин последовательностей (важно для RNN!)
lengths = [len(item[0]) for item in train_dataset]
plt.figure(figsize=(8, 4))
plt.hist(lengths, bins=30, color='teal', edgecolor='black', alpha=0.7)
plt.title('Распределение длин текстовых последовательностей')
plt.xlabel('Длина последовательности (токены)')
plt.ylabel('Количество примеров')
plt.axvline(np.mean(lengths), color='red', linestyle='--', label=f'Среднее: {np.mean(lengths):.0f}')
plt.legend()
plt.show()

# ============================================================================
# ШАГ 2: Проектирование архитектур нейронных сетей
# ============================================================================

class BaseRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim, n_layers=1, bidirectional=False, dropout=0.0, cell_type='RNN'):
        super(BaseRNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.cell_type = cell_type
        
        # ЗАДАНИЕ 2.0: Инициализируйте рекуррентный слой в зависимости от cell_type
        # (nn.RNN, nn.LSTM или nn.GRU). Учтите параметры: input_size, hidden_size, num_layers, 
        # bidirectional, batch_first=True, dropout
        # ВАШ КОД ЗДЕСЬ
        # if cell_type == 'RNN': self.rnn = ...
        # elif ...
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * (2 if bidirectional else 1), output_dim)
        
    def forward(self, x):
        # x: (batch, seq_len)
        embedded = self.dropout(self.embedding(x))  # (batch, seq_len, embed_dim)
        
        # ЗАДАНИЕ 2.0 (продолжение): Передайте embedded через self.rnn
        # Получите output и hidden/cell states
        # ВАШ КОД ЗДЕСЬ
        # output, hidden = ...
        
        # Если bidirectional=True, последний слой имеет скрытые состояния для fwd и bwd
        # Нужно сконкатенировать их: hidden[-2] и hidden[-1]
        if self.rnn.bidirectional:
            hidden = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        else:
            hidden = hidden[-1,:,:]
            
        return self.fc(self.dropout(hidden))

# ВАРИАНТ 1: Простая Vanilla RNN
# ЗАДАНИЕ 2.1: Реализуйте SimpleRNN (1 слой, no dropout, hidden_dim=64)
class SimpleRNN(BaseRNN):
    def __init__(self, vocab_size, embed_dim=32, hidden_dim=64, output_dim=2):
        super().__init__(vocab_size, embed_dim, hidden_dim, output_dim, n_layers=1, cell_type='RNN')
    def forward(self, x):
        return super().forward(x)

# ВАРИАНТ 2: Глубокая LSTM (2 слоя, Bidirectional)
# ЗАДАНИЕ 2.2: Реализуйте DeepLSTM (2 слоя, hidden_dim=128, bidirectional=True)
class DeepLSTM(BaseRNN):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128, output_dim=2):
        super().__init__(vocab_size, embed_dim, hidden_dim, output_dim, n_layers=2, bidirectional=True, cell_type='LSTM')
    def forward(self, x):
        return super().forward(x)

# ВАРИАНТ 3: Регуляризованная GRU (Dropout между слоями, LayerNorm)
# ЗАДАНИЕ 2.3: Реализуйте RegularizedGRU. Добавьте nn.LayerNorm перед FC слоем
class RegularizedGRU(BaseRNN):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128, output_dim=2):
        super().__init__(vocab_size, embed_dim, hidden_dim, output_dim, n_layers=1, dropout=0.5, cell_type='GRU')
        self.ln = nn.LayerNorm(hidden_dim)
    def forward(self, x):
        # Переопределите forward, чтобы применить LayerNorm к hidden перед FC
        # ВАШ КОД ЗДЕСЬ
        pass

# ============================================================================
# ШАГ 3: Эталонная модель (Reference Model)
# ============================================================================

class ReferenceRNN(BaseRNN):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, output_dim=2):
        super().__init__(vocab_size, embed_dim, hidden_dim, output_dim, 
                         n_layers=2, bidirectional=True, dropout=0.4, cell_type='LSTM')
        # Дополнительная инициализация весов для стабильности
        self.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0, std=0.1)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            
    def forward(self, x):
        return super().forward(x)

# ============================================================================
# ШАГ 4: Функции обучения и оценки
# ============================================================================

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for texts, labels in loader:
        texts, labels = texts.to(device), labels.to(device)
        
        # ЗАДАНИЕ 4.1: Стандартный шаг обучения
        # ВАШ КОД ЗДЕСЬ
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
    return running_loss / len(loader), 100. * correct / total

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds, all_labels, all_seq_lens = [], [], []
    
    with torch.no_grad():
        for texts, labels in loader:
            texts, labels = texts.to(device), labels.to(device)
            outputs = model(texts)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            # Сохраняем реальные длины (до padding) для анализа
            real_lens = (texts != 0).sum(1).cpu().numpy()
            all_seq_lens.extend(real_lens)
            
    return running_loss / len(loader), 100. * correct / total, all_preds, all_labels, all_seq_lens

# ============================================================================
# ШАГ 5: Эксперимент и обучение моделей
# ============================================================================

print("\nЗапуск эксперимента по обучению моделей...")

VOCAB_SIZE = len(vocab) + 2  # +2 for PAD/UNK
EPOCHS = 5
LEARNING_RATE = 0.001
criterion = nn.CrossEntropyLoss()

models_to_train = {
    "SimpleRNN": SimpleRNN(VOCAB_SIZE),
    "DeepLSTM": DeepLSTM(VOCAB_SIZE),
    "RegularizedGRU": RegularizedGRU(VOCAB_SIZE),
    "ReferenceRNN": ReferenceRNN(VOCAB_SIZE)
}

results_summary = []

for name, model in models_to_train.items():
    print(f"\n--- Обучение модели: {name} ---")
    model = model.to(device)
    
    # ЗАДАНИЕ 5.1: Инициализируйте оптимизатор (Adam работает лучше для RNN)
    # ВАШ КОД ЗДЕСЬ
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    train_losses, test_losses = [], []
    train_accs, test_accs = [], []
    
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        t_loss, t_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        v_loss, v_acc, _, _, _ = evaluate(model, test_loader, criterion, device)
        
        train_losses.append(t_loss)
        test_losses.append(v_loss)
        train_accs.append(t_acc)
        test_accs.append(v_acc)
        
        if (epoch + 1) % 1 == 0:
            print(f"Эпоха {epoch+1}/{EPOCHS} | Train Loss: {t_loss:.4f} | Test Acc: {v_acc:.2f}%")
            
    training_time = time.time() - start_time
    params_count = sum(p.numel() for p in model.parameters())
    
    results_summary.append({
        "Model": name,
        "Final Test Acc": test_accs[-1],
        "Best Test Acc": max(test_accs),
        "Train Time (s)": training_time,
        "Params Count": params_count
    })
    
    # ЗАДАНИЕ 5.2: Постройте график обучения (Loss и Accuracy)
    # ВАШ КОД ЗДЕСЬ

# ============================================================================
# ШАГ 6: Сравнительный анализ и визуализация
# ============================================================================

df_results = pd.DataFrame(results_summary)
print("\nСводная таблица результатов:")
print(df_results.to_string(index=False))

# Барплот точности
plt.figure(figsize=(10, 5))
plt.bar(df_results["Model"], df_results["Final Test Acc"], color='skyblue', edgecolor='black')
plt.title('Сравнение точности RNN архитектур на тестовой выборке')
plt.xlabel('Архитектура')
plt.ylabel('Accuracy (%)')
plt.ylim(0, 100)
for i, v in enumerate(df_results["Final Test Acc"]):
    plt.text(i, v + 1, f"{v:.1f}%", ha='center')
plt.tight_layout()
plt.show()

# ЗАДАНИЕ 6.1: Постройте scatter-plot "Параметры vs Точность" и "Время vs Точность"
# Проанализируйте trade-off между сложностью и качеством
# ВАШ КОД ЗДЕСЬ

# ============================================================================
# ШАГ 7: Анализ ошибок и влияние длины последовательности
# ============================================================================

# Находим лучшую модель
best_model_name = df_results.loc[df_results["Final Test Acc"].idxmax()]["Model"]
best_model = models_to_train[best_model_name].to(device)

_, _, preds, labels, seq_lens = evaluate(best_model, test_loader, criterion, device)

# Confusion Matrix
cm = confusion_matrix(labels, preds)
plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title(f'Matrix ошибок - {best_model_name}')
plt.colorbar()
plt.xticks([0, 1], ['Negative', 'Positive'])
plt.yticks([0, 1], ['Negative', 'Positive'])
thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, format(cm[i, j], 'd'), ha="center", va="center",
                 color="white" if cm[i, j] > thresh else "black")
plt.tight_layout()
plt.show()

print(f"\nОтчет по классификации для {best_model_name}:")
print(classification_report(labels, preds, target_names=['Negative', 'Positive']))

# ЗАДАНИЕ 7.1: Визуализация зависимости Accuracy от длины последовательности
# RNN часто теряют контекст на очень длинных текстах. Проверьте это!
# Сгруппируйте seq_lens в бины (например, 0-50, 51-100, 101-150, 151+)
# Посчитайте точность в каждом бине и постройте график
# ВАШ КОД ЗДЕСЬ

# ЗАДАНИЕ 7.2: Качественный анализ ошибок
# Выведите 3 примера текстов, которые модель предсказала неправильно
# Проанализируйте: связаны ли ошибки с длиной, иронией, редкими словами?
# ВАШ КОД ЗДЕСЬ