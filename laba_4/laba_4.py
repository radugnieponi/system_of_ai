# -*- coding: utf-8 -*-
"""
Практическое задание №4
Разработка и исследование Рекуррентных Нейронных Сетей (RNN) на PyTorch
"""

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
from datasets import load_dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используемое устройство: {device}")

plt.style.use('seaborn-v0_8-whitegrid')

# ============================================================================
# ШАГ 1: Загрузка, токенизация и подготовка данных
# ============================================================================

print("Загрузка и подготовка датасета IMDb...")

def simple_tokenize(text):
    return re.findall(r'\b\w+\b', text.lower())

def build_vocab(dataset, max_vocab=20000):
    counter = Counter()

    for item in dataset:
        counter.update(simple_tokenize(item['text']))

    vocab = {word: i + 2 for i, (word, _) in enumerate(counter.most_common(max_vocab))}
    return vocab

class TextSeqDataset(Dataset):
    def __init__(self, data, vocab, max_len=200):
        self.data = data
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Разбиваем текст на отдельные слова и ограничиваем длину текста.
        # Это нужно, чтобы слишком длинные отзывы не замедляли обучение.
        tokens = simple_tokenize(item['text'])[:self.max_len]

        # Каждое слово заменяем на его номер из словаря.
        # Если слова нет в словаре, ставим 1 — это специальный индекс UNK.
        indices = [self.vocab.get(token, 1) for token in tokens]

        # В датасете IMDb метка уже числовая:
        # 0 — отрицательный отзыв, 1 — положительный отзыв.
        label = item['label']

        return torch.tensor(indices, dtype=torch.long), torch.tensor(label, dtype=torch.long)

def collate_fn(batch):
    texts, labels = zip(*batch)

    # В одном batch тексты могут быть разной длины.
    # pad_sequence добавляет нули в конец коротких текстов,
    # чтобы все последовательности стали одинаковой длины.
    padded_texts = pad_sequence(texts, batch_first=True, padding_value=0)

    return padded_texts, torch.stack(labels)

# Загружаем отдельно обучающую и тестовую выборку.
# Берем не весь IMDb, а часть датасета, чтобы лабораторная выполнялась быстрее.
train_raw = load_dataset("imdb", split="train[:8000]")
test_raw = load_dataset("imdb", split="test[:2000]")

# Словарь строим только по обучающим данным.
# Так мы не подглядываем в тестовую выборку.
vocab = build_vocab(train_raw)

train_texts = train_raw
test_texts = test_raw

train_dataset = TextSeqDataset(train_texts, vocab)
test_dataset = TextSeqDataset(test_texts, vocab)

BATCH_SIZE = 64

# DataLoader делит данные на небольшие пачки.
# shuffle=True перемешивает обучающие данные, чтобы модель училась стабильнее.
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn,
    num_workers=0
)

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
    def __init__(
        self,
        vocab_size,
        embed_dim,
        hidden_dim,
        output_dim,
        n_layers=1,
        bidirectional=False,
        dropout=0.0,
        cell_type='RNN'
    ):
        super(BaseRNN, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.cell_type = cell_type

        # Dropout внутри RNN работает только если слоев больше одного.
        # Если слой один, ставим dropout=0, чтобы PyTorch не выводил предупреждение.
        rnn_dropout = dropout if n_layers > 1 else 0.0

        # В зависимости от cell_type создаем нужный тип рекуррентного слоя:
        # обычный RNN, LSTM или GRU.
        if cell_type == 'RNN':
            self.rnn = nn.RNN(
                input_size=embed_dim,
                hidden_size=hidden_dim,
                num_layers=n_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=rnn_dropout
            )

        elif cell_type == 'LSTM':
            self.rnn = nn.LSTM(
                input_size=embed_dim,
                hidden_size=hidden_dim,
                num_layers=n_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=rnn_dropout
            )

        elif cell_type == 'GRU':
            self.rnn = nn.GRU(
                input_size=embed_dim,
                hidden_size=hidden_dim,
                num_layers=n_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=rnn_dropout
            )

        else:
            raise ValueError("cell_type должен быть 'RNN', 'LSTM' или 'GRU'")

        self.dropout = nn.Dropout(dropout)

        # Если сеть двунаправленная, hidden_dim увеличивается в 2 раза,
        # потому что есть прямое и обратное направление.
        self.fc = nn.Linear(hidden_dim * (2 if bidirectional else 1), output_dim)

    def forward(self, x):
        # Сначала переводим номера слов в векторы.
        embedded = self.dropout(self.embedding(x))

        # Для LSTM возвращаются hidden и cell.
        # Для RNN и GRU возвращается только hidden.
        if self.cell_type == 'LSTM':
            output, (hidden, cell) = self.rnn(embedded)
        else:
            output, hidden = self.rnn(embedded)

        # Если сеть двунаправленная, берем последние hidden состояния
        # из прямого и обратного направления и соединяем их.
        if self.rnn.bidirectional:
            hidden = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)
        else:
            hidden = hidden[-1, :, :]

        return self.fc(self.dropout(hidden))

class SimpleRNN(BaseRNN):
    def __init__(self, vocab_size, embed_dim=32, hidden_dim=64, output_dim=2):
        super().__init__(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            n_layers=1,
            cell_type='RNN'
        )

    def forward(self, x):
        return super().forward(x)

class DeepLSTM(BaseRNN):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128, output_dim=2):
        super().__init__(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            n_layers=2,
            bidirectional=True,
            dropout=0.3,
            cell_type='LSTM'
        )

    def forward(self, x):
        return super().forward(x)

class RegularizedGRU(BaseRNN):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128, output_dim=2):
        super().__init__(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            n_layers=1,
            dropout=0.5,
            cell_type='GRU'
        )

        # LayerNorm нормализует скрытое состояние.
        # Это помогает сделать обучение более стабильным.
        self.ln = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        embedded = self.dropout(self.embedding(x))

        output, hidden = self.rnn(embedded)

        # Берем последнее скрытое состояние GRU.
        hidden = hidden[-1, :, :]

        # Нормализуем hidden перед классификацией.
        hidden = self.ln(hidden)

        return self.fc(self.dropout(hidden))

# ============================================================================
# ШАГ 3: Эталонная модель
# ============================================================================

class ReferenceRNN(BaseRNN):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, output_dim=2):
        super().__init__(
            vocab_size,
            embed_dim,
            hidden_dim,
            output_dim,
            n_layers=2,
            bidirectional=True,
            dropout=0.4,
            cell_type='LSTM'
        )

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

        # Обнуляем старые градиенты.
        # Если этого не сделать, они будут накапливаться.
        optimizer.zero_grad()

        # Прямой проход: модель делает предсказание.
        outputs = model(texts)

        # Считаем ошибку между предсказанием и правильным ответом.
        loss = criterion(outputs, labels)

        # Обратный проход: считаем градиенты.
        loss.backward()

        # Обновляем веса модели.
        optimizer.step()

        running_loss += loss.item()

        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / len(loader), 100.0 * correct / total

def evaluate(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []
    all_seq_lens = []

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

            # Считаем настоящую длину текста без padding-нулей.
            real_lens = (texts != 0).sum(1).cpu().numpy()
            all_seq_lens.extend(real_lens)

    return running_loss / len(loader), 100.0 * correct / total, all_preds, all_labels, all_seq_lens

# ============================================================================
# ШАГ 5: Эксперимент и обучение моделей
# ============================================================================

print("\nЗапуск эксперимента по обучению моделей...")

VOCAB_SIZE = len(vocab) + 2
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

    # Adam хорошо подходит для RNN, потому что сам подстраивает скорость обновления весов.
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train_losses = []
    test_losses = []
    train_accs = []
    test_accs = []

    start_time = time.time()

    for epoch in range(EPOCHS):
        t_loss, t_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        v_loss, v_acc, _, _, _ = evaluate(model, test_loader, criterion, device)

        train_losses.append(t_loss)
        test_losses.append(v_loss)
        train_accs.append(t_acc)
        test_accs.append(v_acc)

        print(
            f"Эпоха {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {t_loss:.4f} | "
            f"Train Acc: {t_acc:.2f}% | "
            f"Test Loss: {v_loss:.4f} | "
            f"Test Acc: {v_acc:.2f}%"
        )

    training_time = time.time() - start_time
    params_count = sum(p.numel() for p in model.parameters())

    results_summary.append({
        "Model": name,
        "Final Test Acc": test_accs[-1],
        "Best Test Acc": max(test_accs),
        "Train Time (s)": training_time,
        "Params Count": params_count
    })

    # Строим графики loss и accuracy для каждой модели.
    # По ним видно, обучается модель или переобучается.
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(test_losses, label='Test Loss')
    plt.title(f'Loss - {name}')
    plt.xlabel('Эпоха')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Accuracy')
    plt.plot(test_accs, label='Test Accuracy')
    plt.title(f'Accuracy - {name}')
    plt.xlabel('Эпоха')
    plt.ylabel('Accuracy (%)')
    plt.legend()

    plt.tight_layout()
    plt.show()

# ============================================================================
# ШАГ 6: Сравнительный анализ и визуализация
# ============================================================================

df_results = pd.DataFrame(results_summary)

print("\nСводная таблица результатов:")
print(df_results.to_string(index=False))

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

# График показывает связь между количеством параметров и точностью.
# Так можно понять, дает ли более сложная модель реальное улучшение.
plt.figure(figsize=(8, 5))
plt.scatter(df_results["Params Count"], df_results["Final Test Acc"], s=100)

for i, txt in enumerate(df_results["Model"]):
    plt.annotate(
        txt,
        (df_results["Params Count"][i], df_results["Final Test Acc"][i])
    )

plt.title('Параметры vs Точность')
plt.xlabel('Количество параметров')
plt.ylabel('Точность (%)')
plt.grid(True)
plt.show()

# График показывает связь между временем обучения и точностью.
# Иногда модель обучается дольше, но почти не дает прироста качества.
plt.figure(figsize=(8, 5))
plt.scatter(df_results["Train Time (s)"], df_results["Final Test Acc"], s=100)

for i, txt in enumerate(df_results["Model"]):
    plt.annotate(
        txt,
        (df_results["Train Time (s)"][i], df_results["Final Test Acc"][i])
    )

plt.title('Время обучения vs Точность')
plt.xlabel('Время обучения, сек.')
plt.ylabel('Точность (%)')
plt.grid(True)
plt.show()

# ============================================================================
# ШАГ 7: Анализ ошибок и влияние длины последовательности
# ============================================================================

best_model_name = df_results.loc[df_results["Final Test Acc"].idxmax()]["Model"]
best_model = models_to_train[best_model_name].to(device)

_, _, preds, labels, seq_lens = evaluate(best_model, test_loader, criterion, device)

cm = confusion_matrix(labels, preds)

plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title(f'Matrix ошибок - {best_model_name}')
plt.colorbar()
plt.xticks([0, 1], ['Negative', 'Positive'])
plt.yticks([0, 1], ['Negative', 'Positive'])

thresh = cm.max() / 2.0

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j,
            i,
            format(cm[i, j], 'd'),
            ha="center",
            va="center",
            color="white" if cm[i, j] > thresh else "black"
        )

plt.tight_layout()
plt.show()

print(f"\nОтчет по классификации для {best_model_name}:")
print(classification_report(labels, preds, target_names=['Negative', 'Positive']))

# Анализируем, зависит ли точность от длины текста.
# Для этого делим отзывы на группы по длине.
seq_lens = np.array(seq_lens)
preds = np.array(preds)
labels = np.array(labels)

bins = [0, 50, 100, 150, 200]
bin_names = ['0-50', '51-100', '101-150', '151-200']

bin_accs = []

for i in range(len(bins) - 1):
    mask = (seq_lens > bins[i]) & (seq_lens <= bins[i + 1])

    if mask.sum() > 0:
        acc = np.mean(preds[mask] == labels[mask]) * 100
    else:
        acc = 0

    bin_accs.append(acc)

plt.figure(figsize=(8, 5))
plt.bar(bin_names, bin_accs, color='orange', edgecolor='black')
plt.title('Зависимость точности от длины текста')
plt.xlabel('Длина текста')
plt.ylabel('Accuracy (%)')
plt.ylim(0, 100)

for i, v in enumerate(bin_accs):
    plt.text(i, v + 1, f"{v:.1f}%", ha='center')

plt.tight_layout()
plt.show()

# Выводим несколько ошибок модели.
# Это помогает понять, на каких текстах модель путается.
print("\nПримеры неправильных предсказаний:")

wrong_indices = np.where(preds != labels)[0]

for idx in wrong_indices[:3]:
    text = test_texts[int(idx)]['text']
    true_label = "Positive" if labels[idx] == 1 else "Negative"
    pred_label = "Positive" if preds[idx] == 1 else "Negative"

    print("\n" + "-" * 80)
    print(f"Истинный класс: {true_label}")
    print(f"Предсказанный класс: {pred_label}")
    print(f"Длина текста: {seq_lens[idx]} токенов")
    print("Текст:")
    print(text[:700] + "...")