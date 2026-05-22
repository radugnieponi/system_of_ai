# -*- coding: utf-8 -*-
"""
Практическое задание №3
Разработка и исследование Сверточных Нейронных Сетей (CNN) на PyTorch

Цель задания:
1. Освоить базовый синтаксис PyTorch для создания нейронных сетей
2. Реализовать несколько архитектур CNN (варьирование слоев, фильтров, активаций)
3. Провести эксперимент по обучению моделей на датасете MNIST
4. Сравнить собственные архитектуры с эталонной (Reference) моделью
5. Проанализировать метрики качества, скорость обучения и переобучение

Инструменты: torch, torchvision, matplotlib, pandas, numpy
"""

# Импорт необходимых библиотек
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import time
import ssl

# На macOS иногда Python не видит системные SSL-сертификаты.
# Из-за этого torchvision не может скачать MNIST по HTTPS.
# certifi дает Python актуальный набор доверенных сертификатов.
try:
    import certifi
    ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())
except ImportError:
    # Если certifi не установлен, код всё равно попробует работать как обычно.
    # При ошибке SSL ниже будет напечатана понятная подсказка.
    pass

# Проверка доступности GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используемое устройство: {device}")

# Установка стиля визуализации
plt.style.use('seaborn-v0_8-whitegrid')

# ============================================================================
# ШАГ 1: Загрузка и визуализация данных (MNIST)
# ============================================================================

print("Загрузка датасета MNIST...")

# Трансформации: приведение к тензору и нормализация
transform = transforms.Compose([
    transforms.ToTensor(),
    # Нормализация приводит пиксели MNIST к удобному масштабу.
    # mean и std взяты стандартные для MNIST: так модели обычно обучаются стабильнее.
    transforms.Normalize((0.1307,), (0.3081,))
])

# Загрузка обучающей и тестовой выборок
# Сначала пробуем скачать MNIST автоматически.
# Если интернет медленный или сайт с датасетом не отвечает, программа не падает непонятной ошибкой,
# а пробует открыть уже скачанные файлы из папки ./data.
# Это удобно: датасет достаточно скачать один раз, после этого можно запускать код без интернета.
try:
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
except Exception as error:
    print("Не удалось автоматически скачать MNIST.")
    print("Причина:", error)
    print("Пробую использовать MNIST из локальной папки ./data...")

    try:
        train_dataset = datasets.MNIST(root='./data', train=True, download=False, transform=transform)
        test_dataset = datasets.MNIST(root='./data', train=False, download=False, transform=transform)
        print("MNIST найден локально, продолжаем работу.")
    except RuntimeError:
        raise RuntimeError(
            "MNIST не найден в папке ./data. Если ошибка связана с SSL на macOS, выполните в терминале:\n"
            "python3 -m pip install certifi\n"
            "или запустите файл Install Certificates.command из папки установленного Python.\n"
            "После этого запустите лабораторную еще раз."
        )

# Создание DataLoader (пакетная обработка)
BATCH_SIZE = 64
# DataLoader делит данные на небольшие пачки по 64 изображения.
# Для обучения перемешиваем данные, чтобы сеть не запоминала порядок примеров.
# Для теста перемешивание не нужно: мы просто честно считаем качество на всех объектах.
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Визуализация первых 9 изображений
plt.figure(figsize=(8, 3))
images, labels = next(iter(train_loader))
for i in range(9):
    plt.subplot(3, 3, i + 1)
    plt.imshow(images[i].squeeze(), cmap='gray')
    plt.title(f"Label: {labels[i]}")
    plt.axis('off')
plt.tight_layout()
plt.show()

# ============================================================================
# ШАГ 2: Проектирование архитектур нейронных сетей
# ============================================================================

"""
Вам необходимо реализовать минимум 3 варианта архитектуры сети.
Варианты могут отличаться:
- Количеством сверточных слоев (Conv2d)
- Размером ядер фильтров (kernel_size)
- Наличием слоев пулинга (MaxPool2d)
- Функциями активации (ReLU, LeakyReLU, Sigmoid)
- Наличием регуляризации (Dropout, BatchNorm)

Базовый класс уже предоставлен. Наследуйтесь от nn.Module.
"""

class BaseCNN(nn.Module):
    def __init__(self):
        super(BaseCNN, self).__init__()
        # Слои будут определены в наследниках
        pass

    def forward(self, x):
        # Прямой проход
        return x

# ВАРИАНТ 1: Простая сеть (1 сверточный слой)
# ЗАДАНИЕ 2.1: Реализуйте архитектуру SimpleCNN
class SimpleCNN(BaseCNN):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # Один сверточный слой ищет простые признаки на изображении: края, линии, углы.
        # Входной канал один, потому что MNIST — это черно-белые картинки.
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        # ReLU добавляет нелинейность: без нее сеть была бы слишком простой.
        self.relu = nn.ReLU()
        # MaxPool уменьшает размер изображения с 28x28 до 14x14 и оставляет самые заметные признаки.
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        # После свертки и пулинга получаем 16 карт признаков размером 14x14.
        # Linear переводит эти признаки в 10 чисел — по одному для каждой цифры от 0 до 9.
        self.fc = nn.Linear(16 * 14 * 14, 10)

    def forward(self, x):
        # Пропускаем изображение через свертку, активацию и уменьшение размера.
        x = self.pool(self.relu(self.conv1(x)))
        # Разворачиваем многомерные карты признаков в обычный вектор для полносвязного слоя.
        x = x.view(x.size(0), -1)
        # На выходе получаем logits: оценки принадлежности изображения к каждому классу.
        x = self.fc(x)
        return x

# ВАРИАНТ 2: Глубокая сеть (2+ сверточных слоя)
# ЗАДАНИЕ 2.2: Реализуйте архитектуру DeepCNN
class DeepCNN(BaseCNN):
    def __init__(self):
        super(DeepCNN, self).__init__()
        # Более глубокая сеть использует два сверточных блока.
        # Первый блок выделяет простые признаки, второй комбинирует их в более сложные формы цифр.
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            # BatchNorm стабилизирует значения после свертки и помогает обучаться быстрее.
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        # После двух MaxPool размер картинки уменьшается: 28x28 -> 14x14 -> 7x7.
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        # Сначала получаем карты признаков, затем превращаем их в вектор.
        x = self.features(x)
        x = x.view(x.size(0), -1)
        # Классификатор выдает 10 оценок — по числу классов MNIST.
        x = self.classifier(x)
        return x

# ВАРИАНТ 3: Сеть с регуляризацией (Dropout)
# ЗАДАНИЕ 2.3: Реализуйте архитектуру RegularizedCNN
class RegularizedCNN(BaseCNN):
    def __init__(self):
        super(RegularizedCNN, self).__init__()
        # Эта модель похожа на глубокую CNN, но добавляет Dropout.
        # Dropout случайно отключает часть нейронов во время обучения, чтобы сеть меньше переобучалась.
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.3)
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            # Обычный Dropout применяется к вектору признаков перед финальным ответом.
            nn.Dropout(0.5),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        # В режиме обучения Dropout активен, а в режиме оценки автоматически выключается.
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# ============================================================================
# ШАГ 3: Эталонная модель (Reference Model)
# ============================================================================

"""
Эта модель предоставляется как "готовое решение" для сравнения.
Не изменяйте код этого класса. Ваша цель — приблизиться к её качеству 
или превзойти её, оптимизируя свои архитектуры.
"""

class ReferenceCNN(nn.Module):
    def __init__(self):
        super(ReferenceCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.5)
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

# ============================================================================
# ШАГ 4: Функции обучения и оценки
# ============================================================================

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        
        # Обнуляем старые градиенты, потому что PyTorch по умолчанию накапливает их.
        optimizer.zero_grad()
        # Прямой проход: модель получает картинки и возвращает оценки для 10 классов.
        outputs = model(images)
        # CrossEntropyLoss сравнивает оценки модели с правильными метками.
        loss = criterion(outputs, labels)
        # Обратный проход считает, как каждый вес повлиял на ошибку.
        loss.backward()
        # Оптимизатор изменяет веса так, чтобы ошибка стала меньше.
        optimizer.step()
        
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
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    return running_loss / len(loader), 100. * correct / total, all_preds, all_labels

# ============================================================================
# ШАГ 5: Эксперимент и обучение моделей
# ============================================================================

print("\nЗапуск эксперимента по обучению моделей...")

# Список моделей для обучения
# ЗАДАНИЕ 5.1: Добавьте свои модели в этот список
models_to_train = {
    "SimpleCNN": SimpleCNN(),
    "DeepCNN": DeepCNN(),
    "RegularizedCNN": RegularizedCNN(),
    "ReferenceCNN": ReferenceCNN()  # Эталон для сравнения
}

# Гиперпараметры
LEARNING_RATE = 0.001
EPOCHS = 5  # Для ускорения задания можно поставить 5-10
criterion = nn.CrossEntropyLoss()

results_summary = []

for name, model in models_to_train.items():
    print(f"\n--- Обучение модели: {name} ---")
    model = model.to(device)
    
    # Adam автоматически подбирает удобный масштаб обновлений для разных параметров.
    # Поэтому он часто хорошо работает без долгой ручной настройки learning rate.
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    train_losses, test_losses = [], []
    train_accs, test_accs = [], []
    
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        t_loss, t_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        v_loss, v_acc, _, _ = evaluate(model, test_loader, criterion, device)
        
        train_losses.append(t_loss)
        test_losses.append(v_loss)
        train_accs.append(t_acc)
        test_accs.append(v_acc)
        
        if (epoch + 1) % 5 == 0:
            print(f"Эпоха {epoch+1}/{EPOCHS} | Train Loss: {t_loss:.4f} | Test Acc: {v_acc:.2f}%")
            
    training_time = time.time() - start_time
    
    # Сохранение результатов для таблицы
    results_summary.append({
        "Model": name,
        "Final Test Acc": test_accs[-1],
        "Best Test Acc": max(test_accs),
        "Train Time (s)": training_time,
        "Params Count": sum(p.numel() for p in model.parameters())
    })
    
    # Строим два графика: ошибка показывает, как сеть обучается,
    # а accuracy показывает, насколько часто модель угадывает правильную цифру.
    epochs_range = range(1, EPOCHS + 1)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, train_losses, label='Train Loss')
    plt.plot(epochs_range, test_losses, label='Test Loss')
    plt.title(f'Loss для {name}')
    plt.xlabel('Эпоха')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, train_accs, label='Train Accuracy')
    plt.plot(epochs_range, test_accs, label='Test Accuracy')
    plt.title(f'Accuracy для {name}')
    plt.xlabel('Эпоха')
    plt.ylabel('Accuracy (%)')
    plt.legend()

    plt.tight_layout()
    plt.show()

# ============================================================================
# ШАГ 6: Сравнительный анализ и визуализация
# ============================================================================

# Создание таблицы результатов
df_results = pd.DataFrame(results_summary)
print("\nСводная таблица результатов:")
print(df_results.to_string(index=False))

# Визуализация сравнения точности
plt.figure(figsize=(10, 5))
plt.bar(df_results["Model"], df_results["Final Test Acc"], color='skyblue', edgecolor='black')
plt.title('Сравнение точности моделей на тестовой выборке')
plt.xlabel('Архитектура')
plt.ylabel('Accuracy (%)')
plt.xticks(rotation=45)
plt.ylim(0, 100)
for i, v in enumerate(df_results["Final Test Acc"]):
    plt.text(i, v + 1, f"{v:.1f}%", ha='center')
plt.tight_layout()
plt.show()

# Визуализация зависимости "Параметры -> Точность"
plt.figure(figsize=(8, 6))
plt.scatter(df_results["Params Count"], df_results["Final Test Acc"], s=100, c='red')
for i, txt in enumerate(df_results["Model"]):
    plt.annotate(txt, (df_results["Params Count"][i], df_results["Final Test Acc"][i]))
plt.title('Влияние количества параметров на точность')
plt.xlabel('Количество обучаемых параметров')
plt.ylabel('Точность (%)')
plt.grid(True)
plt.show()

# ============================================================================
# ШАГ 7: Анализ ошибок (Confusion Matrix) для лучшей модели
# ============================================================================

# Найдем лучшую модель по точности
best_model_name = df_results.loc[df_results["Final Test Acc"].idxmax()]["Model"]
best_model = models_to_train[best_model_name].to(device)

# Получаем предсказания для матрицы ошибок
_, _, preds, labels = evaluate(best_model, test_loader, criterion, device)

from sklearn.metrics import confusion_matrix, classification_report

cm = confusion_matrix(labels, preds)

plt.figure(figsize=(8, 6))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title(f'Matrix ошибок - {best_model_name}')
plt.colorbar()
plt.xlabel('Предсказанный класс')
plt.ylabel('Истинный класс')
# Добавление цифр в ячейки
thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, format(cm[i, j], 'd'),
                 ha="center", va="center",
                 color="white" if cm[i, j] > thresh else "black")
plt.tight_layout()
plt.show()

print(f"\nОтчет по классификации для {best_model_name}:")
print(classification_report(labels, preds))


