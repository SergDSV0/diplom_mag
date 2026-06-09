# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import matplotlib.pyplot as plt

# ============ КАСТОМНАЯ НЕЙРОСЕТЬ ============
class AIDetectorNet(nn.Module):
    """
    Полностью кастомная нейросеть для детекции AI-текстов.
    Архитектура: 49 → 64 → 32 → 16 → 1
    """
    def __init__(self, input_size=49, dropout_rate=0.3):
        super(AIDetectorNet, self).__init__()
        
        # Скрытые слои
        self.fc1 = nn.Linear(input_size, 64)
        self.bn1 = nn.BatchNorm1d(64)
        
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        
        self.fc3 = nn.Linear(32, 16)
        self.bn3 = nn.BatchNorm1d(16)
        
        # Выходной слой
        self.fc4 = nn.Linear(16, 1)
        
        # Функции активации и регуляризации
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # Слой 1
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        # Слой 2
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        # Слой 3
        x = self.fc3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        # Выходной слой
        x = self.fc4(x)
        x = self.sigmoid(x)
        
        return x

# ============ ФУНКЦИЯ ОБУЧЕНИЯ ============
def train_model(model, train_loader, val_loader, epochs=100, lr=0.001, patience=10):
    """
    Обучение модели с ранней остановкой
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Функция потерь и оптимизатор
    criterion = nn.BCELoss()  # Binary Cross Entropy Loss
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Для отслеживания лучшей модели
    best_val_loss = float('inf')
    best_val_acc = 0
    patience_counter = 0
    
    train_losses = []
    val_losses = []
    val_accs = []
    
    for epoch in range(epochs):
        # ===== ОБУЧЕНИЕ =====
        model.train()
        train_loss = 0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X).squeeze()
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # ===== ВАЛИДАЦИЯ =====
        model.eval()
        val_loss = 0
        val_preds = []
        val_targets = []
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X).squeeze()
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
                
                val_preds.extend(outputs.cpu().numpy())
                val_targets.extend(batch_y.cpu().numpy())
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        # Метрики валидации
        val_pred_binary = [1 if p > 0.5 else 0 for p in val_preds]
        val_acc = accuracy_score(val_targets, val_pred_binary)
        val_accs.append(val_acc)
        
        # Уменьшаем learning rate при застое
        scheduler.step(val_loss)
        
        # Печать прогресса
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        # Ранняя остановка
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            patience_counter = 0
            # Сохраняем лучшую модель
            torch.save(model.state_dict(), 'custom_model_best.pth')
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f"Ранняя остановка на эпохе {epoch+1}")
            break
    
    # Загружаем лучшую модель
    model.load_state_dict(torch.load('custom_model_best.pth'))
    
    return model, train_losses, val_losses, val_accs

# ============ ФУНКЦИЯ ПРЕДСКАЗАНИЯ ============
def predict_custom_model(model, X, threshold=0.5):
    """
    Предсказание с помощью кастомной модели
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    
    X_tensor = torch.FloatTensor(X).to(device)
    
    with torch.no_grad():
        probabilities = model(X_tensor).cpu().numpy().flatten()
        predictions = (probabilities > threshold).astype(int)
    
    return predictions, probabilities

# ============ ГРАФИКИ ОБУЧЕНИЯ ============
def plot_training_curves(train_losses, val_losses, val_accs):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # График потерь
    axes[0].plot(train_losses, label='Train Loss', color='blue')
    axes[0].plot(val_losses, label='Validation Loss', color='red')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('График потерь')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # График точности
    axes[1].plot(val_accs, label='Validation Accuracy', color='green')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('График точности на валидации')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('custom_model_training.png', dpi=150)
    plt.show()
    print("✓ Графики сохранены в 'custom_model_training.png'")

# ============ ОСНОВНОЙ БЛОК ============
if __name__ == "__main__":
    print("=" * 60)
    print("ОБУЧЕНИЕ КАСТОМНОЙ НЕЙРОСЕТЕВОЙ МОДЕЛИ")
    print("=" * 60)
    
    # Загрузка данных
    df = pd.read_csv("features_dataset.csv")
    X = df.drop('label', axis=1).fillna(0).values
    y = df['label'].values
    
    # Разделение данных
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Стандартизация
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Преобразование в тензоры PyTorch
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    test_dataset = TensorDataset(torch.FloatTensor(X_test), torch.FloatTensor(y_test))
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Создание и обучение модели
    model = AIDetectorNet(input_size=X_train.shape[1], dropout_rate=0.3)
    print(f"\nАрхитектура модели:\n{model}")
    print(f"\nКоличество параметров: {sum(p.numel() for p in model.parameters())}")
    
    model, train_losses, val_losses, val_accs = train_model(
        model, train_loader, test_loader, epochs=100, lr=0.001
    )
    
    # Оценка на тестовой выборке
    y_pred, y_proba = predict_custom_model(model, X_test)
    
    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ КАСТОМНОЙ МОДЕЛИ")
    print("=" * 60)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Human', 'AI']))
    
    # Сравнение с XGBoost
    print("\n" + "=" * 60)
    print("СРАВНЕНИЕ С XGBOOST")
    print("=" * 60)
    print(f"XGBoost:         Accuracy: 0.9200, ROC-AUC: 0.976")
    print(f"Кастомная модель: Accuracy: {accuracy_score(y_test, y_pred):.4f}, ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
    
    # Графики
    plot_training_curves(train_losses, val_losses, val_accs)
    
    # Сохранение модели
    import joblib
    joblib.dump(scaler, 'custom_scaler.pkl')
    print("\n✓ Модель и скейлер сохранены")