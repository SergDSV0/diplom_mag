
# -*- coding: utf-8 -*-
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import os
import sys

# Добавляем путь к модулю с признаками
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model.feature_extractor import FeatureExtractor

app = Flask(__name__)
CORS(app)

# Глобальные переменные
model = None
train_features = None
extractor = None

def load_model():
    """Загрузка модели и признаков"""
    global model, train_features, extractor
    
    # Загружаем модель
    model_path = "ai_detector_model.pkl"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Модель не найдена: {model_path}")
    
    model = joblib.load(model_path)
    
    # Загружаем список признаков из обучающих данных
    features_path = "features_dataset.csv"
    if os.path.exists(features_path):
        df_train = pd.read_csv(features_path)
        train_features = [col for col in df_train.columns if col != 'label']
    else:
        # Если файла нет, используем стандартный список
        train_features = [
            'char_count', 'word_count', 'unique_words', 'ttr', 'msttr', 
            'hapax_ratio', 'stopword_ratio', 'sentence_count', 'avg_sentence_len',
            'std_sentence_len', 'short_sent_ratio', 'long_sent_ratio',
            'char_ngram_2_unique_ratio', 'char_ngram_2_entropy',
            'char_ngram_3_unique_ratio', 'char_ngram_3_entropy',
            'char_ngram_4_unique_ratio', 'char_ngram_4_entropy',
            'brunet_index', 'simpson_index', 'shannon_entropy'
        ]
        # Добавляем пунктуационные признаки
        for punct in ['.', ',', '!', '?', ';', ':', '—', '-', '"', "'", '(', ')', '«', '»']:
            train_features.append(f'punct_{punct}_count')
            train_features.append(f'punct_{punct}_norm')
    
    extractor = FeatureExtractor()
    print(f"✅ Модель загружена. Ожидает {len(train_features)} признаков")

def predict_text(text):
    """Предсказание для одного текста"""
    global model, train_features, extractor
    
    # Извлекаем признаки
    features = extractor.extract_all_features(text)
    
    # Создаем DataFrame с правильным порядком колонок
    df_features = pd.DataFrame([features])
    
    # Добавляем отсутствующие признаки
    for col in train_features:
        if col not in df_features.columns:
            df_features[col] = 0
    
    # Приводим к правильному порядку
    df_features = df_features[train_features]
    df_features = df_features.fillna(0)
    
    # Предсказываем
    proba = model.predict_proba(df_features)[0]
    pred = model.predict(df_features)[0]
    
    return {
        'is_ai': bool(pred == 1),
        'probability_ai': float(proba[1]),
        'probability_human': float(proba[0]),
        'confidence': float(max(proba))
    }

@app.route('/')
def index():
    """Главная страница"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """API для предсказания"""
    data = request.get_json()
    text = data.get('text', '')
    
    if not text or len(text.strip()) < 20:
        return jsonify({
            'error': 'Текст слишком короткий. Введите минимум 20 символов.',
            'is_ai': None
        }), 400
    
    try:
        result = predict_text(text)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e), 'is_ai': None}), 500

@app.route('/health')
def health():
    """Проверка работоспособности"""
    return jsonify({'status': 'ok', 'model_loaded': model is not None})

if __name__ == '__main__':
    load_model()
    print("\n" + "=" * 50)
    print("🚀 Запуск веб-приложения...")
    print("   Откройте в браузере: http://127.0.0.1:5000")
    print("=" * 50)
    app.run(debug=True, host='0.0.0.0', port=5000)