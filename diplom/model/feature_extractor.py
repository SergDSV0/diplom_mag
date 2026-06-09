# -*- coding: utf-8 -*-
import re
import math
import numpy as np
from collections import Counter

class FeatureExtractor:
    """Извлечение признаков из текста (те же, что при обучении)"""
    
    def __init__(self):
        self.stopwords = set([
            'и', 'в', 'во', 'не', 'что', 'на', 'я', 'с', 'со', 'как', 'а', 'то', 'все', 'она',
            'так', 'его', 'но', 'да', 'ты', 'к', 'уж', 'ее', 'бы', 'еще', 'только', 'уже', 'вот',
            'это', 'без', 'было', 'вот', 'всего', 'всех', 'вы', 'где', 'даже', 'для', 'до',
            'если', 'есть', 'еще', 'за', 'здесь', 'из', 'или', 'когда', 'кто', 'ли', 'лучше',
            'меня', 'мне', 'много', 'мы', 'над', 'него', 'нет', 'них', 'о', 'об', 'один', 'она',
            'они', 'оно', 'после', 'потом', 'раз', 'сам', 'свой', 'себя', 'сказал', 'та', 'также',
            'такой', 'там', 'тебя', 'тем', 'теперь', 'то', 'тогда', 'того', 'тоже', 'том', 'тот',
            'три', 'у', 'хотя', 'чего', 'человек', 'чем', 'чтобы', 'эта', 'эти', 'этого', 'этой'
        ])
    
    def _calculate_msttr(self, words, segment_size=50):
        if len(words) < segment_size:
            return len(set(words)) / len(words) if words else 0
        tt_ratios = []
        for i in range(0, len(words) - segment_size + 1, segment_size):
            segment = words[i:i+segment_size]
            tt_ratios.append(len(set(segment)) / segment_size)
        return np.mean(tt_ratios) if tt_ratios else 0
    
    def extract_all_features(self, text):
        """Извлечение всех 49 признаков"""
        features = {}
        
        # Базовые признаки
        features['char_count'] = len(text)
        
        # Лексические признаки
        words = re.findall(r'\b[а-яА-ЯёЁ]+\b', text.lower())
        word_count = len(words)
        unique_words = len(set(words))
        
        features['word_count'] = word_count
        features['unique_words'] = unique_words
        features['ttr'] = unique_words / word_count if word_count > 0 else 0
        features['msttr'] = self._calculate_msttr(words)
        
        # Hapax ratio
        if words:
            freq = Counter(words)
            hapax = sum(1 for f in freq.values() if f == 1)
            features['hapax_ratio'] = hapax / word_count
        else:
            features['hapax_ratio'] = 0
        
        # Стоп-слова
        stopword_count = sum(1 for w in words if w in self.stopwords)
        features['stopword_ratio'] = stopword_count / word_count if word_count > 0 else 0
        
        # Синтаксические признаки
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        sent_lengths = [len(re.findall(r'\b[а-яА-ЯёЁ]+\b', s)) for s in sentences]
        
        if sentences:
            features['sentence_count'] = len(sentences)
            features['avg_sentence_len'] = np.mean(sent_lengths)
            features['std_sentence_len'] = np.std(sent_lengths)
            features['short_sent_ratio'] = sum(1 for l in sent_lengths if l < 5) / len(sentences)
            features['long_sent_ratio'] = sum(1 for l in sent_lengths if l > 25) / len(sentences)
        else:
            features['sentence_count'] = 1
            features['avg_sentence_len'] = 0
            features['std_sentence_len'] = 0
            features['short_sent_ratio'] = 0
            features['long_sent_ratio'] = 0
        
        # Символьные n-граммы
        chars = text.lower()
        for n in [2, 3, 4]:
            ngrams = [chars[i:i+n] for i in range(len(chars)-n+1)]
            if ngrams:
                freq = Counter(ngrams)
                features[f'char_ngram_{n}_unique_ratio'] = len(freq) / len(ngrams)
                probs = [count/len(ngrams) for count in freq.values()]
                features[f'char_ngram_{n}_entropy'] = -sum(p * math.log2(p) for p in probs)
            else:
                features[f'char_ngram_{n}_unique_ratio'] = 0
                features[f'char_ngram_{n}_entropy'] = 0
        
        # Пунктуация
        punct_marks = ['.', ',', '!', '?', ';', ':', '—', '-', '"', "'", '(', ')', '«', '»']
        total_chars = len(text)
        for punct in punct_marks:
            count = text.count(punct)
            features[f'punct_{punct}_count'] = count
            features[f'punct_{punct}_norm'] = count / total_chars if total_chars > 0 else 0
        
        # Метрики разнообразия
        if len(words) >= 10:
            freq = Counter(words)
            probs = [count/word_count for count in freq.values()]
            features['brunet_index'] = (unique_words ** 0.165) / (word_count ** 0.4)
            features['simpson_index'] = sum(p**2 for p in probs)
            features['shannon_entropy'] = -sum(p * math.log2(p) for p in probs)
        else:
            features['brunet_index'] = 0
            features['simpson_index'] = 1.0
            features['shannon_entropy'] = 0
        
        return features