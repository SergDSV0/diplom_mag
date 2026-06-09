# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False

def analyze_dataset(csv_path):
    """
    Анализ датасета для дипломной работы
    """
    print("=" * 60)
    print(f"АНАЛИЗ ДАТАСЕТА: {os.path.basename(csv_path)}")
    print("=" * 60)
    
    # Загрузка
    df = pd.read_csv(csv_path)
    print(f"\n📄 Всего записей: {len(df)}")
    print(f"📋 Колонки: {df.columns.tolist()}")
    
    # Определяем колонку с текстом
    text_col = None
    for col in ['generated_text', 'text', 'content']:
        if col in df.columns:
            text_col = col
            break
    
    if text_col is None:
        print("⚠️ Колонка с текстом не найдена")
        return
    
    # Длины текстов
    df['length'] = df[text_col].astype(str).str.len()
    print(f"\n📏 ДЛИНЫ ТЕКСТОВ:")
    print(f"   Средняя: {df['length'].mean():.0f} символов")
    print(f"   Медиана: {df['length'].median():.0f}")
    print(f"   Минимум: {df['length'].min()}")
    print(f"   Максимум: {df['length'].max()}")
    
    # Распределение классов
    if 'label' in df.columns:
        print(f"\n📊 КЛАССЫ:")
        print(f"   Human (0): {(df['label']==0).sum()} ({100*(df['label']==0).sum()/len(df):.1f}%)")
        print(f"   AI (1): {(df['label']==1).sum()} ({100*(df['label']==1).sum()/len(df):.1f}%)")
        
        for label in [0, 1]:
            name = "Human" if label == 0 else "AI"
            subset = df[df['label'] == label]
            if len(subset) > 0:
                print(f"   {name}: средняя длина {subset['length'].mean():.0f} символов")
    
    # Категории
    if 'category' in df.columns:
        print(f"\n📂 КАТЕГОРИИ (AI-тексты):")
        ai_cats = df[df['label']==1]['category'].value_counts() if 'label' in df.columns else df['category'].value_counts()
        for cat, count in ai_cats.head(10).items():
            print(f"   {cat}: {count}")
    
    # Температуры (для AI-текстов)
    if 'temperature' in df.columns:
        print(f"\n🌡 ТЕМПЕРАТУРЫ:")
        for temp, count in df['temperature'].value_counts().sort_index().items():
            print(f"   temp={temp}: {count} текстов")
    
    print("\n" + "=" * 60)
    print("ПОСТРОЕНИЕ ГРАФИКОВ...")
    print("=" * 60)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Распределение классов (пирог)
    if 'label' in df.columns:
        ax1 = axes[0, 0]
        sizes = [(df['label']==0).sum(), (df['label']==1).sum()]
        ax1.pie(sizes, labels=['Human', 'AI'], colors=['green', 'red'], autopct='%1.0f%%')
        ax1.set_title('Распределение классов', fontsize=12)
    
    # 2. Гистограмма длин
    ax2 = axes[0, 1]
    if 'label' in df.columns:
        for label, color, name in [(0, 'green', 'Human'), (1, 'red', 'AI')]:
            subset = df[df['label'] == label]
            if len(subset) > 0:
                ax2.hist(subset['length'], bins=30, alpha=0.5, color=color, label=name)
    else:
        ax2.hist(df['length'], bins=30, color='blue', alpha=0.7)
    ax2.set_xlabel('Длина (символы)')
    ax2.set_ylabel('Частота')
    ax2.set_title('Распределение длин текстов', fontsize=12)
    ax2.legend()
    
    # 3. Ящик с усами
    ax3 = axes[1, 0]
    if 'label' in df.columns:
        data = [df[df['label']==0]['length'].values, df[df['label']==1]['length'].values]
        ax3.boxplot(data, labels=['Human', 'AI'])
    else:
        ax3.boxplot(df['length'].values)
        ax3.set_xticklabels(['Все тексты'])
    ax3.set_ylabel('Длина (символы)')
    ax3.set_title('Разброс длин (box plot)', fontsize=12)
    
    # 4. Категории
    ax4 = axes[1, 1]
    if 'category' in df.columns:
        cats = df['category'].value_counts()
        ax4.barh(cats.index, cats.values, color='coral')
        ax4.set_xlabel('Количество')
        ax4.set_title('Распределение по категориям', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('dataset_analysis.png', dpi=150, bbox_inches='tight')
    print("\n✅ Сохранено: dataset_analysis.png")
    plt.show()
    
    return df

# ============ ЗАПУСК ============
if __name__ == "__main__":
    # Замените на путь к вашему файлу
    csv_file = "full_dataset_2000.csv"
    
    if os.path.exists(csv_file):
        df = analyze_dataset(csv_file)
    else:
        print(f"Файл {csv_file} не найден")
        print("Доступные CSV-файлы:")
        for f in os.listdir('.'):
            if f.endswith('.csv'):
                print(f"  - {f}")