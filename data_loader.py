"""
data_loader.py - load and preprocess hotel reviews
"""
import pandas as pd
import numpy as np
import re
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))
from cfg import *

import warnings
warnings.filterwarnings("ignore")


def clean_text(text):
    """basic text cleaning"""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def load_data():
    """load hotel review data, return processed df"""
    print(f"Loading data from: {DATA_FILE}")
    df = pd.read_csv(DATA_FILE)
    print(f"  Raw rows: {len(df)}, cols: {list(df.columns)}")

    # keep relevant cols
    keep = ['reviews.text', 'reviews.rating', 'reviews.date', 'city', 'country', 'categories', 'name']
    existing = [c for c in keep if c in df.columns]
    df = df[existing].copy()

    # drop rows missing text or rating
    df = df.dropna(subset=['reviews.text', 'reviews.rating'])
    df['reviews.rating'] = df['reviews.rating'].astype(float).clip(1, 5)

    # clean text
    df['clean_text'] = df['reviews.text'].apply(clean_text)

    # remove empty texts
    df = df[df['clean_text'].str.len() > 20].reset_index(drop=True)

    # sentiment label from rating: >3 pos, 3 neu, <3 neg
    df['sentiment'] = df['reviews.rating'].apply(
        lambda x: 2 if x > 3 else (0 if x < 3 else 1)
    )

    # parse date and create time index
    df['date'] = pd.to_datetime(df['reviews.date'], errors='coerce')
    df = df.dropna(subset=['date'])
    df = df.sort_values('date').reset_index(drop=True)

    if TIME_WINDOW == 'month':
        df['time_idx'] = df['date'].dt.to_period('M').astype(str)
    else:
        df['time_idx'] = df['date'].dt.to_period('Q').astype(str)

    # unique time periods
    time_periods = sorted(df['time_idx'].unique())
    time_map = {t: i for i, t in enumerate(time_periods)}
    df['t'] = df['time_idx'].map(time_map)
    T = len(time_periods)

    # metadata encoding: fill NaN
    df['city'] = df['city'].fillna('unknown')
    df['country'] = df['country'].fillna('unknown')
    df['categories'] = df['categories'].fillna('unknown')

    # sentiment distribution
    sent_dist = df['sentiment'].value_counts().to_dict()
    print(f"  After cleaning: {len(df)} rows")
    print(f"  Sentiment distribution: {sent_dist}")
    print(f"  Time periods: {T} ({time_periods[0]} to {time_periods[-1]})")

    # save processed
    df.to_csv(os.path.join(PROC_DIR, "processed_data.csv"), index=False)
    print(f"  Saved to {PROC_DIR}/processed_data.csv")

    return df, time_periods, time_map


def build_vocab(texts, max_vocab=MAX_VOCAB, min_df=MIN_DF, max_df_ratio=MAX_DF_RATIO):
    """build vocabulary from texts"""
    from sklearn.feature_extraction.text import CountVectorizer
    vec = CountVectorizer(max_features=max_vocab, min_df=min_df, max_df=max_df_ratio)
    vec.fit(texts)
    vocab = vec.vocabulary_
    id2word = {v: k for k, v in vocab.items()}
    print(f"  Vocabulary size: {len(vocab)}")
    return vocab, id2word, vec


if __name__ == "__main__":
    os.makedirs(PROC_DIR, exist_ok=True)
    df, periods, tmap = load_data()
    vocab, id2word, vec = build_vocab(df['clean_text'].tolist())
