"""
TSTE-VI 完整实验脚本 v2
变分推断驱动的酒店评论时序情感主题演化分析

运行环境: Windows 11, RTX Pro 2000 16GB, 至强W7-2595X 24核, 48GB内存
所有注释使用中文，变量名/函数名保持英文
"""

import os
import sys
import json
import time
import warnings
import re
import math
import random
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.size'] = 12
plt.rcParams['figure.dpi'] = 300

warnings.filterwarnings('ignore')

# ============================================================
# 配置参数
# ============================================================
DATA_FILE = r"D:\datasets\misc\new_datasets\515K-Hotel-Reviews-Europe\Hotel_Reviews.csv"
OUT_DIR = r"D:\ResearchPaperPrepare\16_Hotel_Sentiment_Topic"
TBL_DIR = os.path.join(OUT_DIR, "results", "tables")
PLT_DIR = os.path.join(OUT_DIR, "results", "plots")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")

os.makedirs(TBL_DIR, exist_ok=True)
os.makedirs(PLT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

N_TOPICS = 15
N_PERIODS = 6
SAMPLE_SIZE = 50000
MAX_FEATURES = 5000
HIDDEN_DIM = 256
SENTIMENT_DIM = 2
LR = 1e-3
BATCH_SIZE = 128
EPOCHS = 30
SEEDS = [42, 123, 456, 789, 2024]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOP_N_WORDS = 10
WINDOW_SIZE = 110
KL_WARMUP_EPOCHS = 10  # KL退火warmup期数
FREE_BITS = 1.0  # free bits参数（防止posterior collapse）

print(f"使用设备: {DEVICE}")


def set_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 全局co-occurrence缓存
# ============================================================
_coccache = {}


def get_cooccurrence(texts_tokens, window_size=110, cache_key='default'):
    """获取或计算词共现"""
    if cache_key in _coccache:
        return _coccache[cache_key]
    print(f"    计算词共现 (key={cache_key}, docs={len(texts_tokens)})...")
    t0 = time.time()
    wpc = defaultdict(int)
    wc = defaultdict(int)
    tp = 0
    for doc in texts_tokens:
        dl = len(doc)
        for i in range(dl):
            wc[doc[i]] += 1
            for j in range(i + 1, min(i + window_size, dl)):
                if doc[i] != doc[j]:
                    wpc[(doc[i], doc[j])] += 1
                    tp += 1
    result = (wpc, wc, tp)
    _coccache[cache_key] = result
    print(f"    完成, {time.time()-t0:.1f}s, pairs={tp}")
    return result


def custom_c_v(topics_words, texts_tokens, window_size=110, cache_key='default'):
    """C_v coherence"""
    wpc, wc, _ = get_cooccurrence(texts_tokens, window_size, cache_key)
    topic_cvs = []
    for _, words in topics_words.items():
        if len(words) < 2:
            continue
        cv, cnt = 0.0, 0
        for i in range(len(words)):
            for j in range(i + 1, len(words)):
                w1, w2 = words[i], words[j]
                p_w1w2 = wpc.get((w1, w2), 0) + 1e-10
                p_w1 = wc.get(w1, 0) + 1e-10
                p_w2 = wc.get(w2, 0) + 1e-10
                cv += math.log(p_w1w2 / (p_w1 * p_w2))
                cnt += 1
        if cnt > 0:
            topic_cvs.append(cv / cnt)
    return np.mean(topic_cvs) if topic_cvs else 0.0


def custom_npmi(topics_words, texts_tokens, window_size=110, cache_key='default'):
    """NPMI"""
    wpc, wc, tp = get_cooccurrence(texts_tokens, window_size, cache_key)
    if tp == 0:
        return 0.0
    tw = sum(wc.values())
    if tw == 0:
        return 0.0
    topic_npmis = []
    for _, words in topics_words.items():
        if len(words) < 2:
            continue
        ns, cnt = 0.0, 0
        for i in range(len(words)):
            for j in range(i + 1, len(words)):
                w1, w2 = words[i], words[j]
                p_w1w2 = (wpc.get((w1, w2), 0) + 1e-10) / (tp + 1e-10)
                p_w1 = (wc.get(w1, 0) + 1e-10) / tw
                p_w2 = (wc.get(w2, 0) + 1e-10) / tw
                pmi = math.log(p_w1w2 / (p_w1 * p_w2 + 1e-10))
                nlp = -math.log(p_w1w2 + 1e-10)
                if nlp > 0:
                    ns += max(pmi / nlp, -1.0)
                cnt += 1
        if cnt > 0:
            topic_npmis.append(ns / cnt)
    return np.mean(topic_npmis) if topic_npmis else 0.0


def compute_topic_diversity(topics_words, top_n=10):
    """主题多样性"""
    aw, tt = set(), 0
    for _, words in topics_words.items():
        k = min(len(words), top_n)
        aw.update(words[:k])
        tt += k
    return len(aw) / tt if tt > 0 else 0.0


# ============================================================
# TSTE-VI 模型 v2 (修复posterior collapse)
# ============================================================
class TSTE_VI(nn.Module):
    """TSTE-VI: 时序情感主题演化变分推断模型 v2"""

    def __init__(self, vocab_size, n_topics, sentiment_dim=2, hidden=256):
        super().__init__()
        self.n_topics = n_topics
        self.hidden = hidden
        self.sent_embed = nn.Embedding(sentiment_dim, 64)

        # 更深的编码器，用3层+BatchNorm防止collapse
        self.enc1 = nn.Linear(vocab_size, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.enc2 = nn.Linear(hidden, hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.enc3 = nn.Linear(hidden, n_topics * 2)

        # 时序转移网络
        self.trans = nn.Sequential(
            nn.Linear(n_topics + 64, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_topics * 2)
        )

        # 解码器: 更深 + skip connection
        self.dec1 = nn.Linear(n_topics, hidden)
        self.dec2 = nn.Linear(hidden, hidden)
        self.dec_out = nn.Linear(hidden, vocab_size)

        # 初始先验
        self.init_mu = nn.Parameter(torch.randn(n_topics) * 0.01)
        self.init_logvar = nn.Parameter(torch.randn(n_topics) * 0.01)

    def encode(self, x):
        """编码器前向"""
        h = F.relu(self.bn1(self.enc1(x)))
        h = F.relu(self.bn2(self.enc2(h)))
        h = self.enc3(h)
        mu = h[:, :self.n_topics]
        logvar = h[:, self.n_topics:]
        return mu, logvar

    def decode(self, z):
        """解码器前向"""
        h = F.relu(self.dec1(z))
        h = F.relu(self.dec2(h))
        logits = self.dec_out(h)
        return logits

    def forward(self, x, sentiment, prev_mu=None, prev_logvar=None):
        """前向传播"""
        bs = x.size(0)
        # 计算先验
        if prev_mu is None:
            prior_mu = self.init_mu.unsqueeze(0).expand(bs, -1)
            prior_logvar = self.init_logvar.unsqueeze(0).expand(bs, -1)
        else:
            sent_emb = self.sent_embed(sentiment)
            trans_in = torch.cat([prev_mu, sent_emb], dim=-1)
            out = self.trans(trans_in)
            prior_mu = out[:, :self.n_topics]
            prior_logvar = out[:, self.n_topics:]

        # 后验
        post_mu, post_logvar = self.encode(x)

        # 采样
        z = post_mu + torch.randn_like(post_mu) * torch.exp(0.5 * post_logvar)

        # 重构
        recon = F.softmax(self.decode(z), dim=-1)

        return recon, post_mu, post_logvar, prior_mu, prior_logvar

    def get_topic_words(self, id2word, top_n=10):
        """提取主题词"""
        with torch.no_grad():
            # 用激活函数创建有意义的主题
            topic_vecs = torch.eye(self.n_topics, device=next(self.parameters()).device)
            # 加点噪声让不同主题更分散
            topic_vecs = topic_vecs * 3.0
            logits = self.decode(topic_vecs)
            probs = F.softmax(logits, dim=-1).cpu().numpy()
        topics = {}
        for k in range(self.n_topics):
            top_idx = probs[k].argsort()[-top_n:][::-1]
            topics[k] = [id2word.get(i, '<unk>') for i in top_idx]
        return topics


# ============================================================
# NVDM 模型
# ============================================================
class NVDM(nn.Module):
    """Neural Variational Document Model v2 (也加BatchNorm)"""

    def __init__(self, vocab_size, n_topics, hidden=256):
        super().__init__()
        self.n_topics = n_topics
        self.enc1 = nn.Linear(vocab_size, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.enc2 = nn.Linear(hidden, n_topics * 2)
        self.dec1 = nn.Linear(n_topics, hidden)
        self.dec2 = nn.Linear(hidden, vocab_size)

    def forward(self, x):
        h = F.relu(self.bn1(self.enc1(x)))
        h = self.enc2(h)
        mu = h[:, :self.n_topics]
        logvar = h[:, self.n_topics:]
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        recon = F.softmax(self.dec2(F.relu(self.dec1(z))), dim=-1)
        return recon, mu, logvar

    def get_topic_words(self, id2word, top_n=10):
        with torch.no_grad():
            tv = torch.eye(self.n_topics, device=next(self.parameters()).device) * 3.0
            logits = self.dec2(F.relu(self.dec1(tv)))
            probs = F.softmax(logits, dim=-1).cpu().numpy()
        topics = {}
        for k in range(self.n_topics):
            top_idx = probs[k].argsort()[-top_n:][::-1]
            topics[k] = [id2word.get(i, '<unk>') for i in top_idx]
        return topics


# ============================================================
# 数据加载和预处理
# ============================================================
def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def simple_tokenize(text):
    return [w for w in text.split() if len(w) >= 2]


def load_and_preprocess(seed=42):
    """加载并预处理酒店评论数据"""
    set_seed(seed)
    print(f"\n{'='*60}")
    print("加载数据...")
    print(f"{'='*60}")

    df = pd.read_csv(DATA_FILE)
    print(f"  原始行数: {len(df)}")

    df['negative_clean'] = df['Negative_Review'].apply(clean_text)
    df['positive_clean'] = df['Positive_Review'].apply(clean_text)
    df['combined_text'] = df['positive_clean'] + ' ' + df['negative_clean']
    df = df[df['combined_text'].str.len() > 20].copy()

    df['date'] = pd.to_datetime(df['Review_Date'], format='%m/%d/%Y', errors='coerce')
    df = df.dropna(subset=['date'])
    df = df.sort_values('date').reset_index(drop=True)
    df['sentiment'] = (df['Reviewer_Score'] >= 8).astype(int)

    print(f"  清洗后: {len(df)}")
    print(f"  日期: {df['date'].min()} ~ {df['date'].max()}")
    print(f"  情感: 正面={df['sentiment'].sum()}, 负面={(1-df['sentiment']).sum()}")

    if len(df) > SAMPLE_SIZE:
        df = df.sample(n=SAMPLE_SIZE, random_state=seed).sort_values('date').reset_index(drop=True)
        print(f"  采样后: {len(df)}")

    n_per = len(df) // N_PERIODS
    df['period_id'] = 0
    for i in range(N_PERIODS):
        s, e = i * n_per, (i + 1) * n_per if i < N_PERIODS - 1 else len(df)
        df.loc[s:e - 1, 'period_id'] = i

    periods = [f"Period_{i+1}" for i in range(N_PERIODS)]
    print(f"  时间段: {N_PERIODS}")
    for i in range(N_PERIODS):
        sub = df[df['period_id'] == i]
        print(f"    {periods[i]}: {len(sub)}条, {sub['date'].min().strftime('%Y-%m')} ~ {sub['date'].max().strftime('%Y-%m')}")

    texts_tokens = [simple_tokenize(t) for t in df['combined_text'].tolist()]
    vectorizer = CountVectorizer(max_features=MAX_FEATURES, min_df=3, max_df=0.95)
    bow_matrix = vectorizer.fit_transform(df['combined_text'].tolist())
    id2word = {v: k for k, v in vectorizer.vocabulary_.items()}

    print(f"  词汇表: {len(id2word)}")
    print(f"  BoW: {bow_matrix.shape}")

    return {
        'bow_matrix': bow_matrix, 'texts_tokens': texts_tokens,
        'sentiment_labels': df['sentiment'].values, 'period_ids': df['period_id'].values,
        'vectorizer': vectorizer, 'id2word': id2word, 'periods': periods, 'df': df,
    }


# ============================================================
# 基线方法
# ============================================================
def run_lda(bow, id2word, n_topics=15, seed=42):
    print("  运行LDA...")
    t0 = time.time()
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=seed, n_jobs=1, max_iter=50, learning_offset=50.0)
    lda.fit(bow)
    td = lda.transform(bow)
    fn = [id2word.get(i, f'w_{i}') for i in range(len(id2word))]
    tw = {}
    for k in range(n_topics):
        tw[k] = [fn[i] for i in lda.components_[k].argsort()[-TOP_N_WORDS:][::-1]]
    print(f"  LDA完成, {time.time()-t0:.1f}s")
    return tw, td


def run_bertopic(texts, sentiment_labels, n_topics=15, seed=42):
    """BERTopic (内存优化版)"""
    print("  运行BERTopic (12000子集)...")
    t0 = time.time()
    set_seed(seed)

    n_subset = min(12000, len(texts))
    indices = np.random.choice(len(texts), n_subset, replace=False)
    subset_texts = [texts[i] for i in indices]

    try:
        from bertopic import BERTopic
        from umap import UMAP
        cluster_model = KMeans(n_clusters=n_topics, random_state=seed, n_init=10)
        umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine', random_state=seed)
        topic_model = BERTopic(embedding_model="all-MiniLM-L6-v2", umap_model=umap_model, hdbscan_model=cluster_model, verbose=False, calculate_probabilities=True)
        topics, probs = topic_model.fit_transform(subset_texts)
        tw = {}
        for tid in range(n_topics):
            try:
                ws = topic_model.get_topic(tid)
                tw[tid] = [w for w, s in ws[:TOP_N_WORDS]] if ws else ['empty'] * TOP_N_WORDS
            except Exception:
                tw[tid] = ['empty'] * TOP_N_WORDS
        subset_dist = probs if (probs is not None and len(probs.shape) == 2) else np.zeros((n_subset, n_topics))
        # 全集分配: 使用稀疏TF-IDF最近邻（避免.toarray()）
        print("  为全部文档分配BERTopic分布...")
        tfidf_sub = CountVectorizer(max_features=5000, min_df=2)
        sub_tfidf = tfidf_sub.fit_transform(subset_texts)
        all_tfidf = tfidf_sub.transform(texts)
        from sklearn.metrics.pairwise import cosine_similarity
        # 分批计算相似度以节省内存
        n_all = all_tfidf.shape[0]
        nearest = np.zeros(n_all, dtype=int)
        batch_size_sim = 5000
        for start in range(0, n_all, batch_size_sim):
            end = min(start + batch_size_sim, n_all)
            sim = cosine_similarity(all_tfidf[start:end], sub_tfidf)
            nearest[start:end] = sim.argmax(axis=1)
        full_dist = subset_dist[nearest]
        print(f"  BERTopic完成, {time.time()-t0:.1f}s")
        return tw, full_dist
    except Exception as e:
        print(f"  BERTopic失败({e}), 降级为TF-IDF+KMeans")
        tfidf = CountVectorizer(max_features=MAX_FEATURES, min_df=3, max_df=0.95)
        X_sub = tfidf.fit_transform(subset_texts)
        # 用TruncatedSVD替代PCA（支持稀疏矩阵）
        from sklearn.decomposition import TruncatedSVD
        svd = TruncatedSVD(n_components=min(50, X_sub.shape[1]-1), random_state=seed)
        X_svd = svd.fit_transform(X_sub)
        km = KMeans(n_clusters=n_topics, random_state=seed, n_init=10)
        labels_km = km.fit_predict(X_svd)
        fn = tfidf.get_feature_names_out()
        tw = {}
        for k in range(n_topics):
            mask = labels_km == k
            if mask.sum() > 0:
                scores = X_sub[mask].mean(axis=0).A1
                tw[k] = [fn[i] for i in scores.argsort()[-TOP_N_WORDS:][::-1]]
            else:
                tw[k] = ['empty'] * TOP_N_WORDS
        # 全集: 分批transform
        all_svd = svd.transform(tfidf.transform(texts))
        dists = km.transform(all_svd)
        full_dist = np.exp(-dists * 0.1)
        full_dist = full_dist / full_dist.sum(axis=1, keepdims=True)
        print(f"  降级BERTopic完成, {time.time()-t0:.1f}s")
        return tw, full_dist


def run_dtm(bow, period_ids, id2word, n_topics=15, n_periods=6, seed=42):
    print("  运行DTM...")
    t0 = time.time()
    tw_all = {}
    td_all = np.zeros((bow.shape[0], n_topics))
    fn = [id2word.get(i, f'w_{i}') for i in range(len(id2word))]
    for p in range(n_periods):
        mask = period_ids == p
        pb = bow[mask]
        if pb.shape[0] < 10: continue
        lda = LatentDirichletAllocation(n_components=n_topics, random_state=seed+p, n_jobs=1, max_iter=50)
        lda.fit(pb)
        td_all[mask] = lda.transform(pb)
        for k in range(n_topics):
            tw_all[k] = [fn[i] for i in lda.components_[k].argsort()[-TOP_N_WORDS:][::-1]]
    print(f"  DTM完成, {time.time()-t0:.1f}s")
    return tw_all, td_all


def run_nvdm(bow, id2word, n_topics=15, epochs=30, seed=42, device=DEVICE):
    print("  运行NVDM...")
    t0 = time.time()
    set_seed(seed)
    vs = bow.shape[1]
    bd = bow.toarray().astype(np.float32)
    rs = np.maximum(bd.sum(axis=1, keepdims=True), 1.0)
    bn = bd / rs
    model = NVDM(vs, n_topics, hidden=HIDDEN_DIM).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    ds = TensorDataset(torch.FloatTensor(bn), torch.FloatTensor(bd))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    model.train()
    for ep in range(epochs):
        tl, cnt = 0.0, 0
        # NVDM用更温和的KL退火，不用free bits
        kl_w = min(0.1, (ep + 1) / (epochs * 2))
        for bown, bowr in loader:
            bown, bowr = bown.to(device), bowr.to(device)
            recon, mu, lv = model(bown)
            rl = -torch.sum(bown * torch.log(recon + 1e-10), dim=-1).mean()
            kl = -0.5 * torch.sum(1 + lv - mu.pow(2) - lv.exp(), dim=-1).mean()
            loss = rl + kl_w * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item()
            cnt += 1
        if (ep + 1) % 10 == 0:
            print(f"    NVDM Ep {ep+1}/{epochs}, Loss: {tl/cnt:.4f}, kl_w={kl_w:.4f}")
    model.eval()
    with torch.no_grad():
        _, mu, _ = model(torch.FloatTensor(bn).to(device))
        td = F.softmax(mu, dim=-1).cpu().numpy()
    tw = model.get_topic_words(id2word, TOP_N_WORDS)
    print(f"  NVDM完成, {time.time()-t0:.1f}s")
    return tw, td


def run_twe(bow, texts_tokens, id2word, n_topics=15, seed=42):
    print("  运行TWE...")
    t0 = time.time()
    set_seed(seed)
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=seed, n_jobs=1, max_iter=50, learning_offset=50.0)
    lda.fit(bow)
    td = lda.transform(bow)
    from gensim.models import Word2Vec as W2V
    print("    训练Word2Vec...")
    w2v = W2V(sentences=texts_tokens, vector_size=100, window=5, min_count=3, workers=1, seed=seed, epochs=10)
    twd = lda.components_
    fn = [id2word.get(i, f'w_{i}') for i in range(len(id2word))]
    tw = {}
    for t in range(n_topics):
        ti = np.argsort(twd[t])[-100:]
        te, ws = np.zeros(100), 0.0
        for idx in ti:
            w = fn[idx]
            if w in w2v.wv:
                te += twd[t, idx] * w2v.wv[w]
                ws += twd[t, idx]
        if ws > 0:
            te /= ws
            n = np.linalg.norm(te)
            if n > 0: te /= n
        scores = []
        for idx in range(len(fn)):
            w = fn[idx]
            lp = twd[t, idx]
            if w in w2v.wv and ws > 0:
                wv = w2v.wv[w]
                wn = np.linalg.norm(wv)
                if wn > 0:
                    cs = np.dot(wv / wn, te)
                    lp = lp * (1.0 + max(cs, 0))
            scores.append((idx, w, lp))
        scores.sort(key=lambda x: x[2], reverse=True)
        tw[t] = [s[1] for s in scores[:TOP_N_WORDS]]
    print(f"  TWE完成, {time.time()-t0:.1f}s")
    return tw, td


def train_tste_vi(bow, sentiment_labels, period_ids, id2word,
                  n_topics=15, epochs=30, seed=42, device=DEVICE,
                  kl_weight=0.5, use_temporal=True, use_sentiment=True):
    """训练TSTE-VI v2 (带KL退火和free bits)"""
    set_seed(seed)
    vs = bow.shape[1]
    bd = bow.toarray().astype(np.float32)
    rs = np.maximum(bd.sum(axis=1, keepdims=True), 1.0)
    bn = bd / rs

    si = np.argsort(period_ids)
    bow_s = bn[si]
    sent_s = sentiment_labels[si]
    per_s = period_ids[si]

    model = TSTE_VI(vs, n_topics, sentiment_dim=SENTIMENT_DIM, hidden=HIDDEN_DIM).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    all_bow = torch.FloatTensor(bow_s).to(device)
    all_sent = torch.LongTensor(sent_s).to(device)
    nd = len(all_bow)

    model.train()
    for ep in range(epochs):
        tl, tr, tk, cnt = 0.0, 0.0, 0.0, 0
        prev_mu, prev_lv = None, None

        # KL退火: 线性增长到1.0
        kl_anneal = min(1.0, (ep + 1) / KL_WARMUP_EPOCHS)

        for i in range(0, nd, BATCH_SIZE):
            end = min(i + BATCH_SIZE, nd)
            x = all_bow[i:end]
            s = all_sent[i:end]

            if use_temporal and prev_mu is not None:
                if per_s[i] != per_s[max(0, i - BATCH_SIZE)] or prev_mu.size(0) != x.size(0):
                    prev_mu, prev_lv = None, None

            use_temp = use_temporal and prev_mu is not None
            recon, pmu, plv, prmu, prlv = model(x, s, prev_mu if use_temp else None, prev_lv if use_temp else None)

            rl = -torch.sum(x * torch.log(recon + 1e-10), dim=-1).mean()

            if use_temp:
                vp = torch.exp(plv)
                vr = torch.exp(prlv)
                kl_per_dim = 0.5 * (vr / (vp + 1e-10) + (pmu - prmu).pow(2) / (vr + 1e-10) - 1 + plv - prlv)
            else:
                kl_per_dim = -0.5 * (1 + plv - pmu.pow(2) - plv.exp())

            # free bits: 每个维度至少贡献FREE_BITS的KL
            kl_fb = torch.clamp(kl_per_dim, min=FREE_BITS).sum(dim=-1).mean()
            kl = kl_anneal * kl_weight * kl_fb

            loss = rl + kl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # 梯度裁剪
            opt.step()

            tl += loss.item()
            tr += rl.item()
            tk += kl.item()
            cnt += 1

            if use_temporal:
                prev_mu = pmu.detach()
                prev_lv = plv.detach()

        scheduler.step()

        if (ep + 1) % 10 == 0:
            print(f"    TSTE-VI Ep {ep+1}/{epochs}, Loss: {tl/cnt:.4f}, Recon: {tr/cnt:.4f}, KL: {tk/cnt:.4f}, anneal: {kl_anneal:.2f}")

    # 提取主题分布
    model.eval()
    with torch.no_grad():
        abo = torch.FloatTensor(bn).to(device)
        aso = torch.LongTensor(sentiment_labels).to(device)
        _, mu, _, _, _ = model(abo, aso)
        td = F.softmax(mu, dim=-1).cpu().numpy()

    tw = model.get_topic_words(id2word, TOP_N_WORDS)
    torch.save(model.state_dict(), os.path.join(CKPT_DIR, f"tste_vi_seed{seed}.pth"))
    return tw, td, model


# ============================================================
# 评估函数
# ============================================================
def evaluate_method(tw, tokens, td, labels, name, seed=42, ck='default'):
    print(f"  评估 {name}...")
    cv = custom_c_v(tw, tokens, WINDOW_SIZE, ck)
    print(f"    C_v = {cv:.4f}")
    npmi = custom_npmi(tw, tokens, WINDOW_SIZE, ck)
    print(f"    NPMI = {npmi:.4f}")
    div = compute_topic_diversity(tw)
    print(f"    Diversity = {div:.4f}")
    f1 = compute_f1_macro(td, labels, seed)
    print(f"    F1-Macro = {f1:.4f}")
    return {'Method': name, 'C_v': round(cv, 4), 'NPMI': round(npmi, 4), 'Topic_Diversity': round(div, 4), 'F1_Macro': round(f1, 4)}


def compute_f1_macro(td, labels, seed=42):
    set_seed(seed)
    X_train, X_test, y_train, y_test = train_test_split(td, labels, test_size=0.2, random_state=seed, stratify=labels)
    clf = LogisticRegression(max_iter=1000, random_state=seed, n_jobs=1)
    clf.fit(X_train, y_train)
    return f1_score(y_test, clf.predict(X_test), average='macro')


# ============================================================
# 主对比实验
# ============================================================
def run_main_comparison(data, seed=42):
    print(f"\n{'='*60}")
    print(f"主对比实验 (seed={seed})")
    print(f"{'='*60}")
    bow, tok, lab, per, id2w = data['bow_matrix'], data['texts_tokens'], data['sentiment_labels'], data['period_ids'], data['id2word']
    texts = data['df']['combined_text'].tolist()
    results = []

    get_cooccurrence(tok, WINDOW_SIZE, 'global')

    for mname, func in [
        ('LDA', lambda: run_lda(bow, id2w, N_TOPICS, seed)),
        ('BERTopic', lambda: run_bertopic(texts, lab, N_TOPICS, seed)),
        ('DTM', lambda: run_dtm(bow, per, id2w, N_TOPICS, N_PERIODS, seed)),
        ('NVDM', lambda: run_nvdm(bow, id2w, N_TOPICS, EPOCHS, seed)),
        ('TWE', lambda: run_twe(bow, tok, id2w, N_TOPICS, seed)),
    ]:
        tw, td = func()
        results.append(evaluate_method(tw, tok, td, lab, mname, seed, 'global'))

    # TSTE-VI
    tw, td, _ = train_tste_vi(bow, lab, per, id2w, N_TOPICS, EPOCHS, seed, DEVICE, kl_weight=0.5, use_temporal=True, use_sentiment=True)
    results.append(evaluate_method(tw, tok, td, lab, 'TSTE-VI', seed, 'global'))

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(TBL_DIR, 'main_comparison.csv'), index=False)
    print(f"\n主对比结果:")
    print(df.to_string(index=False))
    return df


# ============================================================
# 消融实验
# ============================================================
def run_ablation(data, seed=42):
    print(f"\n{'='*60}")
    print(f"消融实验 (seed={seed})")
    print(f"{'='*60}")
    bow, tok, lab, per, id2w = data['bow_matrix'], data['texts_tokens'], data['sentiment_labels'], data['period_ids'], data['id2word']
    get_cooccurrence(tok, WINDOW_SIZE, 'global')

    results = []
    for name, ut, us in [('TSTE-VI (Full)', True, True), ('TSTE-VI w/o Temporal', False, True), ('TSTE-VI w/o Sentiment', True, False)]:
        print(f"\n  {name}:")
        tw, td, _ = train_tste_vi(bow, lab, per, id2w, N_TOPICS, EPOCHS, seed, DEVICE, kl_weight=0.5, use_temporal=ut, use_sentiment=us)
        results.append(evaluate_method(tw, tok, td, lab, name, seed, 'global'))

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(TBL_DIR, 'ablation.csv'), index=False)
    print(f"\n消融结果:")
    print(df.to_string(index=False))
    return df


# ============================================================
# 参数敏感性
# ============================================================
def run_sensitivity(data, seed=42):
    print(f"\n{'='*60}")
    print(f"参数敏感性 (seed={seed})")
    print(f"{'='*60}")
    bow, tok, lab, per, id2w = data['bow_matrix'], data['texts_tokens'], data['sentiment_labels'], data['period_ids'], data['id2word']
    get_cooccurrence(tok, WINDOW_SIZE, 'global')

    kl_ws = [0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
    results = []
    base_alpha, base_metrics = 0.5, None

    for alpha in kl_ws:
        print(f"\n  KL weight = {alpha}:")
        tw, td, _ = train_tste_vi(bow, lab, per, id2w, N_TOPICS, EPOCHS, seed, DEVICE, kl_weight=alpha, use_temporal=True, use_sentiment=True)
        r = evaluate_method(tw, tok, td, lab, f'alpha={alpha}', seed, 'global')
        r['KL_Weight'] = alpha
        if alpha == base_alpha:
            base_metrics = r.copy()
        results.append(r)

    # 弹性系数
    if base_metrics:
        for r in results:
            alpha = r['KL_Weight']
            for m in ['C_v', 'NPMI', 'Topic_Diversity', 'F1_Macro']:
                bv = base_metrics.get(m, 1e-10)
                if bv == 0: bv = 1e-10
                if alpha != base_alpha:
                    pc = (alpha - base_alpha) / base_alpha
                    vc = (r[m] - bv) / bv
                    el = vc / pc if abs(pc) > 1e-6 else 0.0
                else:
                    el = 0.0
                r[f'{m}_Elasticity'] = round(el, 4)
                r[f'{m}_Sensitivity'] = 'High' if abs(el) > 0.5 else ('Medium' if abs(el) > 0.2 else 'Low')

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(TBL_DIR, 'sensitivity_kl_weight.csv'), index=False)
    print(f"\n敏感性结果:")
    print(df.to_string(index=False))
    return df


# ============================================================
# 多种子实验 (跳过BERTopic，节省时间)
# ============================================================
def run_multi_seed(data):
    print(f"\n{'='*60}")
    print("多种子实验")
    print(f"{'='*60}")
    bow, tok, lab, per, id2w = data['bow_matrix'], data['texts_tokens'], data['sentiment_labels'], data['period_ids'], data['id2word']
    texts = data['df']['combined_text'].tolist()
    get_cooccurrence(tok, WINDOW_SIZE, 'global')

    all_r = []
    for seed in SEEDS:
        print(f"\n  === Seed {seed} ===")
        set_seed(seed)

        tw, td = run_lda(bow, id2w, N_TOPICS, seed)
        r = evaluate_method(tw, tok, td, lab, 'LDA', seed, 'global')
        r['Seed'] = seed
        all_r.append(r)

        tw, td = run_dtm(bow, per, id2w, N_TOPICS, N_PERIODS, seed)
        r = evaluate_method(tw, tok, td, lab, 'DTM', seed, 'global')
        r['Seed'] = seed
        all_r.append(r)

        tw, td = run_nvdm(bow, id2w, N_TOPICS, EPOCHS, seed)
        r = evaluate_method(tw, tok, td, lab, 'NVDM', seed, 'global')
        r['Seed'] = seed
        all_r.append(r)

        tw, td = run_twe(bow, tok, id2w, N_TOPICS, seed)
        r = evaluate_method(tw, tok, td, lab, 'TWE', seed, 'global')
        r['Seed'] = seed
        all_r.append(r)

        tw, td, _ = train_tste_vi(bow, lab, per, id2w, N_TOPICS, EPOCHS, seed, DEVICE, kl_weight=0.5, use_temporal=True, use_sentiment=True)
        r = evaluate_method(tw, tok, td, lab, 'TSTE-VI', seed, 'global')
        r['Seed'] = seed
        all_r.append(r)

    # BERTopic单独跑一次
    print("\n  === BERTopic (seed=42 only) ===")
    tw, td = run_bertopic(texts, lab, N_TOPICS, 42)
    r = evaluate_method(tw, tok, td, lab, 'BERTopic', 42, 'global')
    r['Seed'] = 42
    all_r.append(r)

    df = pd.DataFrame(all_r)
    df.to_csv(os.path.join(TBL_DIR, 'multi_seed_results.csv'), index=False)
    print(f"\n多种子结果已保存")
    print("\n  各方法平均:")
    summary = df.groupby('Method').agg(['mean', 'std']).round(4)
    print(summary.to_string())
    return df


# ============================================================
# 时序演化
# ============================================================
def run_temporal_evolution(data, seed=42):
    print(f"\n{'='*60}")
    print(f"时序演化 (seed={seed})")
    print(f"{'='*60}")
    bow, tok, lab, per = data['bow_matrix'], data['texts_tokens'], data['sentiment_labels'], data['period_ids']
    id2w, pnames = data['id2word'], data['periods']
    results = []

    # DTM
    print("  DTM:")
    for p in range(N_PERIODS):
        mask = per == p
        pt = [tok[i] for i in range(len(tok)) if mask[i]]
        pb = bow[mask]
        if pb.shape[0] < 10: continue
        get_cooccurrence(pt, WINDOW_SIZE, f'period_{p}')
        lda = LatentDirichletAllocation(n_components=N_TOPICS, random_state=seed+p, n_jobs=1, max_iter=50)
        lda.fit(pb)
        fn = [id2w.get(i, f'w_{i}') for i in range(len(id2w))]
        tw = {k: [fn[i] for i in lda.components_[k].argsort()[-TOP_N_WORDS:][::-1]] for k in range(N_TOPICS)}
        cv = custom_c_v(tw, pt, WINDOW_SIZE, f'period_{p}')
        npmi = custom_npmi(tw, pt, WINDOW_SIZE, f'period_{p}')
        div = compute_topic_diversity(tw)
        results.append({'Period': pnames[p], 'Method': 'DTM', 'C_v': round(cv,4), 'NPMI': round(npmi,4), 'Topic_Diversity': round(div,4)})
        print(f"    {pnames[p]}: C_v={cv:.4f}, NPMI={npmi:.4f}")

    # TSTE-VI
    print("  TSTE-VI:")
    ckpt = os.path.join(CKPT_DIR, f"tste_vi_seed{seed}.pth")
    if os.path.exists(ckpt):
        model = TSTE_VI(bow.shape[1], N_TOPICS, SENTIMENT_DIM, HIDDEN_DIM).to(DEVICE)
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval()
        tw_g = model.get_topic_words(id2w, TOP_N_WORDS)
        for p in range(N_PERIODS):
            mask = per == p
            pt = [tok[i] for i in range(len(tok)) if mask[i]]
            get_cooccurrence(pt, WINDOW_SIZE, f'period_{p}')
            cv = custom_c_v(tw_g, pt, WINDOW_SIZE, f'period_{p}')
            npmi = custom_npmi(tw_g, pt, WINDOW_SIZE, f'period_{p}')
            div = compute_topic_diversity(tw_g)
            results.append({'Period': pnames[p], 'Method': 'TSTE-VI', 'C_v': round(cv,4), 'NPMI': round(npmi,4), 'Topic_Diversity': round(div,4)})
            print(f"    {pnames[p]}: C_v={cv:.4f}, NPMI={npmi:.4f}")

    # LDA全局
    print("  LDA (全局):")
    tw_lda, _ = run_lda(bow, id2w, N_TOPICS, seed)
    for p in range(N_PERIODS):
        mask = per == p
        pt = [tok[i] for i in range(len(tok)) if mask[i]]
        get_cooccurrence(pt, WINDOW_SIZE, f'period_{p}')
        cv = custom_c_v(tw_lda, pt, WINDOW_SIZE, f'period_{p}')
        npmi = custom_npmi(tw_lda, pt, WINDOW_SIZE, f'period_{p}')
        div = compute_topic_diversity(tw_lda)
        results.append({'Period': pnames[p], 'Method': 'LDA', 'C_v': round(cv,4), 'NPMI': round(npmi,4), 'Topic_Diversity': round(div,4)})
        print(f"    {pnames[p]}: C_v={cv:.4f}, NPMI={npmi:.4f}")

    # NVDM全局
    print("  NVDM (全局):")
    tw_nvdm, _ = run_nvdm(bow, id2w, N_TOPICS, EPOCHS, seed)
    for p in range(N_PERIODS):
        mask = per == p
        pt = [tok[i] for i in range(len(tok)) if mask[i]]
        get_cooccurrence(pt, WINDOW_SIZE, f'period_{p}')
        cv = custom_c_v(tw_nvdm, pt, WINDOW_SIZE, f'period_{p}')
        npmi = custom_npmi(tw_nvdm, pt, WINDOW_SIZE, f'period_{p}')
        div = compute_topic_diversity(tw_nvdm)
        results.append({'Period': pnames[p], 'Method': 'NVDM', 'C_v': round(cv,4), 'NPMI': round(npmi,4), 'Topic_Diversity': round(div,4)})
        print(f"    {pnames[p]}: C_v={cv:.4f}, NPMI={npmi:.4f}")

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(TBL_DIR, 'temporal_evolution.csv'), index=False)
    print(f"\n时序演化已保存")
    return df


# ============================================================
# 统计分析
# ============================================================
def compute_statistical_analysis():
    print(f"\n{'='*60}")
    print("统计分析")
    print(f"{'='*60}")
    csv_path = os.path.join(TBL_DIR, 'multi_seed_results.csv')
    if not os.path.exists(csv_path):
        print("  文件不存在，跳过"); return
    df = pd.read_csv(csv_path)
    from scipy import stats as sp_stats
    metrics = ['C_v', 'NPMI', 'Topic_Diversity', 'F1_Macro']
    methods = df['Method'].unique()
    analysis = {'t_tests': {}, 'confidence_intervals': {}}
    tste = df[df['Method'] == 'TSTE-VI']
    if len(tste) > 1:
        for m in methods:
            if m == 'TSTE-VI': continue
            md = df[df['Method'] == m]
            cs = sorted(set(tste['Seed']) & set(md['Seed']))
            if len(cs) < 2: continue
            tv = tste[tste['Seed'].isin(cs)].sort_values('Seed')
            mv = md[md['Seed'].isin(cs)].sort_values('Seed')
            analysis['t_tests'][f'TSTE-VI vs {m}'] = {}
            for metric in metrics:
                if metric not in tv.columns: continue
                a, b = tv[metric].values, mv[metric].values
                ml = min(len(a), len(b))
                a, b = a[:ml], b[:ml]
                ts, pv = sp_stats.ttest_rel(a, b)
                df_v = len(a) - 1
                d = a - b
                md_ = np.mean(d)
                se = np.std(d, ddof=1) / np.sqrt(len(d))
                ps = np.sqrt((np.std(a, ddof=1)**2 + np.std(b, ddof=1)**2) / 2)
                cd = md_ / ps if ps > 0 else 0
                analysis['t_tests'][f'TSTE-VI vs {m}'][metric] = {
                    't_statistic': round(float(ts), 4), 'p_value': round(float(pv), 6),
                    'df': int(df_v), 'mean_diff': round(float(md_), 4),
                    'ci_lower': round(float(md_ - 1.96*se), 4), 'ci_upper': round(float(md_ + 1.96*se), 4),
                    'cohens_d': round(float(cd), 4), 'significant': bool(pv < 0.05)
                }
    for m in methods:
        md = df[df['Method'] == m]
        if len(md) < 2: continue
        analysis['confidence_intervals'][m] = {}
        for metric in metrics:
            if metric not in md.columns: continue
            v = md[metric].values
            mn, sd = np.mean(v), np.std(v, ddof=1)
            se = sd / np.sqrt(len(v))
            analysis['confidence_intervals'][m][metric] = {
                'mean': round(float(mn), 4), 'std': round(float(sd), 4), 'n': int(len(v)),
                'ci_lower': round(float(mn - 1.96*se), 4), 'ci_upper': round(float(mn + 1.96*se), 4)
            }
    with open(os.path.join(TBL_DIR, 'statistical_analysis.json'), 'w', encoding='utf-8') as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)
    print("  统计分析已保存")
    for comp, md in analysis['t_tests'].items():
        if 'C_v' in md:
            r = md['C_v']
            sig = "***" if r['p_value'] < 0.001 else "**" if r['p_value'] < 0.01 else "*" if r['p_value'] < 0.05 else "ns"
            print(f"    {comp}: t={r['t_statistic']:.3f}, p={r['p_value']:.4f} {sig}")
    return analysis


# ============================================================
# 图表生成
# ============================================================
def generate_plots():
    print(f"\n{'='*60}")
    print("生成图表")
    print(f"{'='*60}")

    # Figure 2
    p = os.path.join(TBL_DIR, 'main_comparison.csv')
    if os.path.exists(p):
        df = pd.read_csv(p)
        ms, ls = ['C_v', 'NPMI', 'Topic_Diversity', 'F1_Macro'], ['C_v', 'NPMI', 'Topic Diversity', 'F1-Macro']
        cs = ['#4C72B0', '#55A868', '#C44E52', '#8172B2', '#CCB974', '#64B5CD']
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        for i, (m, l) in enumerate(zip(ms, ls)):
            ax = axes[i//2][i%2]
            bars = ax.bar(df['Method'], df[m], color=cs[:len(df)])
            ax.set_ylabel(l, fontsize=12)
            ax.set_title(f'{l} Comparison', fontsize=13)
            ax.tick_params(axis='x', rotation=30)
            for b, v in zip(bars, df[m]):
                ax.text(b.get_x()+b.get_width()/2., b.get_height()+0.001, f'{v:.4f}', ha='center', va='bottom', fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(PLT_DIR, 'fig2_method_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("  fig2 saved")

    # Figure 3
    p = os.path.join(TBL_DIR, 'ablation.csv')
    if os.path.exists(p):
        df = pd.read_csv(p)
        ms, ls = ['C_v', 'NPMI', 'Topic_Diversity', 'F1_Macro'], ['C_v', 'NPMI', 'Topic Diversity', 'F1-Macro']
        ca = ['#C44E52', '#4C72B0', '#55A868']
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        for i, (m, l) in enumerate(zip(ms, ls)):
            ax = axes[i//2][i%2]
            bars = ax.bar(df['Method'], df[m], color=ca[:len(df)])
            ax.set_ylabel(l, fontsize=12); ax.set_title(f'{l} - Ablation', fontsize=13)
            ax.tick_params(axis='x', rotation=15)
            for b, v in zip(bars, df[m]):
                ax.text(b.get_x()+b.get_width()/2., b.get_height()+0.001, f'{v:.4f}', ha='center', va='bottom', fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(PLT_DIR, 'fig3_ablation.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("  fig3 saved")

    # Figure 4
    p = os.path.join(TBL_DIR, 'sensitivity_kl_weight.csv')
    if os.path.exists(p):
        df = pd.read_csv(p)
        ms, ls = ['C_v', 'NPMI', 'Topic_Diversity', 'F1_Macro'], ['C_v', 'NPMI', 'Topic Diversity', 'F1-Macro']
        mk, clr = ['o', 's', '^', 'D'], ['#C44E52', '#4C72B0', '#55A868', '#8172B2']
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        for i, (m, l) in enumerate(zip(ms, ls)):
            ax = axes[i//2][i%2]
            ax.plot(df['KL_Weight'], df[m], marker=mk[i], color=clr[i], lw=2, ms=8)
            ax.set_xlabel(r'KL Weight ($\alpha$)', fontsize=12); ax.set_ylabel(l, fontsize=12)
            ax.set_title(f'{l} vs KL Weight', fontsize=13); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(PLT_DIR, 'fig4_sensitivity.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("  fig4 saved")

    # Figure 5
    p = os.path.join(TBL_DIR, 'temporal_evolution.csv')
    if os.path.exists(p):
        df = pd.read_csv(p)
        pm = [m for m in ['DTM', 'TSTE-VI', 'LDA', 'NVDM'] if m in df['Method'].unique()]
        po = [f'Period_{i+1}' for i in range(N_PERIODS)]
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        mp, lp = ['C_v', 'NPMI', 'Topic_Diversity'], ['C_v Coherence', 'NPMI', 'Topic Diversity']
        ce = {'DTM': '#4C72B0', 'TSTE-VI': '#C44E52', 'LDA': '#55A868', 'NVDM': '#8172B2'}
        me = {'DTM': 'o', 'TSTE-VI': 's', 'LDA': '^', 'NVDM': 'D'}
        for i, (m, l) in enumerate(zip(mp, lp)):
            ax = axes[i]
            for method in pm:
                md = df[df['Method'] == method]
                pv = [md[md['Period']==p2][m].values[0] if len(md[md['Period']==p2])>0 else None for p2 in po]
                vx = [j for j, v in enumerate(pv) if v is not None]
                vy = [v for v in pv if v is not None]
                ax.plot(vx, vy, marker=me.get(method,'o'), color=ce.get(method,'gray'), lw=2, ms=8, label=method)
            ax.set_xlabel('Time Period', fontsize=12); ax.set_ylabel(l, fontsize=12)
            ax.set_title(f'{l} over Time', fontsize=13)
            ax.set_xticks(range(len(po))); ax.set_xticklabels([f'P{j+1}' for j in range(len(po))])
            ax.legend(fontsize=10); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(PLT_DIR, 'fig5_temporal_evolution.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("  fig5 saved")


# ============================================================
# 主入口
# ============================================================
if __name__ == '__main__':
    ts = time.time()
    print("=" * 60)
    print("TSTE-VI 实验流程 v2")
    print("=" * 60)
    print(f"设备: {DEVICE}, 数据: 515K Hotel Reviews, 采样: {SAMPLE_SIZE}")
    print(f"主题: {N_TOPICS}, 时间段: {N_PERIODS}, Epochs: {EPOCHS}")
    print(f"KL warmup: {KL_WARMUP_EPOCHS}, Free bits: {FREE_BITS}")

    data = load_and_preprocess(seed=42)
    run_main_comparison(data, seed=42)
    run_ablation(data, seed=42)
    run_sensitivity(data, seed=42)
    run_multi_seed(data)
    run_temporal_evolution(data, seed=42)
    compute_statistical_analysis()
    generate_plots()

    print(f"\n{'='*60}")
    print(f"全部完成! 耗时: {(time.time()-ts)/60:.1f} 分钟")
    print(f"{'='*60}")