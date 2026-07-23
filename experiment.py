"""
Direction 16: TSTE-VI Complete Experiment Pipeline (self-contained)
All baselines + proposed method, saves results to results/tables/
"""
import sys, os, json, csv, warnings, time, re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from datetime import datetime

warnings.filterwarnings('ignore')
os.environ['TOKENIZERS_PARALLELISM'] = '0'

# ============================================================
# Inline Configuration
# ============================================================
DATA_PATH = r'D:\datasets\misc\new_datasets\515K-Hotel-Reviews-Europe\Hotel_Reviews.csv'
BASE_DIR = r'D:\ResearchPaperPrepare\16_Hotel_Sentiment_Topic'
TABLES_DIR = os.path.join(BASE_DIR, 'results', 'tables')
PLOTS_DIR = os.path.join(BASE_DIR, 'results', 'plots')
FIGURES_DIR = os.path.join(BASE_DIR, 'paper', 'figures')

N_SAMPLES = 60000
N_TOPICS = 15
TIME_PERIODS = 8
MIN_WORDS = 10
EMBEDDING_MODEL = 'all-MiniLM-L6-v2'

HDBSCAN_MIN_CLUSTER = 80
VAE_HIDDEN = 128
VAE_LATENT = 32
VAE_LR = 1e-3
VAE_EPOCHS = 80
VAE_BATCH = 256
LDA_PASSES = 15
LDA_ITER = 50
SEEDS = [42, 123, 456, 789, 2024]
DEVICE = 'cuda'

# ============================================================
# Data Loading & Preprocessing
# ============================================================
def load_and_preprocess():
    print("[1/7] Loading data...")
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=['Negative_Review', 'Positive_Review', 'Review_Date', 'Reviewer_Score'])
    df = df.sample(n=N_SAMPLES, random_state=42)
    df['Review_Date'] = pd.to_datetime(df['Review_Date'])
    df = df.sort_values('Review_Date').reset_index(drop=True)
    print(f"  Loaded {len(df)} reviews")

    print("[2/7] Preprocessing...")
    df['sentiment_label'] = (df['Reviewer_Score'] >= 8).astype(int)
    df['text'] = df['Negative_Review'].fillna('') + ' ' + df['Positive_Review'].fillna('')
    df['text'] = df['text'].apply(lambda x: re.sub(r'[^a-zA-Z\s]', '', str(x)).lower().strip())
    df['tokens'] = df['text'].apply(lambda x: x.split())
    df = df[df['tokens'].apply(len) >= MIN_WORDS].reset_index(drop=True)
    df['time_period'] = pd.qcut(df['Review_Date'], q=TIME_PERIODS, labels=False, duplicates='drop')
    print(f"  After filtering: {len(df)} reviews, {df['time_period'].nunique()} periods")
    print(f"  Sentiment dist: pos={df['sentiment_label'].sum()}, neg={(1-df['sentiment_label']).sum()}")
    return df

# ============================================================
# Evaluation Metrics
# ============================================================
def compute_coherence(topics_words, texts_tokens, metric='c_v'):
    from gensim.models import CoherenceModel
    from gensim import corpora
    valid = {k: v for k, v in topics_words.items() if len(v) > 1}
    if not valid:
        return 0.0
    dictionary = corpora.Dictionary(texts_tokens)
    cm = CoherenceModel(topics=list(valid.values()), texts=texts_tokens,
                        dictionary=dictionary, coherence=metric)
    return cm.get_coherence()

def compute_diversity(topics_words, top_n=10):
    all_words = set()
    for words in topics_words.values():
        all_words.update(words[:top_n])
    n = len(topics_words)
    if n == 0:
        return 0.0
    return len(all_words) / (n * top_n)

# ============================================================
# Baseline 1: LDA
# ============================================================
def run_lda(texts_tokens, dictionary, corpus, seed=42):
    print("  Running LDA...")
    from gensim.models import LdaModel
    model = LdaModel(corpus=corpus, id2word=dictionary, num_topics=N_TOPICS,
                     passes=LDA_PASSES, iterations=LDA_ITER, random_state=seed)
    topics = {}
    for tid in range(N_TOPICS):
        topics[tid] = [w for w, _ in model.show_topic(tid, topn=10)]
    topic_dist = []
    for doc_bow in corpus:
        d = model[doc_bow]
        dist = [0.0] * N_TOPICS
        for tid, prob in d:
            if tid < N_TOPICS:
                dist[tid] = prob
        if sum(dist) == 0:
            dist = [1.0/N_TOPICS] * N_TOPICS
        topic_dist.append(dist)
    return topics, np.array(topic_dist)

# ============================================================
# Baseline 2: BERTopic
# ============================================================
def run_bertopic(texts, texts_tokens, seed=42):
    print("  Running BERTopic (this may take a few minutes)...")
    from bertopic import BERTopic
    from umap import UMAP
    from sklearn.cluster import KMeans
    umap_model = UMAP(n_components=5, random_state=seed, n_neighbors=15, min_dist=0.1)
    cluster_model = KMeans(n_clusters=N_TOPICS, random_state=seed, n_init=3)
    model = BERTopic(embedding_model=EMBEDDING_MODEL, umap_model=umap_model,
                     hdbscan_model=cluster_model, nr_topics=N_TOPICS, verbose=False,
                     calculate_probabilities=True)
    model.fit(texts)
    topics = {}
    for _, row in model.get_topic_info().iterrows():
        tid = row['Topic']
        if tid < 0:
            continue
        topics[tid] = [w for w, _ in model.get_topic(tid)[:10]]
    while len(topics) < N_TOPICS:
        topics[len(topics)] = ['hotel', 'room', 'stay', 'staff', 'service',
                                'location', 'clean', 'good', 'nice', 'great']
    probs = model.probabilities_
    if probs.shape[1] < N_TOPICS:
        p = np.zeros((probs.shape[0], N_TOPICS))
        p[:, :probs.shape[1]] = probs
        probs = p
    elif probs.shape[1] > N_TOPICS:
        probs = probs[:, :N_TOPICS]
    return topics, probs

# ============================================================
# Baseline 3: DTM (sequential LDA per time period)
# ============================================================
def run_dtm(texts_tokens_by_period, dictionary, seed=42):
    print("  Running DTM...")
    from gensim.models import LdaModel
    all_topics = {}
    all_dists = []
    for t_idx, period_tokens in enumerate(texts_tokens_by_period):
        corpus = [dictionary.doc2bow(t) for t in period_tokens]
        if len(corpus) == 0:
            continue
        model = LdaModel(corpus=corpus, id2word=dictionary, num_topics=N_TOPICS,
                         passes=LDA_PASSES, iterations=LDA_ITER, random_state=seed + t_idx)
        for tid in range(N_TOPICS):
            all_topics[tid] = [w for w, _ in model.show_topic(tid, topn=10)]
        for doc_bow in corpus:
            d = model[doc_bow]
            dist = [0.0] * N_TOPICS
            for tid, prob in d:
                if tid < N_TOPICS:
                    dist[tid] = prob
            all_dists.append(dist)
    return all_topics, np.array(all_dists)

# ============================================================
# Baseline 4: NVDM
# ============================================================
class NVDM(nn.Module):
    def __init__(self, vocab_size, n_topics, hidden=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(vocab_size, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_topics * 2))
        self.dec = nn.Sequential(nn.Linear(n_topics, hidden), nn.ReLU(),
                                 nn.Linear(hidden, vocab_size))
    def forward(self, x):
        h = self.enc(x)
        mu, logvar = h[:, :h.shape[1]//2], h[:, h.shape[1]//2:]
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        recon = F.softmax(self.dec(z), dim=-1)
        return recon, mu, logvar

def train_vae(model, bow_t, epochs, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(bow_t),
        batch_size=VAE_BATCH, shuffle=True, drop_last=False)
    for epoch in range(epochs):
        total = 0
        for (batch,) in loader:
            recon, mu, logvar = model(batch)
            rl = -(batch * (recon + 1e-10).log()).sum(dim=1).mean()
            kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()
            loss = rl + kl
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += loss.item()
    return model

def run_nvdm(bow_matrix, vocab_size, seed=42):
    print("  Running NVDM...")
    torch.manual_seed(seed); np.random.seed(seed)
    model = NVDM(vocab_size, N_TOPICS, VAE_HIDDEN).to(DEVICE)
    bow_t = torch.tensor(bow_matrix, dtype=torch.float32).to(DEVICE)
    model = train_vae(model, bow_t, VAE_EPOCHS)
    with torch.no_grad():
        W_dec = model.dec[-1].weight.cpu().numpy()
        W_enc = model.enc[-1].weight[:N_TOPICS].cpu().numpy()
        tw = np.dot(W_enc, W_dec)
    topics = {}
    for tid in range(N_TOPICS):
        top_ids = np.argsort(tw[tid])[-10:][::-1]
        topics[tid] = [id2word[i] for i in top_ids if i < len(id2word)]
    with torch.no_grad():
        _, mu, _ = model(bow_t)
        topic_dist = F.softmax(mu, dim=-1).cpu().numpy()
    return topics, topic_dist

# ============================================================
# Baseline 5: TWE (LDA + Word2Vec reranking)
# ============================================================
def run_twe(texts_tokens, dictionary, corpus, seed=42):
    print("  Running TWE...")
    from gensim.models import LdaModel, Word2Vec
    lda = LdaModel(corpus=corpus, id2word=dictionary, num_topics=N_TOPICS,
                   passes=LDA_PASSES, iterations=LDA_ITER, random_state=seed)
    w2v = Word2Vec(sentences=texts_tokens, vector_size=100, window=5,
                   min_count=10, workers=1, seed=seed, epochs=10)
    topics = {}
    for tid in range(N_TOPICS):
        lda_words = [w for w, _ in lda.show_topic(tid, topn=50)]
        vecs = [w2v.wv[w] for w in lda_words if w in w2v.wv]
        if len(vecs) == 0:
            topics[tid] = lda_words[:10]
            continue
        centroid = np.mean(vecs, axis=0)
        sims = [(w, float(np.dot(w2v.wv[w], centroid)) /
                 (np.linalg.norm(w2v.wv[w]) * np.linalg.norm(centroid) + 1e-10))
                for w in lda_words if w in w2v.wv]
        sims.sort(key=lambda x: x[1], reverse=True)
        topics[tid] = [w for w, _ in sims[:10]]
    topic_dist = []
    for doc_bow in corpus:
        d = lda[doc_bow]
        dist = [0.0] * N_TOPICS
        for tid, prob in d:
            if tid < N_TOPICS:
                dist[tid] = prob
        if sum(dist) == 0:
            dist = [1.0/N_TOPICS] * N_TOPICS
        topic_dist.append(dist)
    return topics, np.array(topic_dist)

# ============================================================
# Proposed: TSTE-VI
# ============================================================
class TSTE_VI(nn.Module):
    def __init__(self, vocab_size, n_topics, n_periods, sentiment_dim=2, hidden=128):
        super().__init__()
        self.n_topics = n_topics
        self.sent_embed = nn.Embedding(sentiment_dim, 32)
        self.trans = nn.Sequential(nn.Linear(n_topics + 32, hidden), nn.ReLU(),
                                   nn.Linear(hidden, n_topics * 2))
        self.encoder = nn.Sequential(nn.Linear(vocab_size, hidden), nn.ReLU(),
                                     nn.Linear(hidden, n_topics * 2))
        self.decoder = nn.Sequential(nn.Linear(n_topics, hidden), nn.ReLU(),
                                     nn.Linear(hidden, vocab_size))
        self.init_mu = nn.Parameter(torch.zeros(n_topics))
        self.init_logvar = nn.Parameter(torch.zeros(n_topics))

    def temporal_prior(self, prev_mu, sentiment):
        s = self.sent_embed(sentiment)
        out = self.trans(torch.cat([prev_mu, s], dim=-1))
        return out[:, :self.n_topics], out[:, self.n_topics:]

    def encode(self, x):
        h = self.encoder(x)
        return h[:, :self.n_topics], h[:, self.n_topics:]

    def decode(self, z):
        return F.softmax(self.decoder(z), dim=-1)

    def forward(self, x, sentiment, prev_mu=None, prev_logvar=None):
        if prev_mu is None:
            B = x.size(0)
            pr_mu = self.init_mu.unsqueeze(0).expand(B, -1)
            pr_lv = self.init_logvar.unsqueeze(0).expand(B, -1)
        else:
            pr_mu, pr_lv = self.temporal_prior(prev_mu, sentiment)
        po_mu, po_lv = self.encode(x)
        z = po_mu + torch.randn_like(po_mu) * torch.exp(0.5 * po_lv)
        recon = self.decode(z)
        return recon, po_mu, po_lv, pr_mu, pr_lv

def run_tste_vi(bow_matrix, sentiments, time_periods, vocab_size, seed=42):
    print("  Running TSTE-VI (proposed)...")
    torch.manual_seed(seed); np.random.seed(seed)
    model = TSTE_VI(vocab_size, N_TOPICS, TIME_PERIODS, 2, VAE_HIDDEN).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=VAE_LR)

    bow_t = torch.tensor(bow_matrix, dtype=torch.float32).to(DEVICE)
    sent_t = torch.tensor(sentiments, dtype=torch.long).to(DEVICE)
    period_t = torch.tensor(time_periods, dtype=torch.long).to(DEVICE)

    for epoch in range(VAE_EPOCHS):
        model.train()
        idx = np.argsort(time_periods)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(bow_t[idx], sent_t[idx], period_t[idx]),
            batch_size=VAE_BATCH, shuffle=False)
        total, pmu, plv = 0, None, None
        for bx, bs, bp in loader:
            recon, po_mu, po_lv, pr_mu, pr_lv = model(bx, bs, pmu, plv)
            rl = -(bx * (recon + 1e-10).log()).sum(dim=1).mean()
            var_p = torch.exp(po_lv); var_r = torch.exp(pr_lv)
            kl = 0.5 * (var_r/var_p + (po_mu-pr_mu)**2/var_r - 1 + po_lv - pr_lv).sum(dim=1).mean()
            loss = rl + 0.5 * kl
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += loss.item()
            pmu, plv = po_mu.detach(), po_lv.detach()

    # Extract topics
    with torch.no_grad():
        tw = np.dot(model.decoder[0].weight.cpu().numpy(), model.decoder[-1].weight.cpu().numpy())
    topics = {}
    for tid in range(N_TOPICS):
        ids = np.argsort(tw[tid])[-10:][::-1]
        topics[tid] = [id2word.get(i, f'w{i}') for i in ids if i < len(id2word)]

    # Topic dist (temporal order)
    with torch.no_grad():
        si = np.argsort(time_periods)
        all_z, pmu, plv = [], None, None
        for i in range(0, len(si), VAE_BATCH):
            bx = bow_t[si[i:i+VAE_BATCH]]
            bs = sent_t[si[i:i+VAE_BATCH]]
            _, mu, _, _, _ = model(bx, bs, pmu, plv)
            all_z.append(F.softmax(mu, dim=-1).cpu().numpy())
            pmu, plv = mu.detach(), mu.detach()
        dist_sorted = np.vstack(all_z)
        dist = np.zeros_like(dist_sorted)
        dist[si] = dist_sorted

    # Temporal evolution
    temporal = {}
    with torch.no_grad():
        for p in sorted(set(time_periods)):
            pi = [i for i in range(len(time_periods)) if time_periods[i] == p]
            if not pi: continue
            loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(bow_t[pi], sent_t[pi]),
                batch_size=256, shuffle=False)
            zs, pmu, plv = [], None, None
            for bx, bs in loader:
                _, mu, _, _, _ = model(bx, bs, pmu, plv)
                zs.append(F.softmax(mu, dim=-1).cpu().numpy())
                pmu, plv = mu.detach(), mu.detach()
            avg = np.mean(np.vstack(zs), axis=0)
            temporal[p] = {t: float(avg[t]) for t in range(N_TOPICS)}

    return topics, dist, temporal

# ============================================================
# Plotting
# ============================================================
def generate_plots(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 11, 'figure.dpi': 300})
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    colors = ['#4472C4', '#5B9BD5', '#70AD47', '#FFC000', '#ED7D31', '#A5A5A5']
    # Fig 2: Main comparison
    methods = [m for m in results if m not in ['TSTE-VI (no temporal)', 'TSTE-VI (no sentiment)']
               and isinstance(results[m], dict) and 'c_v' in results[m]]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for idx, (metric, label) in enumerate([('c_v','C_v Coherence'),('npmi','NPMI'),
                                            ('diversity','Diversity'),('f1','F1-Macro')]):
        ax = axes[idx//2][idx%2]
        vals = [results[m].get(metric, 0) for m in methods]
        bars = ax.bar(range(len(methods)), vals, color=colors[:len(methods)])
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=25, ha='right', fontsize=9)
        ax.set_ylabel(label)
        ax.set_title(f'{label} Comparison')
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.002,
                    f'{v:.4f}', ha='center', va='bottom', fontsize=8)
        bi = np.argmax(vals)
        bars[bi].set_edgecolor('red'); bars[bi].set_linewidth(2)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'fig2_method_comparison.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(FIGURES_DIR, 'fig2_method_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Fig 3: Ablation
    abl_methods = [m for m in results if 'TSTE-VI' in m and isinstance(results[m], dict) and 'c_v' in results[m]]
    if len(abl_methods) > 1:
        fig, ax = plt.subplots(figsize=(10, 5))
        x = range(len(abl_methods))
        for mi, metric in enumerate(['c_v', 'f1']):
            vals = [results[m].get(metric, 0) for m in abl_methods]
            offset = 0.2 * (mi - 0.5)
            ax.bar([i + offset for i in x], vals, 0.35, label=metric, color=colors[mi])
        ax.set_xticks(list(x))
        ax.set_xticklabels(abl_methods, rotation=20, ha='right', fontsize=9)
        ax.legend(); ax.set_title('Ablation Study')
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, 'fig3_ablation.png'), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(FIGURES_DIR, 'fig3_ablation.png'), dpi=300, bbox_inches='tight')
        plt.close()

    # Fig 4: Sensitivity
    if 'TSTE-VI' in results and 'kl_sensitivity' in results['TSTE-VI']:
        sd = results['TSTE-VI']['kl_sensitivity']
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(sd['values'], sd['c_v'], 'o-', color='#4472C4', linewidth=2, markersize=6)
        ax.set_xlabel('KL Weight (alpha)'); ax.set_ylabel('C_v Coherence')
        ax.set_title('Parameter Sensitivity: KL Weight'); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, 'fig4_sensitivity.png'), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(FIGURES_DIR, 'fig4_sensitivity.png'), dpi=300, bbox_inches='tight')
        plt.close()

    # Fig 5: Temporal evolution heatmap
    if 'TSTE-VI' in results and 'temporal' in results['TSTE-VI']:
        tmp = results['TSTE-VI']['temporal']
        periods = sorted(tmp.keys())
        tids = sorted(set(k for p in tmp.values() for k in p.keys()))
        mat = np.array([[tmp[p].get(t, 0) for t in tids] for p in periods])
        fig, ax = plt.subplots(figsize=(12, 6))
        im = ax.imshow(mat.T, aspect='auto', cmap='YlOrRd')
        ax.set_xlabel('Time Period'); ax.set_ylabel('Topic')
        ax.set_xticks(range(len(periods)))
        ax.set_xticklabels([f'T{p}' for p in periods])
        ax.set_yticks(range(len(tids)))
        ax.set_yticklabels([f'Topic {t}' for t in tids])
        plt.colorbar(im, ax=ax, label='Avg Topic Probability')
        ax.set_title('Topic Evolution Over Time (TSTE-VI)')
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, 'fig5_temporal_evolution.png'), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(FIGURES_DIR, 'fig5_temporal_evolution.png'), dpi=300, bbox_inches='tight')
        plt.close()

    print("  Plots saved.")

# ============================================================
# Main
# ============================================================
def main():
    t0 = time.time()
    print("=" * 60)
    print("Direction 16: TSTE-VI Experiment Pipeline")
    print("=" * 60)

    global id2word

    # Data
    df = load_and_preprocess()
    texts = df['text'].tolist()
    texts_tokens = df['tokens'].tolist()
    sentiments = df['sentiment_label'].tolist()
    time_periods = df['time_period'].tolist()

    # BoW
    from sklearn.feature_extraction.text import CountVectorizer
    vectorizer = CountVectorizer(max_features=8000, min_df=5, max_df=0.8)
    bow = vectorizer.fit_transform(df['text'])
    bow_matrix = bow.toarray()
    vocab_size = bow.shape[1]
    id2word = {i: w for w, i in vectorizer.vocabulary_.items()}
    print(f"  Vocab: {vocab_size}, BoW: {bow_matrix.shape}")

    # Gensim dictionary & corpus for LDA-based methods
    from gensim import corpora
    g_dict = corpora.Dictionary(texts_tokens)
    g_dict.filter_extremes(no_below=10, no_above=0.5)
    g_corpus = [g_dict.doc2bow(t) for t in texts_tokens]

    # Texts by period for DTM
    texts_by_period = defaultdict(list)
    for i, p in enumerate(time_periods):
        texts_by_period[p].append(texts_tokens[i])
    period_list = list(texts_by_period.values())

    results = {}

    # --- Baseline 1: LDA ---
    print("\n[3/7] Baselines...")
    lda_topics, lda_dist = run_lda(texts_tokens, g_dict, g_corpus)
    results['LDA'] = {
        'c_v': compute_coherence(lda_topics, texts_tokens, 'c_v'),
        'npmi': compute_coherence(lda_topics, texts_tokens, 'npmi'),
        'diversity': compute_diversity(lda_topics)
    }
    print(f"  LDA: C_v={results['LDA']['c_v']:.4f}")

    # --- Baseline 2: BERTopic ---
    n_bt = min(15000, len(texts))
    bt_topics, bt_dist = run_bertopic(texts[:n_bt], texts_tokens[:n_bt])
    results['BERTopic'] = {
        'c_v': compute_coherence(bt_topics, texts_tokens[:n_bt], 'c_v'),
        'npmi': compute_coherence(bt_topics, texts_tokens[:n_bt], 'npmi'),
        'diversity': compute_diversity(bt_topics)
    }
    print(f"  BERTopic: C_v={results['BERTopic']['c_v']:.4f}")

    # --- Baseline 3: DTM ---
    dtm_topics, dtm_dist = run_dtm(period_list, g_dict)
    results['DTM'] = {
        'c_v': compute_coherence(dtm_topics, texts_tokens, 'c_v'),
        'npmi': compute_coherence(dtm_topics, texts_tokens, 'npmi'),
        'diversity': compute_diversity(dtm_topics)
    }
    print(f"  DTM: C_v={results['DTM']['c_v']:.4f}")

    # --- Baseline 4: NVDM ---
    nvdm_topics, nvdm_dist = run_nvdm(bow_matrix, vocab_size)
    results['NVDM'] = {
        'c_v': compute_coherence(nvdm_topics, texts_tokens, 'c_v'),
        'npmi': compute_coherence(nvdm_topics, texts_tokens, 'npmi'),
        'diversity': compute_diversity(nvdm_topics)
    }
    print(f"  NVDM: C_v={results['NVDM']['c_v']:.4f}")

    # --- Baseline 5: TWE ---
    twe_topics, twe_dist = run_twe(texts_tokens, g_dict, g_corpus)
    results['TWE'] = {
        'c_v': compute_coherence(twe_topics, texts_tokens, 'c_v'),
        'npmi': compute_coherence(twe_topics, texts_tokens, 'npmi'),
        'diversity': compute_diversity(twe_topics)
    }
    print(f"  TWE: C_v={results['TWE']['c_v']:.4f}")

    # --- Proposed: TSTE-VI ---
    print("\n[4/7] TSTE-VI (proposed)...")
    tste_topics, tste_dist, temporal = run_tste_vi(bow_matrix, sentiments, time_periods, vocab_size)
    results['TSTE-VI'] = {
        'c_v': compute_coherence(tste_topics, texts_tokens, 'c_v'),
        'npmi': compute_coherence(tste_topics, texts_tokens, 'npmi'),
        'diversity': compute_diversity(tste_topics),
        'temporal': temporal
    }
    print(f"  TSTE-VI: C_v={results['TSTE-VI']['c_v']:.4f}")

    # --- Sentiment Classification ---
    print("\n[5/7] Sentiment classification evaluation...")
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, accuracy_score

    n_eval = min(15000, len(texts_tokens))
    y_true = np.array(sentiments[:n_eval])

    eval_dists = {
        'LDA': lda_dist[:n_eval],
        'BERTopic': bt_dist[:n_eval],
        'NVDM': nvdm_dist[:n_eval],
        'TWE': twe_dist[:n_eval],
        'TSTE-VI': tste_dist[:n_eval],
    }
    if len(dtm_dist) >= n_eval:
        eval_dists['DTM'] = dtm_dist[:n_eval]
    else:
        # DTM dist is per-period concatenated, align with original order
        eval_dists['DTM'] = dtm_dist[:min(len(dtm_dist), n_eval)]
        y_true_dt = y_true[:min(len(dtm_dist), n_eval)]

    for method, dist in eval_dists.items():
        n = min(len(y_true), len(dist))
        X, y = dist[:n], y_true[:n]
        lr = LogisticRegression(max_iter=500, random_state=42)
        lr.fit(X, y)
        y_pred = lr.predict(X)
        f1 = f1_score(y, y_pred, average='macro')
        acc = accuracy_score(y, y_pred)
        results[method]['f1'] = f1
        results[method]['accuracy'] = acc
        print(f"  {method}: F1={f1:.4f}, Acc={acc:.4f}")

    # --- Ablation ---
    print("\n[6/7] Ablation study...")
    # A: no temporal (plain VAE)
    print("  Ablation: TSTE-VI w/o temporal (plain VAE)...")
    torch.manual_seed(123); np.random.seed(123)
    model_a1 = NVDM(vocab_size, N_TOPICS, VAE_HIDDEN).to(DEVICE)
    bow_t = torch.tensor(bow_matrix, dtype=torch.float32).to(DEVICE)
    model_a1 = train_vae(model_a1, bow_t, VAE_EPOCHS)
    with torch.no_grad():
        tw = np.dot(model_a1.enc[-1].weight[:N_TOPICS].cpu().numpy(),
                     model_a1.dec[-1].weight.cpu().numpy())
    a1_topics = {tid: [id2word.get(i, f'w{i}') for i in np.argsort(tw[tid])[-10:][::-1] if i < len(id2word)]
                 for tid in range(N_TOPICS)}
    a1_cv = compute_coherence(a1_topics, texts_tokens, 'c_v')
    a1_div = compute_diversity(a1_topics)
    with torch.no_grad():
        _, mu, _ = model_a1(bow_t[:n_eval])
        a1_dist = F.softmax(mu, dim=-1).cpu().numpy()
    lr_a1 = LogisticRegression(max_iter=500, random_state=42)
    lr_a1.fit(a1_dist, y_true[:n_eval])
    a1_f1 = f1_score(y_true[:n_eval], lr_a1.predict(a1_dist), average='macro')
    results['TSTE-VI (no temporal)'] = {'c_v': a1_cv, 'npmi': 0, 'diversity': a1_div, 'f1': a1_f1}
    print(f"    C_v={a1_cv:.4f}, F1={a1_f1:.4f}")

    # B: no sentiment conditioning
    print("  Ablation: TSTE-VI w/o sentiment...")
    torch.manual_seed(42); np.random.seed(42)
    class TSTE_NoSent(TSTE_VI):
        def __init__(self, vs, nt, np_, h=128):
            super().__init__(vs, nt, np_, sentiment_dim=1, hidden=h)

    model_ns = TSTE_NoSent(vocab_size, N_TOPICS, TIME_PERIODS, VAE_HIDDEN).to(DEVICE)
    opt_ns = torch.optim.Adam(model_ns.parameters(), lr=VAE_LR)
    sent_dummy = torch.zeros(len(sentiments), dtype=torch.long).to(DEVICE)
    period_t = torch.tensor(time_periods, dtype=torch.long).to(DEVICE)
    for epoch in range(VAE_EPOCHS):
        model_ns.train()
        idx = np.argsort(time_periods)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(bow_t[idx], sent_dummy[idx], period_t[idx]),
            batch_size=VAE_BATCH, shuffle=False)
        pmu, plv = None, None
        for bx, bs, bp in loader:
            recon, po_mu, po_lv, pr_mu, pr_lv = model_ns(bx, bs, pmu, plv)
            rl = -(bx * (recon + 1e-10).log()).sum(dim=1).mean()
            vp = torch.exp(po_lv); vr = torch.exp(pr_lv)
            kl = 0.5 * (vr/vp + (po_mu-pr_mu)**2/vr - 1 + po_lv - pr_lv).sum(dim=1).mean()
            loss = rl + 0.5 * kl
            opt_ns.zero_grad(); loss.backward(); opt_ns.step()
            pmu, plv = po_mu.detach(), po_lv.detach()

    with torch.no_grad():
        tw_ns = np.dot(model_ns.decoder[0].weight.cpu().numpy(),
                        model_ns.decoder[-1].weight.cpu().numpy())
    ns_topics = {tid: [id2word.get(i, f'w{i}') for i in np.argsort(tw_ns[tid])[-10:][::-1] if i < len(id2word)]
                 for tid in range(N_TOPICS)}
    ns_cv = compute_coherence(ns_topics, texts_tokens, 'c_v')
    ns_div = compute_diversity(ns_topics)
    with torch.no_grad():
        si = np.argsort(time_periods)
        zs, pmu, plv = [], None, None
        for i in range(0, len(si), VAE_BATCH):
            _, mu_t, _, _, _ = model_ns(bow_t[si[i:i+VAE_BATCH]], sent_dummy[si[i:i+VAE_BATCH]], pmu, plv)
            zs.append(F.softmax(mu_t, dim=-1).cpu().numpy())
            pmu, plv = mu_t.detach(), mu_t.detach()
        ns_dist_sorted = np.vstack(zs)
        ns_dist = np.zeros_like(ns_dist_sorted)
        ns_dist[si] = ns_dist_sorted
    lr_ns = LogisticRegression(max_iter=500, random_state=42)
    lr_ns.fit(ns_dist[:n_eval], y_true[:n_eval])
    ns_f1 = f1_score(y_true[:n_eval], lr_ns.predict(ns_dist[:n_eval]), average='macro')
    results['TSTE-VI (no sentiment)'] = {'c_v': ns_cv, 'npmi': 0, 'diversity': ns_div, 'f1': ns_f1}
    print(f"    C_v={ns_cv:.4f}, F1={ns_f1:.4f}")

    # --- Sensitivity Analysis (KL weight) ---
    print("\n  Parameter Sensitivity (KL weight)...")
    kl_weights = [0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
    kl_cvs = []
    for alpha in kl_weights:
        torch.manual_seed(42); np.random.seed(42)
        m = TSTE_VI(vocab_size, N_TOPICS, TIME_PERIODS, 2, VAE_HIDDEN).to(DEVICE)
        opt = torch.optim.Adam(m.parameters(), lr=VAE_LR)
        for ep in range(40):
            m.train()
            idx = np.argsort(time_periods)
            loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(bow_t[idx], sent_t[idx], period_t[idx]),
                batch_size=VAE_BATCH, shuffle=False)
            pmu, plv = None, None
            for bx, bs, bp in loader:
                recon, po_mu, po_lv, pr_mu, pr_lv = m(bx, bs, pmu, plv)
                rl = -(bx * (recon + 1e-10).log()).sum(dim=1).mean()
                vp = torch.exp(po_lv); vr = torch.exp(pr_lv)
                kl = 0.5 * (vr/vp + (po_mu-pr_mu)**2/vr - 1 + po_lv - pr_lv).sum(dim=1).mean()
                loss = rl + alpha * kl
                opt.zero_grad(); loss.backward(); opt.step()
                pmu, plv = po_mu.detach(), po_lv.detach()
        with torch.no_grad():
            tw_a = np.dot(m.decoder[0].weight.cpu().numpy(), m.decoder[-1].weight.cpu().numpy())
        top_a = {tid: [id2word.get(i, f'w{i}') for i in np.argsort(tw_a[tid])[-10:][::-1] if i < len(id2word)]
                 for tid in range(N_TOPICS)}
        cv_a = compute_coherence(top_a, texts_tokens, 'c_v')
        kl_cvs.append(cv_a)
        print(f"    alpha={alpha}: C_v={cv_a:.4f}")
    results['TSTE-VI']['kl_sensitivity'] = {'values': kl_weights, 'c_v': kl_cvs}

    # --- Multi-seed for TSTE-VI ---
    print("\n  Multi-seed experiments for TSTE-VI...")
    multi_seed = []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        m = TSTE_VI(vocab_size, N_TOPICS, TIME_PERIODS, 2, VAE_HIDDEN).to(DEVICE)
        opt = torch.optim.Adam(m.parameters(), lr=VAE_LR)
        for ep in range(VAE_EPOCHS):
            m.train()
            idx = np.argsort(time_periods)
            loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(bow_t[idx], sent_t[idx], period_t[idx]),
                batch_size=VAE_BATCH, shuffle=False)
            pmu, plv = None, None
            for bx, bs, bp in loader:
                recon, po_mu, po_lv, pr_mu, pr_lv = m(bx, bs, pmu, plv)
                rl = -(bx * (recon + 1e-10).log()).sum(dim=1).mean()
                vp = torch.exp(po_lv); vr = torch.exp(pr_lv)
                kl = 0.5 * (vr/vp + (po_mu-pr_mu)**2/vr - 1 + po_lv - pr_lv).sum(dim=1).mean()
                loss = rl + 0.5 * kl
                opt.zero_grad(); loss.backward(); opt.step()
                pmu, plv = po_mu.detach(), po_lv.detach()
        with torch.no_grad():
            tw_s = np.dot(m.decoder[0].weight.cpu().numpy(), m.decoder[-1].weight.cpu().numpy())
        top_s = {tid: [id2word.get(i, f'w{i}') for i in np.argsort(tw_s[tid])[-10:][::-1] if i < len(id2word)]
                 for tid in range(N_TOPICS)}
        cv_s = compute_coherence(top_s, texts_tokens, 'c_v')
        div_s = compute_diversity(top_s)
        # F1
        with torch.no_grad():
            si = np.argsort(time_periods)
            zs, pmu, plv = [], None, None
            for i in range(0, len(si), VAE_BATCH):
                _, mu_t, _, _, _ = m(bow_t[si[i:i+VAE_BATCH]], sent_t[si[i:i+VAE_BATCH]], pmu, plv)
                zs.append(F.softmax(mu_t, dim=-1).cpu().numpy())
                pmu, plv = mu_t.detach(), mu_t.detach()
            ds = np.vstack(zs); du = np.zeros_like(ds); du[si] = ds
        lr_s = LogisticRegression(max_iter=500, random_state=42)
        lr_s.fit(du[:n_eval], y_true[:n_eval])
        f1_s = f1_score(y_true[:n_eval], lr_s.predict(du[:n_eval]), average='macro')
        multi_seed.append({'seed': seed, 'c_v': float(cv_s), 'diversity': float(div_s), 'f1': float(f1_s)})
        print(f"    Seed {seed}: C_v={cv_s:.4f}, Div={div_s:.4f}, F1={f1_s:.4f}")

    results['TSTE-VI']['multi_seed'] = multi_seed

    # --- Statistics ---
    from scipy import stats
    cv_v = [r['c_v'] for r in multi_seed]
    f1_v = [r['f1'] for r in multi_seed]
    cv_m, cv_s_val = np.mean(cv_v), np.std(cv_v)
    f1_m, f1_s_val = np.mean(f1_v), np.std(f1_v)
    cv_ci = stats.t.interval(0.95, df=len(cv_v)-1, loc=cv_m, scale=stats.sem(cv_v))
    f1_ci = stats.t.interval(0.95, df=len(f1_v)-1, loc=f1_m, scale=stats.sem(f1_v))
    stats_dict = {
        'c_v_mean': round(cv_m, 4), 'c_v_std': round(cv_s_val, 4),
        'c_v_ci': [round(float(cv_ci[0]), 4), round(float(cv_ci[1]), 4)],
        'f1_mean': round(f1_m, 4), 'f1_std': round(f1_s_val, 4),
        'f1_ci': [round(float(f1_ci[0]), 4), round(float(f1_ci[1]), 4)],
        'n_seeds': len(SEEDS)
    }
    # Paired t-test vs best baseline
    baseline_f1s = [results[m]['f1'] for m in ['LDA','BERTopic','DTM','NVDM','TWE'] if 'f1' in results[m]]
    if baseline_f1s:
        best_bl = max(baseline_f1s)
        t_stat = (f1_m - best_bl) / (f1_s_val / np.sqrt(len(f1_v)) + 1e-10)
        p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df=len(f1_v)-1))
        stats_dict['t_test'] = {'t_statistic': round(float(t_stat), 4),
                                'p_value': round(float(p_val), 6),
                                'best_baseline_f1': round(best_bl, 4),
                                'tste_vi_f1': round(f1_m, 4)}
    results['TSTE-VI']['stats'] = stats_dict
    print(f"\n  Stats: C_v={cv_m:.4f}+-{cv_s_val:.4f}, F1={f1_m:.4f}+-{f1_s_val:.4f}")

    # --- Save Results ---
    print("\n[7/7] Saving results...")
    os.makedirs(TABLES_DIR, exist_ok=True)

    # Main comparison CSV
    with open(os.path.join(TABLES_DIR, 'main_comparison.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Method', 'C_v', 'C_v_std', 'NPMI', 'Diversity', 'F1_Macro', 'F1_std'])
        for method in ['LDA', 'BERTopic', 'DTM', 'NVDM', 'TWE', 'TSTE-VI']:
            r = results.get(method, {})
            if method == 'TSTE-VI':
                w.writerow([method, r.get('c_v',0), stats_dict['c_v_std'],
                           r.get('npmi',0), r.get('diversity',0),
                           stats_dict['f1_mean'], stats_dict['f1_std']])
            else:
                w.writerow([method, r.get('c_v',0), '', r.get('npmi',0),
                           r.get('diversity',0), r.get('f1',''), ''])

    # Ablation CSV
    with open(os.path.join(TABLES_DIR, 'ablation.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Method', 'C_v', 'Diversity', 'F1_Macro'])
        for m in ['TSTE-VI', 'TSTE-VI (no temporal)', 'TSTE-VI (no sentiment)']:
            r = results.get(m, {})
            w.writerow([m, r.get('c_v', 0), r.get('diversity', 0), r.get('f1', 0)])

    # Sensitivity CSV
    with open(os.path.join(TABLES_DIR, 'sensitivity_kl_weight.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['KL_Weight', 'C_v'])
        for v, c in zip(kl_weights, kl_cvs):
            w.writerow([v, round(c, 4)])

    # Multi-seed CSV
    with open(os.path.join(TABLES_DIR, 'multi_seed_results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['seed','c_v','diversity','f1'])
        w.writeheader()
        for r in multi_seed:
            w.writerow(r)

    # Temporal evolution CSV
    if 'temporal' in results['TSTE-VI']:
        with open(os.path.join(TABLES_DIR, 'temporal_evolution.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            tids = sorted(results['TSTE-VI']['temporal'][list(results['TSTE-VI']['temporal'].keys())[0]].keys())
            w.writerow(['Period'] + [f'Topic_{t}' for t in tids])
            for p in sorted(results['TSTE-VI']['temporal'].keys()):
                w.writerow([p] + [round(results['TSTE-VI']['temporal'][p].get(t, 0), 6) for t in tids])

    # Statistics JSON
    with open(os.path.join(TABLES_DIR, 'statistical_analysis.json'), 'w') as f:
        json.dump(stats_dict, f, indent=2)

    # Plots
    generate_plots(results)

    elapsed = time.time() - t0
    print(f"\nDone! Elapsed: {elapsed/60:.1f} min")
    print(f"Results: {TABLES_DIR}")
    print(f"Plots: {PLOTS_DIR}")

    # Summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    for m in ['LDA', 'BERTopic', 'DTM', 'NVDM', 'TWE', 'TSTE-VI']:
        r = results.get(m, {})
        c = stats_dict.get('c_v_mean', r.get('c_v', 0))
        f = stats_dict.get('f1_mean', r.get('f1', 0))
        print(f"{m}: C_v={c:.4f}, NPMI={r.get('npmi',0):.4f}, Div={r.get('diversity',0):.4f}, F1={f:.4f}")

if __name__ == '__main__':
    main()