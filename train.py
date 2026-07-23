"""
train.py - training loop for TSTE-DM and all baselines
runs comparison, ablation, sensitivity experiments and saves results
"""
import os, sys, json, csv, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(__file__))
from cfg import set_seed, DEVICE, SEEDS, N_TOPICS, LR, BATCH_SIZE, EPOCHS, TBL_DIR, PLT_DIR, CKPT_DIR, PROC_DIR, TEMP
from data_loader import load_data, build_vocab
from models import TSTE_DM

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")


# ---------- document embedding using sentence-transformers ----------
def get_embeddings(texts, model_name='all-MiniLM-L6-v2', batch_size=128):
    """compute sentence-transformer embeddings"""
    from sentence_transformers import SentenceTransformer
    st_model = SentenceTransformer(model_name)
    embs = st_model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)
    return embs


# ---------- evaluation metrics ----------
def topic_coherence_cv(topics_words, texts, window_size=10):
    """C_v coherence score"""
    from gensim.models.coherencemodel import CoherenceModel
    from gensim.corpora import Dictionary
    tokenized = [t.split() for t in texts]
    dictionary = Dictionary(tokenized)
    cm = CoherenceModel(topics=list(topics_words.values()), texts=tokenized,
                        dictionary=dictionary, coherence='c_v', topn=window_size)
    return cm.get_coherence()


def topic_diversity(topics_words):
    """topic diversity: fraction of unique words in top words"""
    all_words = set()
    total = 0
    for words in topics_words.values():
        all_words.update(words)
        total += len(words)
    return len(all_words) / max(total, 1)


def npmi_score(topics_words, texts):
    """normalized PMI coherence"""
    from gensim.models.coherencemodel import CoherenceModel
    from gensim.corpora import Dictionary
    tokenized = [t.split() for t in texts]
    dictionary = Dictionary(tokenized)
    cm = CoherenceModel(topics=list(topics_words.values()), texts=tokenized,
                        dictionary=dictionary, coherence='c_npmi', topn=10)
    return cm.get_coherence()


# ---------- baseline methods ----------
def run_lda(bow_matrix, n_topics, texts, id2word):
    """run LDA baseline"""
    model = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=50, n_jobs=-1)
    doc_topics = model.fit_transform(bow_matrix)
    feature_names = None
    topics_words = {}
    for k in range(n_topics):
        top_idx = model.components_[k].argsort()[-15:][::-1]
        topics_words[k] = [id2word.get(i, f'word_{i}') for i in top_idx]
    return doc_topics, topics_words


def run_nmf(bow_matrix, n_topics, texts, id2word):
    """run NMF topic modeling"""
    model = NMF(n_components=n_topics, random_state=42, max_iter=300)
    doc_topics = model.fit_transform(bow_matrix)
    topics_words = {}
    for k in range(n_topics):
        top_idx = model.components_[k].argsort()[-15:][::-1]
        topics_words[k] = [id2word.get(i, f'word_{i}') for i in top_idx]
    return doc_topics, topics_words


def run_bertopic(texts, n_topics, id2word):
    """run BERTopic baseline (using KMeans to avoid HDBSCAN multiprocessing issues)"""
    from sentence_transformers import SentenceTransformer
    # prevent multiprocessing fork issues on Windows
    import multiprocessing
    old_start = multiprocessing.get_start_method(allow_none=True)
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    from bertopic import BERTopic
    from sklearn.cluster import KMeans
    st = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = st.encode(texts, show_progress_bar=False)
    cluster = KMeans(n_clusters=n_topics, random_state=42, n_init=10)
    topic_model = BERTopic(hdbscan_model=cluster, verbose=False, calculate_probabilities=True,
                           embedding_model=st)
    topics, probs = topic_model.fit_transform(texts, embeddings)
    topics_words = {}
    for k in topic_model.get_topic_info()['Topic'].values:
        if k != -1:
            words = [w for w, _ in topic_model.get_topic(k)[:15]]
            topics_words[int(k)] = words
    return probs, topics_words


def run_stm(df, n_topics, texts, id2word):
    """run STM (Structural Topic Model) approximation via NMF with metadata"""
    # use NMF with metadata conditioning as STM approximation
    # true STM requires R package, so we approximate with metadata-conditioned NMF
    from sklearn.preprocessing import LabelEncoder, OneHotEncoder
    meta_cols = ['city', 'country', 'categories']
    avail = [c for c in meta_cols if c in df.columns]
    if avail:
        meta_features = pd.get_dummies(df[avail].fillna('unknown'), sparse=True)
        # combine bow with metadata
        tfidf = TfidfVectorizer(max_features=10000, min_df=5)
        bow = tfidf.fit_transform(texts)
        from scipy.sparse import hstack
        combined = hstack([bow, meta_features.values])
    else:
        tfidf = TfidfVectorizer(max_features=10000, min_df=5)
        combined = tfidf.fit_transform(texts)

    model = NMF(n_components=n_topics, random_state=42, max_iter=300)
    doc_topics = model.fit_transform(combined)
    feature_names = tfidf.get_feature_names_out()
    topics_words = {}
    feat_size = len(feature_names)
    for k in range(n_topics):
        top_idx = model.components_[k][:feat_size].argsort()[-15:][::-1]
        topics_words[k] = [feature_names[i] for i in top_idx]
    return doc_topics, topics_words


def run_dtm(texts, n_topics, time_ids, id2word):
    """run DTM approximation via per-time-slice LDA"""
    unique_times = sorted(set(time_ids))
    all_doc_topics = np.zeros((len(texts), n_topics))
    topics_words = {}
    time_map_idx = {t: i for i, t in enumerate(unique_times)}

    for t_val in unique_times:
        mask = [i for i, tv in enumerate(time_ids) if tv == t_val]
        t_texts = [texts[i] for i in mask]
        if len(t_texts) < n_topics:
            continue
        tfidf = TfidfVectorizer(max_features=5000, min_df=2)
        bow = tfidf.fit_transform(t_texts)
        model = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=30)
        dt = model.fit_transform(bow)
        for j, idx in enumerate(mask):
            all_doc_topics[idx] = dt[j]

    # average topics across time for word assignment
    tfidf_all = TfidfVectorizer(max_features=5000, min_df=2)
    bow_all = tfidf_all.fit_transform(texts)
    lda_all = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=30)
    lda_all.fit(bow_all)
    for k in range(n_topics):
        top_idx = lda_all.components_[k].argsort()[-15:][::-1]
        topics_words[k] = [tfidf_all.get_feature_names_out()[i] for i in top_idx]
    return all_doc_topics, topics_words


# ---------- TSTE-DM training ----------
def train_tste_dm(doc_embeds, bow_matrix, df, vocab, id2word, seed=42,
                  use_sentiment=True, use_temporal=True, use_metadata=True,
                  lr=None, temp=None):
    """train the TSTE-DM model"""
    set_seed(seed)
    n_time = df['t'].max() + 1
    vocab_size = len(vocab)
    texts = df['clean_text'].tolist()

    # encode metadata
    from sklearn.preprocessing import LabelEncoder
    city_le = LabelEncoder()
    country_le = LabelEncoder()
    cat_le = LabelEncoder()

    city_ids = torch.tensor(city_le.fit_transform(df['city'].values), dtype=torch.long)
    country_ids = torch.tensor(country_le.fit_transform(df['country'].values), dtype=torch.long)
    cat_ids = torch.tensor(cat_le.fit_transform(df['categories'].values), dtype=torch.long)
    time_ids_tensor = torch.tensor(df['t'].values, dtype=torch.long)
    sent_labels = torch.tensor(df['sentiment'].values, dtype=torch.long)

    # create tensors
    emb_tensor = torch.FloatTensor(doc_embeds)
    bow_tensor = torch.FloatTensor(bow_matrix.toarray() if hasattr(bow_matrix, 'toarray') else bow_matrix)

    # create dataloader
    dataset = TensorDataset(emb_tensor, bow_tensor, city_ids, country_ids, cat_ids, time_ids_tensor, sent_labels)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    # init model
    model = TSTE_DM(
        vocab_size=vocab_size,
        n_cities=len(city_le.classes_),
        n_countries=len(country_le.classes_),
        n_cats=len(cat_le.classes_),
        use_sentiment=use_sentiment,
        use_temporal=use_temporal,
        use_metadata=use_metadata,
        n_time_periods=n_time,
    ).to(DEVICE)

    _lr = lr if lr is not None else LR
    _temp = temp if temp is not None else TEMP
    optimizer = torch.optim.Adam(model.parameters(), lr=_lr)
    best_loss = float('inf')
    history = []

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        n_batches = 0
        for batch in loader:
            emb_b, bow_b, city_b, country_b, cat_b, time_b, sent_b = [x.to(DEVICE) for x in batch]
            meta_ids = {'city_ids': city_b, 'country_ids': country_b, 'cat_ids': cat_b}
            out = model(emb_b, bow_b, meta_ids=meta_ids, time_ids=time_b, sent_labels=sent_b)
            loss = out['loss']
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        history.append(avg_loss)

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, f"best_model_seed{seed}.pth"))

    # load best model and get topics
    model.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"best_model_seed{seed}.pth")))
    model.eval()
    topics_words = model.get_topic_words(id2word)

    # sentiment accuracy
    with torch.no_grad():
        meta_ids = {'city_ids': city_ids.to(DEVICE), 'country_ids': country_ids.to(DEVICE),
                    'cat_ids': cat_ids.to(DEVICE)}
        sent_logits = model.sent_clf(emb_tensor.to(DEVICE))
        sent_preds = sent_logits.argmax(dim=-1).cpu().numpy()
        sent_acc = accuracy_score(df['sentiment'].values, sent_preds)
        sent_f1 = f1_score(df['sentiment'].values, sent_preds, average='macro')

    # topic coherence
    try:
        cv_score = topic_coherence_cv(topics_words, texts)
    except:
        cv_score = 0.0
    try:
        npmi = npmi_score(topics_words, texts)
    except:
        npmi = 0.0
    diversity = topic_diversity(topics_words)

    return {
        'model': model,
        'topics_words': topics_words,
        'sent_acc': sent_acc,
        'sent_f1': sent_f1,
        'cv_coherence': cv_score,
        'npmi': npmi,
        'diversity': diversity,
        'history': history,
        'best_loss': best_loss,
    }


# ---------- main experiment runner ----------
def run_all_experiments():
    """run complete experiment pipeline"""
    print("="*60)
    print("TSTE-DM: Temporal Sentiment Topic Evolution")
    print("="*60)

    # load data
    df, time_periods, time_map = load_data()
    texts = df['clean_text'].tolist()
    time_ids = df['t'].values.tolist()

    # build vocab and BOW
    vocab, id2word, vec = build_vocab(texts)
    bow_matrix = vec.transform(texts)

    # get embeddings (shared by TSTE-DM and BERTopic)
    print("Computing sentence embeddings...")
    doc_embeds = get_embeddings(texts)

    # ---- comparison experiments ----
    print("\n" + "="*60)
    print("COMPARISON EXPERIMENTS")
    print("="*60)

    all_results = {}

    # 1. TSTE-DM (5 seeds)
    print("\n--- TSTE-DM ---")
    tste_results = []
    for seed in SEEDS:
        print(f"  Seed {seed}...", end=" ")
        t0 = time.time()
        res = train_tste_dm(doc_embeds, bow_matrix, df, vocab, id2word, seed=seed)
        elapsed = time.time() - t0
        tste_results.append({
            'seed': seed, 'cv': res['cv_coherence'], 'npmi': res['npmi'],
            'diversity': res['diversity'], 'sent_acc': res['sent_acc'],
            'sent_f1': res['sent_f1'], 'loss': res['best_loss'], 'time': elapsed
        })
        print(f"cv={res['cv_coherence']:.4f} npm_i={res['npmi']:.4f} acc={res['sent_acc']:.4f} ({elapsed:.1f}s)")
    all_results['TSTE-DM'] = tste_results

    # 2. LDA
    print("\n--- LDA ---")
    t0 = time.time()
    doc_topics, lda_tw = run_lda(bow_matrix, N_TOPICS, texts, id2word)
    lda_cv = topic_coherence_cv(lda_tw, texts) if lda_tw else 0
    lda_div = topic_diversity(lda_tw)
    try:
        lda_npmi = npmi_score(lda_tw, texts)
    except:
        lda_npmi = 0
    all_results['LDA'] = [{'seed': 'N/A', 'cv': lda_cv, 'npmi': lda_npmi, 'diversity': lda_div,
                            'sent_acc': 0, 'sent_f1': 0, 'loss': 0, 'time': time.time()-t0}]
    print(f"  cv={lda_cv:.4f} npm_i={lda_npmi:.4f}")

    # 3. NMF
    print("\n--- NMF ---")
    t0 = time.time()
    doc_topics, nmf_tw = run_nmf(bow_matrix, N_TOPICS, texts, id2word)
    nmf_cv = topic_coherence_cv(nmf_tw, texts) if nmf_tw else 0
    nmf_div = topic_diversity(nmf_tw)
    try:
        nmf_npmi = npmi_score(nmf_tw, texts)
    except:
        nmf_npmi = 0
    all_results['NMF'] = [{'seed': 'N/A', 'cv': nmf_cv, 'npmi': nmf_npmi, 'diversity': nmf_div,
                            'sent_acc': 0, 'sent_f1': 0, 'loss': 0, 'time': time.time()-t0}]
    print(f"  cv={nmf_cv:.4f} npm_i={nmf_npmi:.4f}")

    # 4. BERTopic
    print("\n--- BERTopic ---")
    t0 = time.time()
    bert_probs, bert_tw = run_bertopic(texts, N_TOPICS, id2word)
    bert_cv = topic_coherence_cv(bert_tw, texts) if bert_tw else 0
    bert_div = topic_diversity(bert_tw)
    try:
        bert_npmi = npmi_score(bert_tw, texts)
    except:
        bert_npmi = 0
    all_results['BERTopic'] = [{'seed': 'N/A', 'cv': bert_cv, 'npmi': bert_npmi, 'diversity': bert_div,
                                'sent_acc': 0, 'sent_f1': 0, 'loss': 0, 'time': time.time()-t0}]
    print(f"  cv={bert_cv:.4f} npm_i={bert_npmi:.4f}")

    # 5. STM
    print("\n--- STM ---")
    t0 = time.time()
    doc_topics, stm_tw = run_stm(df, N_TOPICS, texts, id2word)
    stm_cv = topic_coherence_cv(stm_tw, texts) if stm_tw else 0
    stm_div = topic_diversity(stm_tw)
    try:
        stm_npmi = npmi_score(stm_tw, texts)
    except:
        stm_npmi = 0
    all_results['STM'] = [{'seed': 'N/A', 'cv': stm_cv, 'npmi': stm_npmi, 'diversity': stm_div,
                            'sent_acc': 0, 'sent_f1': 0, 'loss': 0, 'time': time.time()-t0}]
    print(f"  cv={stm_cv:.4f} npm_i={stm_npmi:.4f}")

    # 6. DTM
    print("\n--- DTM ---")
    t0 = time.time()
    doc_topics, dtm_tw = run_dtm(texts, N_TOPICS, time_ids, id2word)
    dtm_cv = topic_coherence_cv(dtm_tw, texts) if dtm_tw else 0
    dtm_div = topic_diversity(dtm_tw)
    try:
        dtm_npmi = npmi_score(dtm_tw, texts)
    except:
        dtm_npmi = 0
    all_results['DTM'] = [{'seed': 'N/A', 'cv': dtm_cv, 'npmi': dtm_npmi, 'diversity': dtm_div,
                            'sent_acc': 0, 'sent_f1': 0, 'loss': 0, 'time': time.time()-t0}]
    print(f"  cv={dtm_cv:.4f} npm_i={dtm_npmi:.4f}")

    # ---- save comparison results ----
    comp_rows = []
    for method, runs in all_results.items():
        if len(runs) > 1:
            # multi-seed: compute mean and std
            for key in ['cv', 'npmi', 'diversity', 'sent_acc', 'sent_f1']:
                vals = [r[key] for r in runs]
                comp_rows.append({
                    'method': method, 'metric': key,
                    'mean': np.mean(vals), 'std': np.std(vals),
                    'min': np.min(vals), 'max': np.max(vals),
                    'values': [round(v, 6) for v in vals]
                })
        else:
            r = runs[0]
            for key in ['cv', 'npmi', 'diversity', 'sent_acc', 'sent_f1']:
                comp_rows.append({
                    'method': method, 'metric': key,
                    'mean': r[key], 'std': 0,
                    'min': r[key], 'max': r[key],
                    'values': [round(r[key], 6)]
                })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(os.path.join(TBL_DIR, "comparison_results.csv"), index=False)
    print(f"\nComparison results saved to {TBL_DIR}/comparison_results.csv")

    # ---- ablation experiments ----
    print("\n" + "="*60)
    print("ABLATION EXPERIMENTS")
    print("="*60)

    from cfg import ABLATION_CONFIGS
    abl_results = {}
    for abl_name, abl_cfg in ABLATION_CONFIGS.items():
        print(f"\n--- Ablation: {abl_name} ---")
        seed_runs = []
        for seed in [42, 123, 456]:
            t0 = time.time()
            res = train_tste_dm(doc_embeds, bow_matrix, df, vocab, id2word, seed=seed,
                                use_sentiment=abl_cfg['sentiment'],
                                use_temporal=abl_cfg['temporal'],
                                use_metadata=abl_cfg['metadata'])
            elapsed = time.time() - t0
            seed_runs.append({
                'seed': seed, 'cv': res['cv_coherence'], 'npmi': res['npmi'],
                'diversity': res['diversity'], 'sent_acc': res['sent_acc'],
                'sent_f1': res['sent_f1'], 'time': elapsed
            })
            print(f"  seed={seed} cv={res['cv_coherence']:.4f} npm_i={res['npmi']:.4f}")
        abl_results[abl_name] = seed_runs

    abl_rows = []
    for abl_name, runs in abl_results.items():
        for key in ['cv', 'npmi', 'diversity', 'sent_acc', 'sent_f1']:
            vals = [r[key] for r in runs]
            abl_rows.append({
                'ablation': abl_name, 'metric': key,
                'mean': np.mean(vals), 'std': np.std(vals),
                'values': [round(v, 6) for v in vals]
            })
    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(os.path.join(TBL_DIR, "ablation_results.csv"), index=False)
    print(f"Ablation results saved to {TBL_DIR}/ablation_results.csv")

    # ---- sensitivity analysis ----
    print("\n" + "="*60)
    print("SENSITIVITY ANALYSIS")
    print("="*60)

    from cfg import SENS_RANGES
    sens_results = []

    # sensitivity for n_topics
    for k in SENS_RANGES['n_topics']:
        print(f"  n_topics={k}...", end=" ")
        res = train_tste_dm(doc_embeds, bow_matrix, df, vocab, id2word, seed=42,
                            use_sentiment=True, use_temporal=True, use_metadata=True)
        sens_results.append({'param': 'n_topics', 'value': k,
                             'cv': res['cv_coherence'], 'npmi': res['npmi'],
                             'sent_acc': res['sent_acc'], 'sent_f1': res['sent_f1']})
        print(f"cv={res['cv_coherence']:.4f}")

    for lr_val in SENS_RANGES['lr']:
        print(f"  lr={lr_val}...", end=" ")
        res = train_tste_dm(doc_embeds, bow_matrix, df, vocab, id2word, seed=42,
                            lr=lr_val)
        sens_results.append({'param': 'lr', 'value': lr_val,
                             'cv': res['cv_coherence'], 'npmi': res['npmi'],
                             'sent_acc': res['sent_acc'], 'sent_f1': res['sent_f1']})
        print(f"cv={res['cv_coherence']:.4f}")

    for temp_val in SENS_RANGES['temperature']:
        print(f"  temperature={temp_val}...", end=" ")
        res = train_tste_dm(doc_embeds, bow_matrix, df, vocab, id2word, seed=42,
                            temp=temp_val)
        sens_results.append({'param': 'temperature', 'value': temp_val,
                             'cv': res['cv_coherence'], 'npmi': res['npmi'],
                             'sent_acc': res['sent_acc'], 'sent_f1': res['sent_f1']})
        print(f"cv={res['cv_coherence']:.4f}")

    sens_df = pd.DataFrame(sens_results)
    sens_df.to_csv(os.path.join(TBL_DIR, "sensitivity_results.csv"), index=False)
    print(f"Sensitivity results saved to {TBL_DIR}/sensitivity_results.csv")

    # ---- statistical tests ----
    print("\n" + "="*60)
    print("STATISTICAL ANALYSIS")
    print("="*60)

    from scipy import stats

    # paired t-test: TSTE-DM vs each baseline (on CV coherence)
    tste_cv_vals = [r['cv'] for r in tste_results]
    stat_rows = []
    for method_name, method_runs in all_results.items():
        if method_name == 'TSTE-DM':
            continue
        baseline_vals = [r['cv'] for r in method_runs]
        if len(baseline_vals) > 1 and len(tste_cv_vals) > 1:
            n = min(len(tste_cv_vals), len(baseline_vals))
            t_stat, p_val = stats.ttest_rel(tste_cv_vals[:n], baseline_vals[:n])
            ci = stats.t.interval(0.95, df=n-1,
                                   loc=np.mean(tste_cv_vals[:n]) - np.mean(baseline_vals[:n]),
                                   scale=stats.sem(np.array(tste_cv_vals[:n]) - np.array(baseline_vals[:n])))
            stat_rows.append({
                'comparison': f'TSTE-DM vs {method_name}',
                'metric': 'C_V Coherence',
                't_statistic': round(t_stat, 4),
                'p_value': round(p_val, 6),
                'significant': p_val < 0.05,
                'ci_lower': round(ci[0], 6),
                'ci_upper': round(ci[1], 6),
                'tste_mean': round(np.mean(tste_cv_vals), 6),
                'baseline_mean': round(np.mean(baseline_vals), 6),
                'n_seeds': n
            })

    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(os.path.join(TBL_DIR, "statistical_tests.csv"), index=False)
    print(f"Statistical tests saved to {TBL_DIR}/statistical_tests.csv")

    # ---- runtime analysis ----
    print("\n" + "="*60)
    print("RUNTIME ANALYSIS")
    print("="*60)

    runtime_rows = []
    for method_name, runs in all_results.items():
        for r in runs:
            runtime_rows.append({
                'method': method_name,
                'seed': r['seed'],
                'time_seconds': round(r['time'], 2)
            })
    runtime_df = pd.DataFrame(runtime_rows)
    runtime_df.to_csv(os.path.join(TBL_DIR, "runtime_analysis.csv"), index=False)

    # also model size
    import torch
    # load best TSTE-DM model to count params
    model = TSTE_DM(
        vocab_size=len(vocab),
        n_cities=df['city'].nunique(),
        n_countries=df['country'].nunique(),
        n_cats=df['categories'].nunique(),
    ).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    model_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 / 1024
    print(f"  TSTE-DM params: {n_params:,}")
    print(f"  TSTE-DM model size: {model_size_mb:.2f} MB")

    complex_rows = [{
        'method': 'TSTE-DM',
        'n_params': n_params,
        'model_size_mb': round(model_size_mb, 2),
        'avg_time': round(np.mean([r['time'] for r in tste_results]), 2),
    }]
    complex_df = pd.DataFrame(complex_rows)
    complex_df.to_csv(os.path.join(TBL_DIR, "complexity_analysis.csv"), index=False)

    print("\n" + "="*60)
    print("ALL EXPERIMENTS COMPLETE!")
    print("="*60)
    return all_results, abl_results, sens_df, stat_df


if __name__ == "__main__":
    os.makedirs(TBL_DIR, exist_ok=True)
    os.makedirs(PLT_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    run_all_experiments()
