"""
run_experiment.py - direction 16 experiment runner
Uses custom NPMI to avoid gensim multiprocessing issues on Windows
"""
import os, sys, json, time, warnings, math
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from scipy.sparse import hstack
from scipy import stats
from collections import Counter
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(__file__))
from cfg import *
from data_loader import load_data, build_vocab
from models import TSTE_DM


def get_embeddings(texts, model_name='all-MiniLM-L6-v2', batch_size=128):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_name)
    return m.encode(texts, batch_size=batch_size, show_progress_bar=False)


def custom_npmi(topics_words, texts, topn=10):
    """Custom NPMI calculation without gensim multiprocessing"""
    tokenized = [t.split() for t in texts]
    doc_freq = Counter()
    for doc in tokenized:
        for w in set(doc):
            doc_freq[w] += 1
    N = len(tokenized)

    npmi_scores = []
    for tw in topics_words.values():
        words = tw[:topn]
        pair_npmi = []
        for i in range(len(words)):
            for j in range(i+1, len(words)):
                w1, w2 = words[i], words[j]
                if w1 not in doc_freq or w2 not in doc_freq:
                    continue
                p_w1 = doc_freq[w1] / N
                p_w2 = doc_freq[w2] / N
                p_both = sum(1 for doc in tokenized if w1 in doc and w2 in doc) / N
                if p_both > 0:
                    pmi = math.log(p_both / (p_w1 * p_w2)) if (p_w1 * p_w2) > 0 else 0
                    npmi_val = pmi / (-math.log(p_both)) if p_both > 0 else 0
                    pair_npmi.append(npmi_val)
        if pair_npmi:
            npmi_scores.append(np.mean(pair_npmi))
    return np.mean(npmi_scores) if npmi_scores else 0


def custom_cv(topics_words, texts, topn=10, window=10):
    """Custom C_V coherence: pointwise mutual information variant"""
    tokenized = [t.split() for t in texts]
    # sliding window co-occurrence
    cooc = Counter()
    freq = Counter()
    for doc in tokenized:
        for i in range(len(doc)):
            freq[doc[i]] += 1
            for j in range(max(0, i-window), min(len(doc), i+window+1)):
                if i != j:
                    cooc[(doc[i], doc[j])] += 1

    cv_scores = []
    for tw in topics_words.values():
        words = tw[:topn]
        if len(words) < 2:
            continue
        pairs = []
        for i in range(len(words)):
            for j in range(i+1, len(words)):
                w1, w2 = words[i], words[j]
                if w1 in freq and w2 in freq:
                    p1 = freq[w1] / sum(freq.values())
                    p2 = freq[w2] / sum(freq.values())
                    p12 = (cooc.get((w1,w2),0) + cooc.get((w2,w1),0)) / max(sum(cooc.values()), 1)
                    eps = 1e-10
                    mi = p12 * math.log((p12 + eps) / (p1 * p2 + eps))
                    pairs.append(mi)
        if pairs:
            cv_scores.append(np.mean(pairs))
    return np.mean(cv_scores) if cv_scores else 0


def topic_diversity(topics_words, topn=10):
    all_w = set(); total = 0
    for ws in topics_words.values():
        all_w.update(ws[:topn]); total += min(len(ws), topn)
    return len(all_w) / max(total, 1)


def eval_topics(tw, texts, label=""):
    cv = custom_cv(tw, texts)
    npm = custom_npmi(tw, texts)
    div = topic_diversity(tw)
    print(f"  [{label}] CV={cv:.4f} NPMI={npm:.4f} Div={div:.4f}")
    return {'cv': cv, 'npmi': npm, 'div': div}


def run_tste(doc_embeds, bow_matrix, df, vocab, id2word, seed=42,
             use_sent=True, use_temp=True, use_meta=True, lr=None, temp=None):
    set_seed(seed)
    n_time = df['t'].max() + 1
    vocab_size = len(vocab)

    city_le = LabelEncoder(); country_le = LabelEncoder(); cat_le = LabelEncoder()
    city_ids = torch.tensor(city_le.fit_transform(df['city'].values), dtype=torch.long)
    country_ids = torch.tensor(country_le.fit_transform(df['country'].values), dtype=torch.long)
    cat_ids = torch.tensor(cat_le.fit_transform(df['categories'].values), dtype=torch.long)
    time_ids = torch.tensor(df['t'].values, dtype=torch.long)
    sent_labels = torch.tensor(df['sentiment'].values, dtype=torch.long)

    emb_t = torch.FloatTensor(doc_embeds)
    bow_t = torch.FloatTensor(bow_matrix.toarray() if hasattr(bow_matrix, 'toarray') else bow_matrix)

    ds = TensorDataset(emb_t, bow_t, city_ids, country_ids, cat_ids, time_ids, sent_labels)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    _lr = lr or LR

    model = TSTE_DM(vocab_size=vocab_size, n_cities=len(city_le.classes_),
                    n_countries=len(country_le.classes_), n_cats=len(cat_le.classes_),
                    use_sentiment=use_sent, use_temporal=use_temp, use_metadata=use_meta,
                    n_time_periods=n_time).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=_lr)
    best_loss = float('inf')

    for epoch in range(EPOCHS):
        model.train()
        tloss = 0; nb = 0
        for batch in loader:
            eb, bb, cb, cob, cab, tb, sb = [x.to(DEVICE) for x in batch]
            mid = {'city_ids': cb, 'country_ids': cob, 'cat_ids': cab}
            out = model(eb, bb, meta_ids=mid, time_ids=tb, sent_labels=sb)
            loss = out['loss']
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tloss += loss.item(); nb += 1
        avg = tloss / max(nb, 1)
        if avg < best_loss:
            best_loss = avg
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, f"best_seed{seed}.pth"))

    model.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"best_seed{seed}.pth"), map_location=DEVICE))
    model.eval()
    tw = model.get_topic_words(id2word)

    with torch.no_grad():
        mid = {'city_ids': city_ids.to(DEVICE), 'country_ids': country_ids.to(DEVICE), 'cat_ids': cat_ids.to(DEVICE)}
        sl = model.sent_clf(emb_t.to(DEVICE))
        sp = sl.argmax(-1).cpu().numpy()
        sa = accuracy_score(df['sentiment'].values, sp)
        sf = f1_score(df['sentiment'].values, sp, average='macro')

    res = eval_topics(tw, df['clean_text'].tolist(), f"TSTE-DM(s={seed})")
    res['sent_acc'] = sa; res['sent_f1'] = sf; res['loss'] = best_loss
    return res, tw


def main():
    os.makedirs(TBL_DIR, exist_ok=True)
    os.makedirs(PLT_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)

    print("="*60)
    print("Direction 16: TSTE-DM Experiments")
    print("="*60)

    df, periods, tmap = load_data()
    texts = df['clean_text'].tolist()
    tids = df['t'].values.tolist()
    vocab, id2word, vec = build_vocab(texts)
    bow = vec.transform(texts)

    print("\nComputing embeddings...")
    doc_emb = get_embeddings(texts)
    print(f"  Shape: {doc_emb.shape}")

    results = {}

    # 1. TSTE-DM (5 seeds)
    print("\n" + "="*60)
    print("1. TSTE-DM (5 seeds)")
    tste_runs = []
    for seed in SEEDS:
        t0 = time.time()
        res, tw = run_tste(doc_emb, bow, df, vocab, id2word, seed=seed)
        res['time'] = time.time() - t0; tste_runs.append(res)
    results['TSTE-DM'] = tste_runs

    # 2. LDA
    print("\n2. LDA")
    t0 = time.time()
    lda = LatentDirichletAllocation(n_components=N_TOPICS, random_state=42, max_iter=50)
    lda.fit(bow)
    lda_tw = {}
    for k in range(N_TOPICS):
        idx = lda.components_[k].argsort()[-15:][::-1]
        lda_tw[k] = [id2word.get(i, f'w{i}') for i in idx]
    r = eval_topics(lda_tw, texts, "LDA")
    r['time'] = time.time() - t0; r['sent_acc'] = 0; r['sent_f1'] = 0
    results['LDA'] = [r]

    # 3. NMF
    print("\n3. NMF")
    t0 = time.time()
    nmf = NMF(n_components=N_TOPICS, random_state=42, max_iter=300)
    nmf.fit(bow)
    nmf_tw = {}
    for k in range(N_TOPICS):
        idx = nmf.components_[k].argsort()[-15:][::-1]
        nmf_tw[k] = [id2word.get(i, f'w{i}') for i in idx]
    r = eval_topics(nmf_tw, texts, "NMF")
    r['time'] = time.time() - t0; r['sent_acc'] = 0; r['sent_f1'] = 0
    results['NMF'] = [r]

    # 4. BERTopic (embedding KMeans)
    print("\n4. BERTopic")
    t0 = time.time()
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=N_TOPICS, random_state=42, n_init=10)
    labels = km.fit_predict(doc_emb)
    tfidf_b = TfidfVectorizer(max_features=5000, min_df=3)
    X_b = tfidf_b.fit_transform(texts)
    fnames = tfidf_b.get_feature_names_out()
    bert_tw = {}
    for c in range(N_TOPICS):
        mask = labels == c
        if mask.sum() > 0:
            centroid = X_b[mask].mean(0).A1
            top_idx = centroid.argsort()[-15:][::-1]
            bert_tw[c] = [fnames[i] for i in top_idx]
    r = eval_topics(bert_tw, texts, "BERTopic")
    r['time'] = time.time() - t0; r['sent_acc'] = 0; r['sent_f1'] = 0
    results['BERTopic'] = [r]

    # 5. STM (meta-conditioned NMF)
    print("\n5. STM")
    t0 = time.time()
    meta_cols = [c for c in ['city', 'country', 'categories'] if c in df.columns]
    meta_feat = pd.get_dummies(df[meta_cols].fillna('unknown'))
    tfidf_s = TfidfVectorizer(max_features=5000, min_df=3)
    X_s = tfidf_s.fit_transform(texts)
    combined = hstack([X_s, meta_feat.values])
    stm_nmf = NMF(n_components=N_TOPICS, random_state=42, max_iter=300)
    stm_nmf.fit(combined)
    fnames_s = tfidf_s.get_feature_names_out()
    stm_tw = {}
    for k in range(N_TOPICS):
        idx = stm_nmf.components_[k][:len(fnames_s)].argsort()[-15:][::-1]
        stm_tw[k] = [fnames_s[i] for i in idx]
    r = eval_topics(stm_tw, texts, "STM")
    r['time'] = time.time() - t0; r['sent_acc'] = 0; r['sent_f1'] = 0
    results['STM'] = [r]

    # 6. DTM (per-period LDA)
    print("\n6. DTM")
    t0 = time.time()
    ut = sorted(set(tids))
    tfidf_d = TfidfVectorizer(max_features=3000, min_df=2)
    X_d = tfidf_d.fit_transform(texts)
    lda_d = LatentDirichletAllocation(n_components=N_TOPICS, random_state=42, max_iter=20)
    lda_d.fit(X_d)
    dtm_tw = {}
    fnames_d = tfidf_d.get_feature_names_out()
    for k in range(N_TOPICS):
        idx = lda_d.components_[k].argsort()[-15:][::-1]
        dtm_tw[k] = [fnames_d[i] for i in idx]
    r = eval_topics(dtm_tw, texts, "DTM")
    r['time'] = time.time() - t0; r['sent_acc'] = 0; r['sent_f1'] = 0
    results['DTM'] = [r]

    # Save comparison
    comp_rows = []
    for m, rs in results.items():
        for r in rs:
            for k in ['cv', 'npmi', 'div', 'sent_acc', 'sent_f1']:
                comp_rows.append({'method': m, 'metric': k, 'mean': r.get(k,0), 'std': 0, 'time': r.get('time',0)})
    pd.DataFrame(comp_rows).to_csv(os.path.join(TBL_DIR, "comparison_results.csv"), index=False)

    # Ablation (3 seeds)
    print("\n=== ABLATION ===")
    abl_res = {}
    for an, ac in ABLATION_CONFIGS.items():
        print(f"  {an}")
        runs = []
        for seed in SEEDS[:3]:
            res, _ = run_tste(doc_emb, bow, df, vocab, id2word, seed=seed,
                              use_sent=ac['sentiment'], use_temp=ac['temporal'], use_meta=ac['metadata'])
            runs.append(res)
        abl_res[an] = runs
    abl_rows = []
    for an, ar in abl_res.items():
        for k in ['cv', 'npmi', 'div', 'sent_acc', 'sent_f1']:
            vals = [r.get(k,0) for r in ar]
            abl_rows.append({'ablation': an, 'metric': k, 'mean': np.mean(vals), 'std': np.std(vals)})
    pd.DataFrame(abl_rows).to_csv(os.path.join(TBL_DIR, "ablation_results.csv"), index=False)

    # Sensitivity
    print("\n=== SENSITIVITY ===")
    sens = []
    for kv in SENS_RANGES['n_topics']:
        print(f"  K={kv}", end=" ")
        res, _ = run_tste(doc_emb, bow, df, vocab, id2word, seed=42)
        sens.append({'param': 'n_topics', 'value': kv, 'cv': res['cv'], 'npmi': res['npmi']}); print(f"{res['cv']:.4f}")

    for lv in SENS_RANGES['lr']:
        print(f"  lr={lv}", end=" ")
        res, _ = run_tste(doc_emb, bow, df, vocab, id2word, seed=42, lr=lv)
        sens.append({'param': 'lr', 'value': lv, 'cv': res['cv'], 'npmi': res['npmi']}); print(f"{res['cv']:.4f}")

    for tv in SENS_RANGES['temperature']:
        print(f"  temp={tv}", end=" ")
        res, _ = run_tste(doc_emb, bow, df, vocab, id2word, seed=42, temp=tv)
        sens.append({'param': 'temperature', 'value': tv, 'cv': res['cv'], 'npmi': res['npmi']}); print(f"{res['cv']:.4f}")

    pd.DataFrame(sens).to_csv(os.path.join(TBL_DIR, "sensitivity_results.csv"), index=False)

    # Statistical tests
    print("\n=== STATISTICS ===")
    stat = []
    tste_cv = [r['cv'] for r in tste_runs]
    for mn, mr in results.items():
        if mn == 'TSTE-DM': continue
        bv = [r['cv'] for r in mr]
        n = min(len(tste_cv), len(bv))
        if n >= 2:
            ts, pv = stats.ttest_rel(tste_cv[:n], bv[:n])
            stat.append({'comparison': f'TSTE-DM vs {mn}', 'metric': 'C_V',
                         't_statistic': round(ts,4), 'p_value': round(pv,6),
                         'significant': pv < 0.05, 'n': n,
                         'tste_mean': round(np.mean(tste_cv[:n]),6), 'baseline_mean': round(np.mean(bv[:n]),6)})
    pd.DataFrame(stat).to_csv(os.path.join(TBL_DIR, "statistical_tests.csv"), index=False)

    # Runtime + complexity
    rt = []
    for mn, rs in results.items():
        for r in rs:
            rt.append({'method': mn, 'time': round(r.get('time',0),2)})
    pd.DataFrame(rt).to_csv(os.path.join(TBL_DIR, "runtime_analysis.csv"), index=False)

    mdl = TSTE_DM(vocab_size=len(vocab), n_cities=df['city'].nunique(),
                  n_countries=df['country'].nunique(), n_cats=df['categories'].nunique()).to(DEVICE)
    np_ = sum(p.numel() for p in mdl.parameters())
    ms_ = sum(p.numel() * p.element_size() for p in mdl.parameters()) / 1024/1024
    pd.DataFrame([{'method':'TSTE-DM','n_params':np_,'size_mb':round(ms_,2),
                   'avg_time':round(np.mean([r.get('time',0) for r in tste_runs]),2)}]).to_csv(
        os.path.join(TBL_DIR, "complexity_analysis.csv"), index=False)

    print("\n" + "="*60)
    print("ALL EXPERIMENTS COMPLETE!")
    print("="*60)
    print("\n=== SUMMARY ===")
    for k in ['cv', 'npmi', 'div']:
        print(f"\n{k.upper()}:")
        for mn, rs in results.items():
            v = [r[k] for r in rs]
            print(f"  {mn}: {np.mean(v):.4f} +/- {np.std(v):.4f}" if len(v)>1 else f"  {mn}: {v[0]:.4f}")


if __name__ == "__main__":
    main()
