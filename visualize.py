"""
visualize.py - generate all publication-quality figures
"""
import os, sys, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
sys.path.insert(0, os.path.dirname(__file__))
from cfg import TBL_DIR, PLT_DIR, FIG_DIR

# publication style
rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['Times New Roman']
rcParams['font.size'] = 10
rcParams['axes.labelsize'] = 11
rcParams['axes.titlesize'] = 12
rcParams['figure.dpi'] = 300


def fig_comparison():
    """Figure 2: comparison bar chart - C_V coherence and NPMI"""
    comp = pd.read_csv(os.path.join(TBL_DIR, "comparison_results.csv"))
    metrics = ['cv', 'npmi', 'diversity']
    metric_names = ['C_V Coherence', 'NPMI', 'Topic Diversity']

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0', '#F44336', '#00BCD4']

    for ax, metric, mname in zip(axes, metrics, metric_names):
        sub = comp[comp['metric'] == metric].sort_values('mean', ascending=False)
        methods = sub['method'].tolist()
        means = sub['mean'].tolist()
        stds = sub['std'].tolist()
        x = np.arange(len(methods))
        bars = ax.bar(x, means, yerr=stds, color=colors[:len(methods)],
                      edgecolor='black', linewidth=0.5, capsize=3, error_kw={'linewidth': 1})
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=30, ha='right', fontsize=9)
        ax.set_ylabel(mname)
        ax.grid(axis='y', alpha=0.3)
        # mark best
        if means:
            best_idx = np.argmax(means)
            bars[best_idx].set_edgecolor('red')
            bars[best_idx].set_linewidth(2)

    plt.tight_layout()
    plt.savefig(os.path.join(PLT_DIR, "fig2_comparison.png"), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(PLT_DIR, "fig2_comparison.svg"), bbox_inches='tight')
    plt.close()
    print("  fig2_comparison saved")


def fig_ablation():
    """Figure 3: ablation study bar chart"""
    abl = pd.read_csv(os.path.join(TBL_DIR, "ablation_results.csv"))
    metrics = ['cv', 'npmi', 'sent_acc', 'sent_f1']
    metric_names = ['C_V Coherence', 'NPMI', 'Sentiment Acc', 'Sentiment F1']

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0', '#F44336']

    for ax, metric, mname in zip(axes, metrics, metric_names):
        sub = abl[abl['metric'] == metric].sort_values('mean', ascending=False)
        names = sub['ablation'].tolist()
        means = sub['mean'].tolist()
        stds = sub['std'].tolist()
        x = np.arange(len(names))
        ax.bar(x, means, yerr=stds, color=colors[:len(names)],
               edgecolor='black', linewidth=0.5, capsize=3, error_kw={'linewidth': 1})
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
        ax.set_ylabel(mname)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PLT_DIR, "fig3_ablation.png"), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(PLT_DIR, "fig3_ablation.svg"), bbox_inches='tight')
    plt.close()
    print("  fig3_ablation saved")


def fig_sensitivity():
    """Figure 4: sensitivity analysis line plots"""
    sens = pd.read_csv(os.path.join(TBL_DIR, "sensitivity_results.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    params = ['n_topics', 'lr', 'temperature']
    param_labels = ['Number of Topics (K)', 'Learning Rate', 'Temperature']
    colors = ['#2196F3', '#F44336', '#4CAF50', '#FF9800']

    for ax, param, plabel in zip(axes, params, param_labels):
        sub = sens[sens['param'] == param].sort_values('value')
        if len(sub) == 0:
            continue
        ax.plot(sub['value'], sub['cv'], 'o-', color=colors[0], label='C_V', linewidth=1.5, markersize=5)
        ax.plot(sub['value'], sub['npmi'], 's--', color=colors[1], label='NPMI', linewidth=1.5, markersize=5)
        ax.set_xlabel(plabel)
        ax.set_ylabel('Score')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        # log scale for lr
        if param == 'lr':
            ax.set_xscale('log')

    plt.tight_layout()
    plt.savefig(os.path.join(PLT_DIR, "fig4_sensitivity.png"), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(PLT_DIR, "fig4_sensitivity.svg"), bbox_inches='tight')
    plt.close()
    print("  fig4_sensitivity saved")


def fig_sentiment_topic():
    """Figure 5: sentiment-topic heatmap"""
    proc_dir = os.path.join(os.path.dirname(TBL_DIR), "data", "processed")
    proc_file = os.path.join(proc_dir, "processed_data.csv")
    if not os.path.exists(proc_file):
        return

    df = pd.read_csv(proc_file)
    # create a simple topic-sentiment distribution from model results
    # use the checkpoint to infer
    import torch
    from data_loader import build_vocab
    from models import TSTE_DM
    from cfg import set_seed, N_TOPICS, DEVICE, CKPT_DIR

    texts = df['clean_text'].tolist()
    vocab, id2word, vec = build_vocab(texts)
    from sklearn.preprocessing import LabelEncoder
    city_le = LabelEncoder()
    country_le = LabelEncoder()
    cat_le = LabelEncoder()
    city_ids = torch.tensor(city_le.fit_transform(df['city'].values), dtype=torch.long)
    country_ids = torch.tensor(country_le.fit_transform(df['country'].values), dtype=torch.long)
    cat_ids = torch.tensor(cat_le.fit_transform(df['categories'].values), dtype=torch.long)

    n_time = df['t'].max() + 1
    model = TSTE_DM(
        vocab_size=len(vocab),
        n_cities=len(city_le.classes_),
        n_countries=len(country_le.classes_),
        n_cats=len(cat_le.classes_),
        n_time_periods=n_time,
    ).to(DEVICE)

    ckpt = os.path.join(CKPT_DIR, "best_model_seed42.pth")
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        model.eval()

        # compute topic-sentiment distribution
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer('all-MiniLM-L6-v2')
        embs = st.encode(texts[:2000], show_progress_bar=False, batch_size=128)
        emb_t = torch.FloatTensor(embs).to(DEVICE)

        meta_ids = {'city_ids': city_ids[:2000].to(DEVICE),
                    'country_ids': country_ids[:2000].to(DEVICE),
                    'cat_ids': cat_ids[:2000].to(DEVICE)}
        with torch.no_grad():
            mu, logvar = model.encoder(emb_t, model.meta_encoder(
                meta_ids['city_ids'], meta_ids['country_ids'], meta_ids['cat_ids']))
            theta = torch.softmax(mu, dim=-1).cpu().numpy()

        # sentiment per topic
        sent_per_topic = np.zeros((N_TOPICS, 3))
        for k in range(N_TOPICS):
            topic_docs = np.argmax(theta, axis=1) == k
            if topic_docs.sum() > 0:
                sent_dist = df['sentiment'].values[:2000][topic_docs]
                for s in range(3):
                    sent_per_topic[k, s] = (sent_dist == s).mean()

        fig, ax = plt.subplots(figsize=(10, 6))
        import matplotlib.colors as mcolors
        im = ax.imshow(sent_per_topic, cmap='YlOrRd', aspect='auto')
        ax.set_xlabel('Sentiment (0=Negative, 1=Neutral, 2=Positive)')
        ax.set_ylabel('Topic Index')
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(['Negative', 'Neutral', 'Positive'])
        ax.set_yticks(range(N_TOPICS))
        plt.colorbar(im, ax=ax, label='Proportion')
        # add text annotations
        for i in range(N_TOPICS):
            for j in range(3):
                ax.text(j, i, f'{sent_per_topic[i,j]:.2f}', ha='center', va='center',
                        fontsize=8, color='black' if sent_per_topic[i,j] < 0.5 else 'white')
        plt.tight_layout()
        plt.savefig(os.path.join(PLT_DIR, "fig5_sentiment_topic.png"), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(PLT_DIR, "fig5_sentiment_topic.svg"), bbox_inches='tight')
        plt.close()
        print("  fig5_sentiment_topic saved")


def generate_all_figures():
    """generate all figures and copy to paper/figures/"""
    os.makedirs(PLT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    print("Generating figures...")
    fig_comparison()
    fig_ablation()
    fig_sensitivity()
    fig_sentiment_topic()
    # copy to paper/figures
    import shutil
    for f in os.listdir(PLT_DIR):
        if f.endswith('.png') or f.endswith('.svg'):
            src = os.path.join(PLT_DIR, f)
            dst = os.path.join(FIG_DIR, f)
            shutil.copy2(src, dst)
    print("All figures generated and copied to paper/figures/")


if __name__ == "__main__":
    generate_all_figures()
