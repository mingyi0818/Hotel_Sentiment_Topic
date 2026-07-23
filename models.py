"""
model.py - TSTE-DM model implementation
Neural topic model with sentiment, temporal dynamics, and metadata conditioning
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from cfg import *


class Encoder(nn.Module):
    """variational encoder for topic distribution"""
    def __init__(self, embed_dim, meta_dim, hidden_dim, n_topics, dropout=DROPOUT):
        super().__init__()
        self.meta_dim = meta_dim
        self.fc1 = nn.Linear(embed_dim + meta_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, n_topics)
        self.fc_logvar = nn.Linear(hidden_dim, n_topics)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, meta_emb=None):
        if meta_emb is not None:
            h = torch.cat([x, meta_emb], dim=-1)
        else:
            # zero pad if no metadata
            h = torch.cat([x, torch.zeros(x.size(0), self.meta_dim, device=x.device)], dim=-1)
        h = F.relu(self.fc1(h))
        h = self.dropout(h)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


class SentimentClassifier(nn.Module):
    """sentiment classifier head"""
    def __init__(self, embed_dim, hidden_dim, sent_dim, dropout=DROPOUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, sent_dim)
        )

    def forward(self, x):
        return self.net(x)


class MetadataEncoder(nn.Module):
    """encode metadata (city, country, categories) into low-dim vector"""
    def __init__(self, n_cities, n_countries, n_cats, meta_dim):
        super().__init__()
        self.city_emb = nn.Embedding(n_cities + 1, meta_dim // 2, padding_idx=0)
        self.country_emb = nn.Embedding(n_countries + 1, meta_dim // 2, padding_idx=0)
        self.cat_emb = nn.Embedding(n_cats + 1, meta_dim // 2, padding_idx=0)
        self.fc = nn.Linear(meta_dim // 2 * 3, meta_dim)

    def forward(self, city_ids, country_ids, cat_ids):
        c1 = self.city_emb(city_ids)
        c2 = self.country_emb(country_ids)
        c3 = self.cat_emb(cat_ids)
        h = torch.cat([c1, c2, c3], dim=-1)
        return torch.tanh(self.fc(h))


class TopicDecoder(nn.Module):
    """decode topic proportions to bow space"""
    def __init__(self, n_topics, vocab_size):
        super().__init__()
        self.topic_word = nn.Parameter(torch.randn(n_topics, vocab_size) * 0.01)
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward(self, theta):
        # theta: (batch, n_topics)
        # topic_word: (n_topics, vocab_size)
        log_pw = self.log_softmax(self.topic_word)
        log_pw_theta = torch.matmul(theta, log_pw)  # (batch, vocab_size)
        return log_pw_theta


class TSTE_DM(nn.Module):
    """main model: TSTE-DM"""
    def __init__(self, vocab_size, n_cities, n_countries, n_cats,
                 embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
                 n_topics=N_TOPICS, sent_dim=SENT_DIM,
                 meta_dim=META_DIM, dropout=DROPOUT,
                 use_sentiment=True, use_temporal=True, use_metadata=True,
                 n_time_periods=12):
        super().__init__()
        self.n_topics = n_topics
        self.sent_dim = sent_dim
        self.use_sentiment = use_sentiment
        self.use_temporal = use_temporal
        self.use_metadata = use_metadata
        self.n_time_periods = n_time_periods

        # encoder
        self.encoder = Encoder(embed_dim, meta_dim, hidden_dim, n_topics, dropout)

        # sentiment
        if use_sentiment:
            self.sent_clf = SentimentClassifier(embed_dim, hidden_dim, sent_dim, dropout)

        # metadata
        if use_metadata:
            self.meta_encoder = MetadataEncoder(n_cities, n_countries, n_cats, meta_dim)

        # decoder
        self.decoder = TopicDecoder(n_topics, vocab_size)

        # temporal transition matrix
        if use_temporal:
            self.trans_matrix = nn.Parameter(
                torch.eye(n_topics) * 0.1 + torch.randn(n_topics, n_topics) * 0.01
            )

        # temperature
        self.temp = TEMP

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, doc_embeds, bow_vecs, meta_ids=None, time_ids=None, sent_labels=None):
        """
        doc_embeds: (B, embed_dim) - sentence transformer embeddings
        bow_vecs: (B, vocab_size) - bag-of-words vectors
        meta_ids: dict with city_ids, country_ids, cat_ids
        time_ids: (B,) integer time indices
        sent_labels: (B,) integer sentiment labels
        """
        # metadata embedding
        meta_emb = None
        if self.use_metadata and meta_ids is not None:
            meta_emb = self.meta_encoder(meta_ids['city_ids'], meta_ids['country_ids'], meta_ids['cat_ids'])

        # encode
        mu, logvar = self.encoder(doc_embeds, meta_emb)
        theta = self.reparameterize(mu, logvar)
        theta = F.softmax(theta / self.temp, dim=-1)  # topic proportions

        # temporal regularization
        temporal_loss = torch.tensor(0.0, device=doc_embeds.device)
        if self.use_temporal and time_ids is not None:
            # encourage topic proportions to transition smoothly
            trans_norm = F.softmax(self.trans_matrix, dim=-1)
            # for each unique time, compute mean topic proportions
            unique_times = torch.unique(time_ids)
            if len(unique_times) > 1:
                for i in range(len(unique_times) - 1):
                    t1 = unique_times[i].item()
                    t2 = unique_times[i + 1].item()
                    mask1 = (time_ids == t1)
                    mask2 = (time_ids == t2)
                    if mask1.sum() >= 5 and mask2.sum() >= 5:
                        mean_t1 = theta[mask1].mean(0)
                        mean_t2 = theta[mask2].mean(0)
                        predicted = torch.matmul(trans_norm.t(), mean_t1)
                        temporal_loss += F.mse_loss(predicted, mean_t2)
                temporal_loss /= max(temporal_loss.item() * 100 + 1, 1)
                if temporal_loss > 0:
                    temporal_loss = temporal_loss.clamp(max=1.0)

        # decode
        log_recon = self.decoder(theta)  # (B, vocab_size)

        # reconstruction loss
        recon_loss = -torch.sum(bow_vecs * log_recon, dim=-1).mean()

        # KL divergence
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()

        # sentiment loss
        sent_loss = torch.tensor(0.0, device=doc_embeds.device)
        if self.use_sentiment and sent_labels is not None:
            sent_logits = self.sent_clf(doc_embeds)
            sent_loss = F.cross_entropy(sent_logits, sent_labels)

        # total loss
        total_loss = recon_loss + 0.1 * kl_loss + 0.5 * temporal_loss + 0.3 * sent_loss

        return {
            'loss': total_loss,
            'recon_loss': recon_loss.item(),
            'kl_loss': kl_loss.item(),
            'temporal_loss': temporal_loss.item(),
            'sent_loss': sent_loss.item(),
            'theta': theta.detach(),
            'mu': mu.detach(),
            'logvar': logvar.detach(),
        }

    def get_topic_words(self, id2word, top_n=TOP_WORDS):
        """get top words for each topic"""
        word_probs = F.softmax(self.decoder.topic_word, dim=-1).detach().cpu().numpy()
        topics = {}
        for k in range(self.n_topics):
            top_idx = word_probs[k].argsort()[-top_n:][::-1]
            topics[k] = [id2word.get(i, '<unk>') for i in top_idx]
        return topics
