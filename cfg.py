"""
TSTE-DM config
"""
import os

DATA_DIR = r"D:\datasets\nlp\SemEval-2014_ABSA\Datafiniti_Hotel_Reviews"
DATA_FILE = os.path.join(DATA_DIR, "Datafiniti_Hotel_Reviews.csv")
OUT_DIR = r"D:\ResearchPaperPrepare\16_Hotel_Sentiment_Topic"
PROC_DIR = os.path.join(OUT_DIR, "data", "processed")
RES_DIR = os.path.join(OUT_DIR, "results")
TBL_DIR = os.path.join(RES_DIR, "tables")
PLT_DIR = os.path.join(RES_DIR, "plots")
FIG_DIR = os.path.join(OUT_DIR, "paper", "figures")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")

N_TOPICS = 12
SENT_DIM = 3
EMBED_DIM = 384
META_DIM = 16
HIDDEN_DIM = 256
ENCODER_LAYERS = 2
DROPOUT = 0.3

LR = 1e-3
BATCH_SIZE = 64
EPOCHS = 50
SEEDS = [42, 123, 456, 789, 1024]
BEST_SEED = 42

TEMP = 0.8
TIME_WINDOW = "month"
MAX_VOCAB = 10000
MIN_DF = 5
MAX_DF_RATIO = 0.95
TOP_WORDS = 15
COHERENCE_WINDOW = 10

BASELINES = ["lda", "dtm", "bertopic", "stm", "nmf"]

ABLATION_CONFIGS = {
    "full": {"sentiment": True, "temporal": True, "metadata": True},
    "no_sentiment": {"sentiment": False, "temporal": True, "metadata": True},
    "no_temporal": {"sentiment": True, "temporal": False, "metadata": True},
    "no_metadata": {"sentiment": True, "temporal": True, "metadata": False},
    "no_sent_temp": {"sentiment": False, "temporal": False, "metadata": True},
}

SENS_RANGES = {
    "n_topics": [5, 8, 10, 12, 15, 20],
    "embed_dim": [128, 256, 384, 512],
    "hidden_dim": [128, 256, 384, 512],
    "lr": [5e-5, 1e-4, 5e-4, 1e-3, 5e-3],
    "temperature": [0.5, 0.7, 0.8, 1.0, 1.2],
}

DEVICE = "cuda"

import random
import numpy as np
import torch

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
