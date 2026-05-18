# Unified Semantic–Cooccurrence–Hierarchy HTC for WiHArD Arabic


import os, json, torch
import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, AutoModel,
    Trainer, TrainingArguments,
    EarlyStoppingCallback, TrainerCallback
)
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from collections import defaultdict

# ---------------- CONFIG ----------------
MODEL_NAME    = "aubmindlab/bert-base-arabertv02"  # Arabic BERT
MAX_LEN       = 512
EPOCHS        = 10
LR            = 2e-5
THRESHOLD     = 0.5
LABEL_EMB_DIM = 128
GAT_HEADS     = 2
FOCAL_GAMMA   = 2.0
LAMBDA_HIER   = 0.15
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- DATA ----------------
def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

data_path = "/content/drive/MyDrive/WiHArD_json/processed_WiHArD_AR.json"
all_data  = load_json(data_path)
print(f"✓ Loaded {len(all_data)} samples")

train_data, temp_data = train_test_split(all_data, test_size=0.3, random_state=42)
val_data,   test_data = train_test_split(temp_data, test_size=0.5, random_state=42)
print(f"✓ Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}")

# ---------------- LABELS ----------------
def extract_labels(datasets):
    s = set()
    for d in datasets:
        for x in d:
            s.update(x["doc_labels"])
    labels = sorted(s)
    return labels, {l: i for i, l in enumerate(labels)}

labels, label2id = extract_labels([train_data, val_data, test_data])
num_labels = len(labels)
print(f"✓ Total labels: {num_labels}")

# ---------------- CO-OCCURRENCE ----------------
def build_cooc(data):
    M    = np.zeros((num_labels, num_labels))
    freq = np.zeros(num_labels)
    for x in data:
        ids = [label2id[l] for l in x["doc_labels"]]
        for i in ids:
            freq[i] += 1
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                M[ids[i], ids[j]] += 1
                M[ids[j], ids[i]] += 1
    return M, freq

cooc, freq = build_cooc(train_data)
print(f"✓ Freq range: {freq.min():.0f} – {freq.max():.0f}")

# ---------------- PROPENSITY ----------------
prop     = 1 / (1 + 0.55 * np.power(freq + 1, -2.0))
inv_prop = torch.tensor(1 / (prop + 1e-8), dtype=torch.float32)
inv_prop /= inv_prop.mean()

# ---------------- DATASET ----------------
class WiHArDDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.tk   = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        x = self.data[i]
        y = torch.zeros(num_labels)
        for l in x["doc_labels"]:
            y[label2id[l]] = 1
        enc = self.tk(
            x["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt"
        )
        return {**{k: v.squeeze() for k, v in enc.items()}, "labels": y}

# ---------------- LABEL SEMANTICS ----------------
print("\n📊 Computing label embeddings...")
tk        = AutoTokenizer.from_pretrained(MODEL_NAME)
tmp_model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)

with torch.no_grad():
    e         = tk(labels, return_tensors="pt", padding=True,
                   truncation=True, max_length=64).to(DEVICE)
    label_emb = tmp_model(**e).last_hidden_state[:, 0].cpu()

del tmp_model
torch.cuda.empty_cache()
print("✓ Label embeddings ready")

# ---------------- HIERARCHY DISCOVERY ----------------
norm    = F.normalize(label_emb, dim=1)
sem     = (norm @ norm.T).numpy()

parents = []
for i in range(num_labels):
    for j in range(num_labels):
        if freq[i] > 1.5 * freq[j] and sem[i, j] > 0.45 and cooc[i, j] > 0:
            parents.append((i, j))

parents_p = torch.tensor([p for p, _ in parents], dtype=torch.long)
parents_c = torch.tensor([c for _, c in parents], dtype=torch.long)
print(f"🌳 Hierarchy edges: {len(parents)}")

# ---------------- ANCESTOR UTILITIES (precomputed) ----------------
parent_map = defaultdict(set)
for p, c in parents:
    parent_map[c].add(p)

def _compute_ancestors(label_id):
    out   = set()
    stack = [label_id]
    while stack:
        n = stack.pop()
        for p in parent_map.get(n, []):
            if p not in out:
                out.add(p)
                stack.append(p)
    return out

ancestors_dict = {i: _compute_ancestors(i)       for i in range(num_labels)}
ancestor_sets  = {i: {i} | ancestors_dict[i]     for i in range(num_labels)}

_depth_memo = {}
def _compute_depth(node):
    if node in _depth_memo:
        return _depth_memo[node]
    if not parent_map.get(node):
        _depth_memo[node] = 0
    else:
        _depth_memo[node] = 1 + max(_compute_depth(p) for p in parent_map[node])
    return _depth_memo[node]

depth_cache = {i: _compute_depth(i) for i in range(num_labels)}

ROOT_DEPTH = 0

def lowest_common_ancestor(a, b):
    common = ancestor_sets[a] & ancestor_sets[b]
    if not common:
        return None
    return max(common, key=lambda x: depth_cache[x])

print(f"✓ Root nodes (depth=0): {sum(1 for d in depth_cache.values() if d == 0)}")
print(f"✓ Max depth: {max(depth_cache.values())}")

# ---------------- ADJACENCY ----------------
adj     = torch.eye(num_labels)
sem_adj = torch.tensor(sem > 0.6, dtype=torch.float32)
adj     = torch.maximum(adj, sem_adj)
for p, c in parents:
    adj[p, c] = 1.0
    adj[c, p] = 1.0

# ---------------- GAT ----------------
class GAT(nn.Module):
    def __init__(self, in_dim, out_dim, heads):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)
        self.gat  = nn.MultiheadAttention(out_dim, heads, batch_first=True)

    def forward(self, x, adj):
        x         = self.proj(x).unsqueeze(0)
        attn_mask = (adj == 0)
        out, _    = self.gat(x, x, x, attn_mask=attn_mask)
        return out.squeeze(0)

# ---------------- MODEL ----------------
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(MODEL_NAME)
        self.enc.config.use_cache = False          # ← fix: gradient checkpointing
        self.enc.gradient_checkpointing_enable()   # ← moved inside __init__

        self.gat  = GAT(label_emb.size(1), LABEL_EMB_DIM, GAT_HEADS)
        self.proj = nn.Linear(self.enc.config.hidden_size, LABEL_EMB_DIM)
        self.fc   = nn.Linear(self.enc.config.hidden_size + LABEL_EMB_DIM, num_labels)

        self.register_buffer("label_emb", label_emb)
        self.register_buffer("adj",       adj)
        self.register_buffer("prop_w",    inv_prop)
        self.register_buffer("parents_p", parents_p)
        self.register_buffer("parents_c", parents_c)

    def forward(self, input_ids, attention_mask, labels=None):
        h       = self.enc(input_ids, attention_mask).last_hidden_state[:, 0]
        L       = self.gat(self.label_emb, self.adj)
        ctx     = torch.softmax(self.proj(h) @ L.T, dim=1) @ L
        logits  = self.fc(torch.cat([h, ctx], dim=1))

        loss = None
        if labels is not None:
            bce    = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
            pt     = torch.where(labels == 1,
                                 torch.sigmoid(logits),
                                 1 - torch.sigmoid(logits))
            focal  = ((1 - pt) ** FOCAL_GAMMA) * bce * self.prop_w
            h_loss = (torch.mean(torch.relu(
                          torch.sigmoid(logits[:, self.parents_c]) -
                          torch.sigmoid(logits[:, self.parents_p])
                      )) if len(self.parents_p) > 0 else 0.0)
            loss   = focal.mean() + LAMBDA_HIER * h_loss

        return {"loss": loss, "logits": logits}

# ================================================================
#  METRICS — Macro + Micro لكل من H و LCA
# ================================================================

def hierarchical_metrics(y_true, y_pred):
    hP_list, hR_list = [], []
    h_tp = h_fp = h_fn = 0

    for t, p in zip(y_true, y_pred):
        T = set(np.where(t == 1)[0])
        P = set(np.where(p == 1)[0])

        T_aug = set(T)
        P_aug = set(P)
        for l in T: T_aug.update(ancestors_dict[l])
        for l in P: P_aug.update(ancestors_dict[l])

        inter = len(T_aug & P_aug)

        # macro
        hP_list.append(inter / len(P_aug) if P_aug else 0.0)
        hR_list.append(inter / len(T_aug) if T_aug else 0.0)

        # micro
        h_tp += inter
        h_fp += len(P_aug - T_aug)
        h_fn += len(T_aug - P_aug)

    hP_mac  = np.mean(hP_list)
    hR_mac  = np.mean(hR_list)
    hF1_mac = 2 * hP_mac * hR_mac / (hP_mac + hR_mac + 1e-8)

    hP_mic  = h_tp / (h_tp + h_fp + 1e-8)
    hR_mic  = h_tp / (h_tp + h_fn + 1e-8)
    hF1_mic = 2 * hP_mic * hR_mic / (hP_mic + hR_mic + 1e-8)

    return {
        "h_macro_precision": hP_mac,
        "h_macro_recall":    hR_mac,
        "h_macro_f1":        hF1_mac,
        "h_micro_precision": hP_mic,
        "h_micro_recall":    hR_mic,
        "h_micro_f1":        hF1_mic,
    }


def lca_metrics(y_true, y_pred):
    lcaP_list, lcaR_list = [], []
    l_tp = l_fp = l_fn = 0

    for t, p in zip(y_true, y_pred):
        T = set(np.where(t == 1)[0])
        P = set(np.where(p == 1)[0])

        if not T and not P:
            lcaP_list.append(1.0)
            lcaR_list.append(1.0)
            continue

        matches = sum(
            any(
                (lca := lowest_common_ancestor(pr, tr)) is not None
                and depth_cache[lca] > ROOT_DEPTH    # ← الإصلاح الرئيسي
                for tr in T
            )
            for pr in P
        )

        lcaP_list.append(matches / len(P) if P else 0.0)
        lcaR_list.append(matches / len(T) if T else 0.0)

        l_tp += matches
        l_fp += len(P) - matches
        l_fn += len(T) - matches

    lcaP_mac  = np.mean(lcaP_list)
    lcaR_mac  = np.mean(lcaR_list)
    lcaF1_mac = 2 * lcaP_mac * lcaR_mac / (lcaP_mac + lcaR_mac + 1e-8)

    lcaP_mic  = l_tp / (l_tp + l_fp + 1e-8)
    lcaR_mic  = l_tp / (l_tp + l_fn + 1e-8)
    lcaF1_mic = 2 * lcaP_mic * lcaR_mic / (lcaP_mic + lcaR_mic + 1e-8)

    return {
        "lca_macro_precision": lcaP_mac,
        "lca_macro_recall":    lcaR_mac,
        "lca_macro_f1":        lcaF1_mac,
        "lca_micro_precision": lcaP_mic,
        "lca_micro_recall":    lcaR_mic,
        "lca_micro_f1":        lcaF1_mic,
    }


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs  = 1 / (1 + np.exp(-logits))
    preds  = (probs > THRESHOLD).astype(int)

    h_m   = hierarchical_metrics(labels, preds)
    lca_m = lca_metrics(labels, preds)

    return {
        # flat
        "micro_f1":        f1_score(labels, preds, average="micro", zero_division=0),
        "macro_f1":        f1_score(labels, preds, average="macro", zero_division=0),
        "micro_precision": precision_score(labels, preds, average="micro", zero_division=0),
        "macro_precision": precision_score(labels, preds, average="macro", zero_division=0),
        "micro_recall":    recall_score(labels, preds, average="micro", zero_division=0),
        "macro_recall":    recall_score(labels, preds, average="macro", zero_division=0),
        # H macro
        "h_macro_p":       h_m["h_macro_precision"],
        "h_macro_r":       h_m["h_macro_recall"],
        "h_macro_f1":      h_m["h_macro_f1"],
        # H micro
        "h_micro_p":       h_m["h_micro_precision"],
        "h_micro_r":       h_m["h_micro_recall"],
        "h_micro_f1":      h_m["h_micro_f1"],
        # LCA macro
        "lca_macro_p":     lca_m["lca_macro_precision"],
        "lca_macro_r":     lca_m["lca_macro_recall"],
        "lca_macro_f1":    lca_m["lca_macro_f1"],
        # LCA micro
        "lca_micro_p":     lca_m["lca_micro_precision"],
        "lca_micro_r":     lca_m["lca_micro_recall"],
        "lca_micro_f1":    lca_m["lca_micro_f1"],
    }

# ================================================================

# ---------------- CONTIGUOUS TENSOR FIX ----------------
class ContiguousCallback(TrainerCallback):
    def on_save(self, args, state, control, model=None, **kwargs):
        for param in model.parameters():
            if not param.data.is_contiguous():
                param.data = param.data.contiguous()
        return control

# ---------------- PRINT RESULTS ----------------
def print_eval(title, m):
    print(f"\n{'='*65}")
    print(f"{title:^65}")
    print('='*65)
    print(f"  Flat Metrics")
    print(f"    Micro F1           : {m['eval_micro_f1']:.4f}")
    print(f"    Macro F1           : {m['eval_macro_f1']:.4f}  ← main metric")
    print(f"    Micro Precision    : {m['eval_micro_precision']:.4f}")
    print(f"    Macro Precision    : {m['eval_macro_precision']:.4f}")
    print(f"    Micro Recall       : {m['eval_micro_recall']:.4f}")
    print(f"    Macro Recall       : {m['eval_macro_recall']:.4f}")
    print(f"  Hierarchical (Macro / per-sample avg)")
    print(f"    H Macro Precision  : {m['eval_h_macro_p']:.4f}")
    print(f"    H Macro Recall     : {m['eval_h_macro_r']:.4f}")
    print(f"    H Macro F1         : {m['eval_h_macro_f1']:.4f}")
    print(f"  Hierarchical (Micro / corpus-level)")
    print(f"    H Micro Precision  : {m['eval_h_micro_p']:.4f}")
    print(f"    H Micro Recall     : {m['eval_h_micro_r']:.4f}")
    print(f"    H Micro F1         : {m['eval_h_micro_f1']:.4f}")
    print(f"  LCA (Macro / per-sample avg)")
    print(f"    LCA Macro Prec     : {m['eval_lca_macro_p']:.4f}")
    print(f"    LCA Macro Recall   : {m['eval_lca_macro_r']:.4f}")
    print(f"    LCA Macro F1       : {m['eval_lca_macro_f1']:.4f}")
    print(f"  LCA (Micro / corpus-level)")
    print(f"    LCA Micro Prec     : {m['eval_lca_micro_p']:.4f}")
    print(f"    LCA Micro Recall   : {m['eval_lca_micro_r']:.4f}")
    print(f"    LCA Micro F1       : {m['eval_lca_micro_f1']:.4f}")
    print('='*65)

# ---------------- TRAIN ----------------
print("\n🚀 Starting training...")

trainer = Trainer(
    model=Model().to(DEVICE),
    args=TrainingArguments(
        output_dir="./wihard_final",
        eval_strategy="epoch",
        save_strategy="epoch",
        per_device_train_batch_size=2,      # ↑ من 1 إلى 2 (gradient checkpointing يسمح)
        gradient_accumulation_steps=4,      # effective batch = 8
        per_device_eval_batch_size=4,
        learning_rate=LR,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        warmup_ratio=0.1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        save_total_limit=1,
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        report_to="none",
    ),
    train_dataset=WiHArDDataset(train_data, tk),
    eval_dataset=WiHArDDataset(val_data, tk),
    compute_metrics=compute_metrics,
    callbacks=[
        EarlyStoppingCallback(early_stopping_patience=3),
        ContiguousCallback(),               # ← يمنع crash عند الحفظ مع fp16
    ]
)

trainer.train()

# ---------------- EVALUATION ----------------
print_eval("VALIDATION RESULTS", trainer.evaluate(WiHArDDataset(val_data, tk)))
print_eval("TEST RESULTS",       trainer.evaluate(WiHArDDataset(test_data, tk)))

# ---------------- SAVE MODEL ----------------
trainer.save_model("./wihard_best_model")
tk.save_pretrained("./wihard_best_model")
print("\n✓ Model saved to './wihard_best_model'")
print("🎉 TRAINING COMPLETE!")