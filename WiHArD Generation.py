#!pip install transformers datasets scikit-learn sentencepiece -q

import os, json
import torch
import numpy as np
from collections import defaultdict
from torch.utils.data import Dataset
from sklearn.metrics import (f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
import torch.nn.functional as F

from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM, AutoModel,
    Seq2SeqTrainingArguments, Seq2SeqTrainer,
    EarlyStoppingCallback, TrainerCallback
)

from google.colab import drive
drive.mount('/content/drive')

# ================================================================
#  SETTINGS
# ================================================================
MODEL_NAME      = "google/mt5-small"
ARABERT_NAME    = "aubmindlab/bert-base-arabertv02"
MAX_INPUT_LEN   = 384
MAX_TARGET_LEN  = 128
EPOCHS          = 10
LR              = 3e-4
BATCH_SIZE      = 1
GRAD_ACC        = 4
USE_FP16        = False          
ROOT_DEPTH      = 0              

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✓ الجهاز: {DEVICE}")


# ================================================================
def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

data_path = "/content/drive/MyDrive/WiHArD_json/processed_WiHArD_AR.json"
all_data  = load_json(data_path)
print(f"✓Total {len(all_data)}")

train_data, temp_data = train_test_split(all_data, test_size=0.3, random_state=42)
val_data,   test_data = train_test_split(temp_data, test_size=0.5, random_state=42)
print(f"✓ Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}")


def extract_labels(datasets):
    s = set()
    for ds in datasets:
        for x in ds:
            for lbl in x["doc_labels"]:
                if lbl and lbl.strip():
                    s.add(lbl)
    return sorted(s)

labels    = extract_labels([train_data, val_data, test_data])
label2id  = {l: i for i, l in enumerate(labels)}
num_labels = len(labels)
print(f"✓ عدد التصنيفات: {num_labels}")
print(f"  التصنيفات: {labels}")

# ================================================================

def build_hierarchy_from_names(labels, label2id, separator="/"):
    parent_map_names = defaultdict(set)
    edges = []
    for label in labels:
        lid = label2id[label]
        if separator in label:
            parts = label.split(separator)
            for depth in range(1, len(parts)):
                parent_name = separator.join(parts[:depth])
                if parent_name in label2id:
                    pid = label2id[parent_name]
                    edges.append((pid, lid))
                    parent_map_names[lid].add(pid)
        else:
            for other_label in labels:
                if other_label == label:
                    continue
                oid = label2id[other_label]
                if (other_label.startswith(label + " ") or
                    other_label.startswith(label + "_") or
                    other_label.startswith(label + "-")):
                    edges.append((lid, oid))
                    parent_map_names[oid].add(lid)
    return list(set(edges)), parent_map_names

def build_cooc(data):
    M    = np.zeros((num_labels, num_labels))
    freq = np.zeros(num_labels)
    for x in data:
        ids = [label2id[l] for l in x["doc_labels"] if l in label2id]
        for i in ids:
            freq[i] += 1
        for i in range(len(ids)):
            for j in range(i+1, len(ids)):
                M[ids[i], ids[j]] += 1
                M[ids[j], ids[i]] += 1
    return M, freq

cooc, freq = build_cooc(train_data)

# Embeddings دلالية باستخدام AraBERT
print("\n📊 Computing label embeddings...")
tmp_tokenizer = AutoTokenizer.from_pretrained(ARABERT_NAME)
tmp_model     = AutoModel.from_pretrained(ARABERT_NAME).to(DEVICE)

with torch.no_grad():
    enc       = tmp_tokenizer(labels, return_tensors="pt", padding=True,
                              truncation=True, max_length=64).to(DEVICE)
    label_emb = tmp_model(**enc).last_hidden_state[:, 0].cpu()
del tmp_model
torch.cuda.empty_cache()

norm = F.normalize(label_emb, dim=1)
sem  = (norm @ norm.T).numpy()
print("✓ Label embeddings ready")

# hierarchy ──────────────────────────────────────────
print("\n🌳 Building hierarchy from label names...")
name_edges, name_parent_map = build_hierarchy_from_names(labels, label2id)

if len(name_edges) > 0:
    print(f"✓ Found {len(name_edges)} edges from label names (preferred)")
    hierarchy_edges = name_edges
    parent_map      = name_parent_map
else:
    print("⚠ No name-based hierarchy found → using cooc+semantic fallback")
    edges_fb, pm_fb = [], defaultdict(set)
    for i in range(num_labels):
        for j in range(num_labels):
            if (i != j and freq[i] > 1.5 * freq[j]
                    and sem[i, j] > 0.45 and cooc[i, j] > 0):
                edges_fb.append((i, j))
                pm_fb[j].add(i)
    hierarchy_edges = list(set(edges_fb))
    parent_map      = pm_fb
    print(f"✓ Fallback: {len(hierarchy_edges)} edges")

print(f"\n📋 Hierarchy structure:")
for p, c in hierarchy_edges[:20]:
    print(f"   '{labels[p]}' → '{labels[c]}'")


parents_p = [p for p, _ in hierarchy_edges]
parents_c = [c for _, c in hierarchy_edges]

# ── Ancestor / depth utilities ──────────────────────────────────
def _compute_ancestors(node):
    out, stack = set(), [node]
    while stack:
        n = stack.pop()
        for p in parent_map.get(n, []):
            if p not in out:
                out.add(p)
                stack.append(p)
    return out

ancestors_dict = {i: _compute_ancestors(i)     for i in range(num_labels)}
ancestor_sets  = {i: {i} | ancestors_dict[i]   for i in range(num_labels)}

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

# ── Hierarchy diagnostics ────────────────────────────────────────
root_nodes = [i for i in range(num_labels) if depth_cache[i] == 0]
max_depth  = max(depth_cache.values()) if depth_cache else 0
print(f"\n📊 Hierarchy diagnostics:")
print(f"   Total edges : {len(hierarchy_edges)}")
print(f"   Root nodes  : {len(root_nodes)} → {[labels[i] for i in root_nodes]}")
print(f"   Max depth   : {max_depth}")
print(f"   Depth dist  : { {d: sum(1 for v in depth_cache.values() if v==d) for d in range(max_depth+1)} }")

def lowest_common_ancestor(a, b):
    common = ancestor_sets[a] & ancestor_sets[b]
    if not common:
        return None
    return max(common, key=lambda x: depth_cache[x])


# ================================================================
def labels_to_sequence(label_ids):
    if not label_ids:
        return "بدون تصنيف"
    paths = set()
    for lid in label_ids:
        name = labels[lid]
        anc  = ancestors_dict[lid]
        if not anc:
            paths.add(name)
        else:
            for a in anc:
                paths.add(f"{labels[a]} > {name}")
    res = " ; ".join(sorted(paths))
    return res if res.strip() else "بدون تصنيف"

# ================================================================
#  Dataset
# ================================================================
class HTCGenDataset(Dataset):
    def __init__(self, data, tokenizer, max_in, max_out):
        self.data      = data
        self.tokenizer = tokenizer
        self.max_in    = max_in
        self.max_out   = max_out

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item      = self.data[idx]
        text      = item["text"]
        label_ids = [label2id[l] for l in item["doc_labels"] if l in label2id]
        target    = labels_to_sequence(label_ids)

        in_enc  = self.tokenizer(text, max_length=self.max_in,
                                 truncation=True, padding="max_length",
                                 return_tensors="pt")
        out_enc = self.tokenizer(target, max_length=self.max_out,
                                 truncation=True, padding="max_length",
                                 return_tensors="pt")
        return {
            "input_ids":      in_enc["input_ids"].squeeze(0),
            "attention_mask": in_enc["attention_mask"].squeeze(0),
            "labels":         out_enc["input_ids"].squeeze(0),
        }

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model     = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
model.gradient_checkpointing_enable()
model.config.tie_word_embeddings = True
model.to(DEVICE)

train_dataset = HTCGenDataset(train_data, tokenizer, MAX_INPUT_LEN, MAX_TARGET_LEN)
val_dataset   = HTCGenDataset(val_data,   tokenizer, MAX_INPUT_LEN, MAX_TARGET_LEN)
test_dataset  = HTCGenDataset(test_data,  tokenizer, MAX_INPUT_LEN, MAX_TARGET_LEN)

sample = train_dataset[0]
print("\n✅ عينة:")
print("  input_ids shape:", sample["input_ids"].shape)
print("  labels shape:",    sample["labels"].shape)
print("  target text:",     tokenizer.decode(sample["labels"], skip_special_tokens=True))


# ================================================================
def parse_pred(seq_str):
    """تحويل النص المولَّد إلى مجموعة label-ids (leaf only)."""
    if not seq_str.strip() or seq_str == "بدون تصنيف":
        return set()
    leafs = set()
    for part in seq_str.split(" ; "):
        part = part.strip()
        if " > " in part:
            _, child = part.rsplit(" > ", 1)
            leafs.add(child.strip())
        else:
            leafs.add(part)
    return {label2id[n] for n in leafs if n in label2id}

# ================================================================
#  METRICS — نفس GAT الكامل
# ================================================================

def hierarchical_metrics(y_true, y_pred):
    """H-Precision / H-Recall / H-F1  (Macro + Micro)."""
    hP_list, hR_list = [], []
    h_tp = h_fp = h_fn = 0

    for t, p in zip(y_true, y_pred):
        T = set(np.where(t == 1)[0])
        P = set(np.where(p == 1)[0])

        T_aug, P_aug = set(T), set(P)
        for l in T: T_aug.update(ancestors_dict[l])
        for l in P: P_aug.update(ancestors_dict[l])

        inter = len(T_aug & P_aug)
        hP_list.append(inter / len(P_aug) if P_aug else 0.0)
        hR_list.append(inter / len(T_aug) if T_aug else 0.0)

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
        "h_macro_precision": hP_mac,  "h_macro_recall": hR_mac,
        "h_macro_f1":        hF1_mac,
        "h_micro_precision": hP_mic,  "h_micro_recall": hR_mic,
        "h_micro_f1":        hF1_mic,
    }


def lca_metrics(y_true, y_pred):
    """LCA-Precision / LCA-Recall / LCA-F1  (Macro + Micro)."""
    lcaP_list, lcaR_list = [], []
    l_tp = l_fp = l_fn = 0

    for t, p in zip(y_true, y_pred):
        T = set(np.where(t == 1)[0])
        P = set(np.where(p == 1)[0])

        if not T and not P:
            lcaP_list.append(1.0)
            lcaR_list.append(1.0)
            continue

        matches = 0
        for pr in P:
            matched = False
            for tr in T:
                lca = lowest_common_ancestor(pr, tr)
                if lca is not None and depth_cache[lca] > ROOT_DEPTH:
                    matched = True; break
                if pr == tr:
                    matched = True; break
            if matched:
                matches += 1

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
        "lca_macro_precision": lcaP_mac, "lca_macro_recall": lcaR_mac,
        "lca_macro_f1":        lcaF1_mac,
        "lca_micro_precision": lcaP_mic, "lca_micro_recall": lcaR_mic,
        "lca_micro_f1":        lcaF1_mic,
    }


def hier_violation_rate(y_pred_bin):
    if not parents_p:
        return 0.0
    viol, total = 0, 0
    for pi, ci in zip(parents_p, parents_c):
        # child=1 AND parent=0  → انتهاك
        child_without_parent = (
            (y_pred_bin[:, ci] == 1) & (y_pred_bin[:, pi] == 0)
        ).mean()
        viol  += child_without_parent
        total += 1
    return viol / total if total > 0 else 0.0


def safe_decode(ids_array):

    pad = tokenizer.pad_token_id
    cleaned = []
    for row in ids_array:
        cleaned.append([int(t) if t != -100 else pad for t in row])
    return tokenizer.batch_decode(cleaned, skip_special_tokens=True)


def compute_metrics(eval_pred):
    pred_ids, label_ids = eval_pred

    pred_strs   = safe_decode(pred_ids)
    target_strs = safe_decode(label_ids)

    # تحويل إلى binary
    y_true_sets = [parse_pred(t) for t in target_strs]
    y_pred_sets = [parse_pred(p) for p in pred_strs]

    y_true_bin = np.zeros((len(y_true_sets), num_labels), dtype=int)
    y_pred_bin = np.zeros((len(y_pred_sets), num_labels), dtype=int)
    for i, (ts, ps) in enumerate(zip(y_true_sets, y_pred_sets)):
        for l in ts: y_true_bin[i, l] = 1
        for l in ps: y_pred_bin[i, l] = 1

    # ── Flat ──────────────────────────────────────────────────────
    micro_f1 = f1_score(y_true_bin, y_pred_bin, average="micro", zero_division=0)
    macro_f1 = f1_score(y_true_bin, y_pred_bin, average="macro", zero_division=0)
    micro_p  = precision_score(y_true_bin, y_pred_bin, average="micro", zero_division=0)
    macro_p  = precision_score(y_true_bin, y_pred_bin, average="macro", zero_division=0)
    micro_r  = recall_score(y_true_bin, y_pred_bin, average="micro", zero_division=0)
    macro_r  = recall_score(y_true_bin, y_pred_bin, average="macro", zero_division=0)

    # ── Hierarchical ──────────────────────────────────────────────
    h_m   = hierarchical_metrics(y_true_bin, y_pred_bin)
    lca_m = lca_metrics(y_true_bin, y_pred_bin)
    viol  = hier_violation_rate(y_pred_bin)

    return {
        # Flat
        "micro_f1":        micro_f1,
        "macro_f1":        macro_f1,
        "micro_precision": micro_p,
        "macro_precision": macro_p,
        "micro_recall":    micro_r,
        "macro_recall":    macro_r,
        # H-Macro
        "h_macro_p":   h_m["h_macro_precision"],
        "h_macro_r":   h_m["h_macro_recall"],
        "h_macro_f1":  h_m["h_macro_f1"],
        # H-Micro
        "h_micro_p":   h_m["h_micro_precision"],
        "h_micro_r":   h_m["h_micro_recall"],
        "h_micro_f1":  h_m["h_micro_f1"],
        # LCA-Macro
        "lca_macro_p":   lca_m["lca_macro_precision"],
        "lca_macro_r":   lca_m["lca_macro_recall"],
        "lca_macro_f1":  lca_m["lca_macro_f1"],
        # LCA-Micro
        "lca_micro_p":   lca_m["lca_micro_precision"],
        "lca_micro_r":   lca_m["lca_micro_recall"],
        "lca_micro_f1":  lca_m["lca_micro_f1"],
        # Diagnostic
        "hier_violation": viol,
    }


def print_eval(title, m, prefix="eval_"):
    p = prefix
    print(f"\n{'='*65}")
    print(f"{title:^65}")
    print('='*65)
    print(f"  Flat")
    print(f"    Micro F1        : {m[p+'micro_f1']:.4f}")
    print(f"    Macro F1        : {m[p+'macro_f1']:.4f}  ← main")
    print(f"    Micro P/R       : {m[p+'micro_precision']:.4f} / {m[p+'micro_recall']:.4f}")
    print(f"    Macro P/R       : {m[p+'macro_precision']:.4f} / {m[p+'macro_recall']:.4f}")
    print(f"  Hierarchical (Macro)")
    print(f"    H-P / H-R / H-F1: {m[p+'h_macro_p']:.4f} / {m[p+'h_macro_r']:.4f} / {m[p+'h_macro_f1']:.4f}")
    print(f"  Hierarchical (Micro)")
    print(f"    H-P / H-R / H-F1: {m[p+'h_micro_p']:.4f} / {m[p+'h_micro_r']:.4f} / {m[p+'h_micro_f1']:.4f}")
    print(f"  LCA (Macro)")
    print(f"    P / R / F1      : {m[p+'lca_macro_p']:.4f} / {m[p+'lca_macro_r']:.4f} / {m[p+'lca_macro_f1']:.4f}")
    print(f"  LCA (Micro)")
    print(f"    P / R / F1      : {m[p+'lca_micro_p']:.4f} / {m[p+'lca_micro_r']:.4f} / {m[p+'lca_micro_f1']:.4f}")
    viol = m[p+'hier_violation']
    print(f"  Hierarchy Violation Rate : {viol:.4f}"
          f"  {'✅ Good' if viol < 0.05 else '⚠️ High'}")
    print('='*65)

# ================================================================
#  Training arguments
# ================================================================
training_args = Seq2SeqTrainingArguments(
    output_dir="./mt5_htc_gen",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=LR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACC,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    warmup_ratio=0.1,
    predict_with_generate=True,
    generation_max_length=MAX_TARGET_LEN,
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    greater_is_better=True,
    fp16=USE_FP16,
    logging_steps=50,
    save_total_limit=1,
    dataloader_num_workers=2,
    dataloader_pin_memory=True,
    report_to="none",
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
)

# ================================================================
#  التدريب
# ================================================================
print("\n🚀 Training..")
trainer.train()


val_metrics  = trainer.evaluate(val_dataset)
test_metrics = trainer.evaluate(test_dataset)

print_eval("VALIDATION RESULTS", val_metrics)
print_eval("TEST RESULTS",       test_metrics)

