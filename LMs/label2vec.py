#!/usr/bin/env python3
"""

Convert a CSV (one label/text per line) to a GloVe embeddings matrix and save as .npy.

Usage example:
  python csv_to_glove_embeddings.py --csv labels.csv --glove glove.6B.50d.txt --outdir out --basename mylabels

If you already have a word2vec format file (converted from GloVe), pass --word2vec to prefer loading via gensim.KeyedVectors.
"""

import os
import argparse
import csv
from typing import List, Dict, Tuple, Set
import numpy as np
import pandas as pd
# Try importing gensim (optional)
try:
    from gensim.models import KeyedVectors
    from gensim.utils import simple_preprocess
    _HAS_GENSIM = True
except Exception:
    _HAS_GENSIM = False

def read_csv_labels(csv_path: str, column: int = 0, has_header: bool = False) -> List[str]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"The CSV file does not exist: {csv_path}")
    # labels = []
    df = pd.read_csv(csv_path)
    labels = df['label'].astype(str).tolist()
    print(f"Loaded {len(labels)} labels from {csv_path}")
    print(f"Labels: {labels}")
    return labels

def load_glove_subset(glove_path: str, wanted_words: Set[str]) -> Tuple[Dict[str, np.ndarray], int]:
    """
    Scan GloVe text line-by-line, extracting only the wanted_words.
    Returns (found_map, dim)
    """
    if not os.path.exists(glove_path):
        raise FileNotFoundError(f"The glove file does not exist: {glove_path}")
    found = {}
    dim = None
    remaining = set(wanted_words)
    with open(glove_path, 'r', encoding='utf8') as f:
        for line in f:
            parts = line.rstrip().split()
            if len(parts) < 2:
                continue
            word = parts[0]
            if word in wanted_words:
                vec = np.asarray(parts[1:], dtype=np.float32)
                if dim is None:
                    dim = vec.shape[0]
                found[word] = vec
                remaining.discard(word)
                if not remaining:
                    break
    if dim is None:
        # Try to infer dim from the first line
        with open(glove_path, 'r', encoding='utf8') as f2:
            first = f2.readline().strip().split()
            if len(first) > 1:
                dim = len(first) - 1
            else:
                raise ValueError("The GloVe file dimension cannot be parsed.")
    return found, dim

def load_keyedvectors_if_available(word2vec_path: str):
    if not _HAS_GENSIM:
        raise ImportError("Gensim is not installed; KeyedVectors cannot be used. Please install gensim or do not pass the --word2vec argument.")
    if not os.path.exists(word2vec_path):
        raise FileNotFoundError(f"The word2vec file does not exist: {word2vec_path}")
    print(f"Loading KeyedVectors from {word2vec_path} ...")
    kv = KeyedVectors.load_word2vec_format(word2vec_path, binary=True)
    print(f"Loaded KeyedVectors: vector_size={kv.vector_size}, vocab={len(kv.key_to_index)}")
    return kv

def tokenize(text: str, lowercase: bool = True) -> List[str]:
    if text is None:
        return []
    s = text.strip()
    if lowercase:
        s = s.lower()
    # If gensim is available, use simple_preprocess for better normalization; otherwise split on whitespace and filter out empties
    if _HAS_GENSIM:
        toks = simple_preprocess(s, deacc=False)
    else:
        toks = [t for t in s.split() if t != ""]
    return toks

def labels_to_matrix(
    labels: List[str],
    glove_path: str = None,
    word2vec_path: str = None,
    oov_strategy: str = 'zero',
    lowercase: bool = True,
    outdir: str = '.',
    basename: str = 'labels'
) -> Tuple[np.ndarray, List[str]]:
    """
    Main flow: convert labels -> [N, D] matrix and save the merged npy and individual npy files per label.
    Returns (matrix, saved_paths_list)
    """
    os.makedirs(outdir, exist_ok=True)
    # tokens per label
    toks_per_label = [tokenize(l, lowercase=lowercase) for l in labels]
    # Collect all tokens that need to be looked up
    wanted = set()
    for toks in toks_per_label:
        wanted.update(toks)

    # 1) If word2vec_path provided and gensim is available, prefer KeyedVectors
    kv = None
    dim = None
    is_kv = False
    # if word2vec_path:
    #     if not _HAS_GENSIM:
    #         raise ImportError("You passed --word2vec but gensim is not installed; install gensim or do not pass word2vec.")
    #     kv = load_keyedvectors_if_available(word2vec_path)
    #     dim = kv.vector_size
    #     is_kv = True
    if glove_path:
        # 2) Use on-demand GloVe scan (suitable for small vocabularies)
        if not glove_path:
            raise ValueError("no glove_path or word2vec_path。")
        found_map, dim = load_glove_subset(glove_path, wanted)
        kv = found_map  # treat as dict
        is_kv = False

    rng = np.random.RandomState(12345)
    all_label_vecs = []
    saved_paths = []
    for idx, toks in enumerate(toks_per_label):
        vecs = []
        for t in toks:
            vec = None
            if is_kv:
                # gensim.KeyedVectors support 'in' and kv[t]
                if t in kv:
                    vec = kv[t]
            else:
                vec = kv.get(t, None)  # kv is dict from load_glove_subset
            if vec is None:
                if oov_strategy == 'zero':
                    vec = np.zeros((dim,), dtype=np.float32)
                elif oov_strategy == 'random':
                    vec = rng.normal(scale=0.01, size=(dim,)).astype(np.float32)
                else:
                    raise ValueError("oov_strategy must be 'zero' or 'random'")
            vecs.append(np.asarray(vec, dtype=np.float32))
        if len(vecs) == 0:
            token_matrix = np.zeros((0, dim), dtype=np.float32)
            label_vec = np.zeros((dim,), dtype=np.float32)
        else:
            token_matrix = np.vstack(vecs)
            label_vec = token_matrix.mean(axis=0)
        all_label_vecs.append(label_vec)
        # Save each label's token_matrix (optional) and the label vec
        token_path = os.path.join(outdir, f"{basename}_{idx}_token.npy")
        label_path = os.path.join(outdir, f"{basename}_{idx}.npy")
        np.save(token_path, token_matrix)
        np.save(label_path, label_vec)
        saved_paths.append(label_path)

    matrix = np.vstack(all_label_vecs)  # [N, dim]
    merged_path = os.path.join(outdir, f"{basename}_all.npy")
    np.save(merged_path, matrix)
    print(f"Saved merged embedding matrix to: {merged_path}  (shape: {matrix.shape})")
    return matrix, saved_paths

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv",default="dataset/delve/label_description.csv", help="Input CSV file path (one label per row)")
    p.add_argument("--col", type=int, default=1, help="Which CSV column to read (default is index 1; index 0 for first column)")
    p.add_argument("--has_header", action="store_true", help="Pass this flag if the CSV has a header row")
    p.add_argument("--glove", type=str, default="word2vec/glove6B/glove.6B.50d.txt", help="GloVe txt path")
    p.add_argument("--word2vec", default="word2vec/GoogleNews-vectors-negative300.bin.gz", type=str, help="Path to converted Word2Vec binary (primary choice)")
    p.add_argument("--outdir", default="dataset/delve/label", type=str, help="Output directory")
    p.add_argument("--basename", type=str, default="labels", help="Base name for output files")
    p.add_argument("--oov", type=str, default="zero", choices=["zero", "random"], help="OOV strategy")
    p.add_argument("--lowercase", action="store_true", help="Convert text to lowercase before processing")
    return p.parse_args()

def main():
    args = parse_args()
    labels = read_csv_labels(args.csv, column=args.col, has_header=args.has_header)
    print(f"Read {len(labels)} labels from {args.csv}")
    matrix, saved = labels_to_matrix(
        labels,
        glove_path=args.glove,
        word2vec_path=args.word2vec,
        oov_strategy=args.oov,
        lowercase=args.lowercase,
        outdir=args.outdir,
        basename=args.basename
    )
    print("Done. Matrix shape:", matrix.shape)
    # Simple display of the first 5 labels and their first vector element (example)
    for i, lab in enumerate(labels[:5]):
        print(f"[{i}] {lab} -> saved {saved[i]}")

if __name__ == "__main__":
    main()
