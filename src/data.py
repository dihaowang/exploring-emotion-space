"""Build aligned tables from licensed local archives. No network access."""
import csv
import hashlib
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
INPUT = Path(os.environ.get('EMOTION_INPUTS', ROOT / 'inputs')).resolve()
DIM = ['v', 'a', 'd']
LABELS = ['happiness', 'anger', 'sadness', 'fear', 'disgust']


def table(archive, suffix, **options):
    with ZipFile(INPUT / archive) as z:
        matches = [p for p in z.namelist() if p.endswith(suffix)
                   and '__MACOSX' not in p and not Path(p).name.startswith('._')]
        if len(matches) != 1:
            raise ValueError(f'Expected a unique {suffix} in {archive}')
        with z.open(matches[0]) as stream:
            return pd.read_csv(stream, keep_default_na=False, low_memory=False, **options)


def read_data():
    OUT.mkdir(exist_ok=True)
    spec = ['warriner2013.zip', 'NRC-VAD-Lexicon-v2.1.zip',
            'L2_Discrete_Emotion_Norms_2026.zip', 'glove.2024.wikigiga.50d.zip']
    with (OUT / 'inputs.sha256').open('w') as log:
        for name in spec:
            with (INPUT / name).open('rb') as f:
                print(hashlib.file_digest(f, 'sha256').hexdigest(), name, file=log)
    w = table(spec[0], 'BRM-emot-submit.csv')
    mapping = {'Word': 'word'}
    for k in DIM:
        for metric, col in [('Mean', 'w'), ('SD', 'sd'), ('Rat', 'n')]:
            mapping[f'{k.upper()}.{metric}.Sum'] = f'{k}_{col}'
    w = w[list(mapping)].rename(columns=mapping)
    n = table(spec[1], 'unigrams-NRC-VAD-Lexicon-v2.1.txt', sep='\t', quoting=csv.QUOTE_NONE)
    assert list(n) == ['term', 'valence', 'arousal', 'dominance']
    n.columns = ['word','v_nrc','a_nrc','d_nrc']
    for k in DIM:
        assert w[k+'_w'].between(1,9).all() and n[k+'_nrc'].between(-1,1).all()
        # Match the six-decimal input tables so equal distances retain their ties.
        w[k+'_scaled'] = ((w[k+'_w'] - 5) / 4).round(6)
    l2 = table(spec[2], 'L2_DiscreteEmotion_Norms_AllVars.csv')
    l2 = l2.loc[l2.Word.str.strip().ne('')].copy()
    assert l2.Sad_Mean.equals(l2['Sad_Mean.1'])
    l2 = l2[['Word','Hap_Mean','Ang_Mean','Sad_Mean','Fear_Mean','Disg_Mean','Valence','Arousal']]
    l2.columns = ['word', *LABELS, 'V', 'A']
    for key in list(l2)[1:]:
        l2[key] = pd.to_numeric(l2[key])
    assert l2[LABELS].apply(lambda x: x.between(1,5)).all().all()
    ref = w.merge(l2, validate='1:1', on='word')
    assert len(ref) == len(l2) == 1122
    assert ref.v_w.equals(ref.V) and ref.a_w.equals(ref.A)
    paired = w.merge(n, on='word', validate='1:1')
    assert (len(w), len(n), len(paired)) == (13915,44728,13718)
    # Case-sensitive lexical joins first. Only then match uncased embeddings.
    lower = paired.word.str.lower()
    assert lower.is_unique
    wanted = set(lower)
    vectors = {}
    with ZipFile(INPUT / spec[3]) as z:
        member, = [f for f in z.namelist() if f.endswith('.txt') and '__MACOSX' not in f]
        with z.open(member) as f:
            for line in f:
                token, values = line.split(maxsplit=1)
                token = token.decode()
                if token in wanted:
                    vec = np.fromstring(values.decode(), sep=' ', dtype=np.float32)
                    assert vec.shape == (50,) and np.isfinite(vec).all() and np.linalg.norm(vec)>0
                    vectors[token] = vec
    d = paired.loc[lower.isin(vectors)].reset_index(drop=True)
    X = np.stack([vectors[x] for x in d.word.str.lower()]).astype(float)
    t = d.merge(l2[['word',*LABELS]], on='word', validate='1:1')
    assert len(paired.merge(l2, on='word', validate='1:1')) == 1117
    assert X.shape == (13713,50) and len(t) == 1117
    for name, frame in [('w',w),('paired',paired),('embedded',d),('l2',t)]:
        frame.to_csv(OUT / (name+'.csv'), index=False)
    np.save(OUT/'vectors.npy', X)


def load():
    w, paired, d, t = [pd.read_csv(OUT/(name+'.csv'), keep_default_na=False)
                       for name in ('w','paired','embedded','l2')]
    X = np.load(OUT/'vectors.npy', allow_pickle=False)
    return w, paired, d, t, X
