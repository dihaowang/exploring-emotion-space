"""Descriptive fits, local neighborhoods, representational distances and prediction."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist
from scipy.stats import rankdata
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .data import OUT, DIM, LABELS

KS = (10, 50, 100, 500)
PAIRS = {'W VA vs VAD':(0,1), 'NRC VA vs VAD':(2,3), 'VA across':(0,2), 'VAD across':(1,3)}


def export(rows, columns, name):
    frame = pd.DataFrame(rows, columns=columns)
    frame.to_csv(OUT / (name+'.csv'), index=False)
    return frame


def describe(w, paired):
    fits, correlations = [], []
    for degree in (1, 2):
        model = np.poly1d(np.polyfit(w.v_w, w.a_w, degree))
        predicted = model(w.v_w)
        fits.append([degree, r2_score(w.a_w,predicted), np.mean((predicted-w.a_w)**2)**.5])
    export(fits, ['degree','R2','RMSE'], 'fits')
    relative = w[['word']].copy()
    for k in DIM:
        a, b = paired[k+'_w'], paired[k+'_nrc']
        correlations.append([k, a.corr(b,method='spearman'), a.corr(b)])
        groups = w.groupby((4*w[k+'_w']).round()/4)[k+'_sd']
        n = groups.transform('size')
        relative[k] = (w[k+'_sd']-groups.transform('median')).where(n>=30)
    relative.to_csv(OUT/'relative.csv',index=False)
    export(correlations, ['axis','rho','r'], 'correlations')


def nearest(A, k):
    """Call on alphabetically sorted words. Resolve boundary ties before truncating."""
    tree = cKDTree(A)
    result = np.empty((len(A),k),dtype=np.int32)
    for start in range(0,len(A),256):
        dist, indices = tree.query(A[start:start+256],k=k+2)
        for i,(r,j) in enumerate(zip(dist,indices),start):
            if r[-1]-r[-2] < 1e-10:
                j = np.asarray(tree.query_ball_point(A[i], r[-2]+1e-10))
            j = j[j!=i]
            squared = ((A[j]-A[i])**2).sum(axis=1).round(12)
            result[i] = j[np.lexsort((j,squared))[:k]]
    return result


def shared(a,b,k):
    total = 0
    for start in range(0,len(a),256):
        ids = np.concatenate([a[start:start+256,:k], b[start:start+256,:k]],axis=1)
        ids.sort(axis=1)
        total += np.count_nonzero(ids[:,1:]==ids[:,:-1])
    return total/(len(a)*k)


def neighborhoods(paired):
    full = paired.sort_values('word')
    tables, control = [], []
    for key in ['scaled','nrc']:
        A = full[[k+'_'+key for k in DIM]].to_numpy()
        va = nearest(A[:,:2],max(KS))
        tables.extend([va,nearest(A,max(KS))])
        rng = np.random.default_rng(42)
        for i in range(10):
            permuted = np.column_stack([A[:,:2],rng.permutation(A[:,2])])
            control.append([key,i,shared(va,nearest(permuted,10),10)])
    export(control,['source','draw','retention'],'shuffle')
    rows = [[k,k/(len(full)-1)]+[shared(tables[i],tables[j],k) for i,j in PAIRS.values()] for k in KS]
    export(rows,['K','chance',*PAIRS],'overlap')


def distances(d,X):
    # All four rating spaces lie on a 0.0001 grid. Squared distances in
    # grid units preserve rank ties exactly, including different offsets
    # with the same length. Cosine distances stay at full precision.
    grids = []
    for key in ['scaled', 'nrc']:
        ratings = d[[k + '_' + key for k in DIM]].to_numpy()
        grid = np.rint(ratings * 10000)
        np.testing.assert_allclose(grid / 10000, ratings, rtol=0, atol=1e-12)
        grids.extend([grid[:, :2], grid])
    rows = []
    for seed in range(42,72):
        idx = np.random.default_rng(seed).choice(len(d),500,replace=False)
        D = [pdist(grid[idx], metric='sqeuclidean') for grid in grids]
        D.append(pdist(X[idx],metric='cosine'))
        R = np.corrcoef([rankdata(v) for v in D])
        rows.append([seed,*[R[i,j] for i,j in PAIRS.values()],*R[:4,4]])
    export(rows,['seed',*PAIRS,'W VA / G','W VAD / G','NRC VA / G','NRC VAD / G'],'rsa')
    rows = []
    for q in ['anger','fear','disgust','relief']:
        i = d.index[d.word.eq(q)][0]
        for name,A,metric in [('VAD',d[['v_w','a_w','d_w']].to_numpy(),'euclidean'),
                              ('GloVe',X,'cosine')]:
            dist = cdist(A[[i]],A,metric=metric)[0]
            dist[i] = np.inf
            for rank,j in enumerate(np.lexsort((d.word.to_numpy(),dist.round(12)))[:10],1):
                rows.append([q,name,rank,d.word.iloc[j],dist[j],d.v_w.iloc[j]])
    export(rows,['query','space','rank','neighbor','distance','valence'],'neighbors')


def evaluate(data,features,targets):
    y = data[targets].to_numpy()
    rows = []
    with threadpool_limits(limits=1):
        for seed in range(42,52):
            splits = list(KFold(5,shuffle=True,random_state=seed).split(data))
            held_out = np.concatenate([test for _, test in splits])
            assert np.array_equal(np.sort(held_out), np.arange(len(data)))
            assert all(not np.intersect1d(train, test).size for train, test in splits)
            for label,F in {'Mean':np.ones((len(data),1)),**features}.items():
                pred = np.full(y.shape,np.nan)
                for train,test in splits:
                    model = (DummyRegressor() if label=='Mean' else
                             make_pipeline(StandardScaler(),Ridge(alpha=10)))
                    model.fit(F[train],y[train])
                    pred[test] = model.predict(F[test])
                assert np.isfinite(pred).all()
                r2 = r2_score(y,pred,multioutput='raw_values')
                mae = mean_absolute_error(y,pred,multioutput='raw_values')
                rows.extend([seed,label,k,r,e] for k,r,e in zip(targets,r2,mae))
    return rows


def prediction(d,t,X):
    dims = [k+'_'+suffix for suffix in ['w','nrc'] for k in DIM]
    rows = evaluate(d,{'GloVe':X},dims)
    ids = pd.Index(d.word).get_indexer(t.word)
    assert (ids>=0).all() and np.array_equal(d.word.to_numpy()[ids],t.word)
    W,Z = t[['v_w','a_w','d_w']].to_numpy(), X[ids]
    features = {'V':W[:,:1], 'VA':W[:,:2], 'VAD':W, 'GloVe':Z, 'Combined':np.column_stack([W,Z])}
    # Exploratory sensitivity checks use the same folds as the original fits.
    # Fixed scale midpoints keep this transformation independent of test rows.
    nrc = t[['v_nrc','a_nrc','d_nrc']].to_numpy()
    features['NRC'] = nrc
    features['NRC+G'] = np.column_stack([nrc, Z])
    for name, A in [('W2', (W - 5) / 4), ('NRC2', nrc)]:
        v, a, d_score = A.T
        quadratic = np.column_stack([A, A**2, v*a, v*d_score, a*d_score])
        features[name] = quadratic
        features[name + '+G'] = np.column_stack([quadratic, Z])
    rows += evaluate(t,features,LABELS)
    export(rows,['seed','Model','Target','R2','MAE'],'cv')
