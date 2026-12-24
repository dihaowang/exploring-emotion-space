"""Two-dimensional views only. Neither projection enters a predictive model."""
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from umap import UMAP
from .data import OUT


def project(d, X):
    unit = normalize(X)
    pca = PCA(n_components=2, svd_solver='full')
    view = d[['word']].copy()
    view[['PCA1','PCA2']] = pca.fit_transform(unit)
    (OUT / 'pca.txt').write_text(str(pca.explained_variance_ratio_.sum()))
    model = UMAP(metric='cosine', n_neighbors=30, min_dist=.15, random_state=42,
                 n_jobs=1, compatibility_layout=True)
    view[['UMAP1','UMAP2']] = model.fit_transform(unit)
    view.to_csv(OUT/'projection.csv', index=False)
