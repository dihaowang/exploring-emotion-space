"""Rebuild all results from four local archives."""
from src import analysis, data, figures, checks


def main():
    if not __debug__:
        raise RuntimeError('Run without optimization so all checks are active.')
    print('Reading archives and matching words')
    data.read_data()
    w, paired, d, t, X = data.load()
    print('Fitting curves and comparing neighborhoods')
    analysis.describe(w, paired)
    analysis.neighborhoods(paired)
    print('Sampling word pairs and fitting held-out models')
    analysis.distances(d, X)
    analysis.prediction(d, t, X)
    print('Projecting vectors with PCA and UMAP')
    from src.project import project
    project(d, X)
    print('Drawing figures')
    figures.maps(w)
    figures.stability()
    figures.prediction()
    checks.verify()
    print('All checks passed.')


if __name__ == '__main__':
    main()
