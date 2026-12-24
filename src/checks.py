"""Numerical regression checks for the reference archives."""
import numpy as np
import pandas as pd
from PIL import Image
from .data import ROOT, OUT, LABELS


def verify():
    def read(name):
        return pd.read_csv(OUT / (name+'.csv'), keep_default_na=False)

    def close(a,b):
        np.testing.assert_allclose(a, b, atol=.000051, rtol=0)

    for name, count in zip(['w','paired','embedded','l2'],[13915,13718,13713,1117]):
        frame = read(name)
        assert frame.word.is_unique and len(frame)==count
        assert np.isfinite(frame.drop(columns='word').to_numpy()).all()
    assert read('projection').word.equals(read('embedded').word)
    assert np.isfinite(read('projection').iloc[:,1:].to_numpy()).all()
    close(read('fits').R2, [.0342,.1430])
    close(read('overlap').iloc[0,2:], [.1601,.1531,.0023,.0026])
    assert len(read('rsa'))==30
    neighbors=read('neighbors')
    assert len(neighbors)==80 and (neighbors['query']!=neighbors.neighbor).all()
    assert neighbors.groupby(['query','space']).neighbor.nunique().eq(10).all()
    cv=read('cv')
    assert len(cv)==720 and np.isfinite(cv[['R2','MAE']].to_numpy()).all()
    assert cv.groupby(['Model','Target']).seed.nunique().eq(10).all()
    sub=cv[cv.Target.isin(LABELS)].pivot(index=['Target','seed'],columns='Model',values='R2')
    assert sub.shape==(50,12) and sub.notna().all().all()
    gain=(sub.Combined-sub.VAD).groupby('Target').mean()
    close(gain.loc[LABELS], [.0074,.0496,.0287,.0273,.0130])
    assert set(cv.seed) == set(range(42, 52))
    assert not cv.duplicated(['seed', 'Target', 'Model']).any()
    mae = cv[cv.Target.isin(LABELS)].pivot(index=['Target','seed'], columns='Model', values='MAE')
    delta_mae = (mae.Combined - mae.VAD).groupby('Target').mean()
    close(delta_mae.loc[LABELS], [.0013,-.0178,-.0171,-.0087,-.0133])
    for key, expected in [('W2', .0420), ('NRC', .0453), ('NRC2', .0417)]:
        change = (sub[key + '+G'] - sub[key]).groupby('Target').mean()
        close(change.loc['anger'], expected)
    close(read('rsa').iloc[:,1:3].median(), [.9292,.9022])
    for key in ['01-map','02-variation','03-neighbors','04-projections',
                '05-distances','06-predictions','07-cases']:
        with Image.open(ROOT / 'figures' / (key+'.png')) as img:
            img.verify()
