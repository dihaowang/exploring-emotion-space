"""Static figures. Only the aggregate views are intended for distribution."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import numpy as np
from .data import OUT, ROOT

INK, BLUE, RUST, MUTED, GRID = '#182F40','#137875','#B44C28','#476273','#DCE5E8'
CM = LinearSegmentedColormap.from_list('ratings',[RUST,'#D6DEE0',BLUE])
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,
    'axes.spines.right':False,'axes.labelcolor':INK,'text.color':INK,'axes.edgecolor':GRID,
    'xtick.color':MUTED,'ytick.color':MUTED,'xtick.major.size':0,'ytick.major.size':0,
    'legend.frameon':False,'axes.titleweight':'bold','axes.titlepad':11,'axes.titlesize':11})


def read(key):
    return pd.read_csv(OUT/(key+'.csv'),keep_default_na=False)


def canvas(num,title,subtitle,n=2,height=5.1):
    f,axs=plt.subplots(1,n,figsize=(11,height))
    f.subplots_adjust(left=.095,right=.96,bottom=.15,top=1-1.42/height,wspace=.35)
    f.text(.045,1-.28/height,'EMOTION SPACE     /     '+num,weight='bold',color=BLUE,fontsize=9)
    f.text(.045,1-.64/height,title,weight='bold',fontsize=17)
    f.text(.045,1-.95/height,subtitle,color=MUTED,fontsize=10)
    return f,axs


def save(f,name):
    path=ROOT/'figures'
    path.mkdir(exist_ok=True)
    f.savefig(path/(name+'.png'),dpi=165,metadata={'Software':None})
    plt.close(f)


def maps(w):
    f,(a,b)=canvas('01','Valence and arousal in English words',
        'Warriner ratings for 13,915 words. The lines describe the same words used for the fit.',height=5.8)
    for ax in (a,b):
        ax.scatter(w.v_w,w.a_w,s=5,alpha=.12,c=MUTED,linewidths=0)
        ax.set(xlim=(1,9),ylim=(1,9),xticks=[1,3,5,7,9],yticks=[1,3,5,7,9],
               xlabel='Valence',ylabel='Arousal',aspect='equal')
        ax.axhline(5,lw=.8,color=MUTED,ls=':')
        ax.axvline(5,lw=.8,color=MUTED,ls=':')
    for word,offset in dict(anger=(-38,0),fear=(5,4),disgust=(6,-8),sadness=(5,-9),
                            relief=(5,-10),calm=(5,0),joy=(5,4),excitement=(-53,6)).items():
        v,y=w.set_index('word').loc[word,['v_w','a_w']]
        a.scatter(v,y,s=28,color=RUST)
        a.annotate(word,(v,y),offset,textcoords='offset points',fontsize=9,
                   bbox=dict(facecolor='white',alpha=.76,edgecolor='none',pad=.3))
    grid=np.linspace(w.v_w.min(),w.v_w.max(),200)
    for j,key,color in [(1,'Linear',BLUE),(2,'Quadratic',RUST)]:
        line=np.poly1d(np.polyfit(w.v_w,w.a_w,j))
        b.plot(grid,line(grid),color=color,lw=2,label=f'{key}   R² = {read("fits").R2.iloc[j-1]:.3f}')
    b.legend(loc='upper center',fontsize=9)
    save(f,'01-map')

    f,(a,b)=canvas('02','Different rating spreads at the same mean',
        'Warriner ratings. At right, all 61 words have a reported valence of 5.00 and exactly 20 ratings.')
    a.scatter(w.v_w,w.v_sd,s=4,color=BLUE,alpha=.16,lw=0)
    a.set(xlabel='Mean valence',ylabel='Rating SD',xlim=(1,9))
    a.axvline(5,color=RUST,ls='--',lw=1)
    sub=w.query('v_w == 5 and v_n == 20').sort_values(['v_sd','word'])
    assert len(sub)==61
    b.scatter(range(1,62),sub.v_sd,c=BLUE,s=15)
    for i in [1, len(sub)]:
        word=sub.iloc[i-1].word
        y=sub.iloc[i-1].v_sd
        b.scatter(i,y,c=RUST,s=35)
        b.annotate(f'{word}  {y:.2f}',(i,y),xytext=(0,90) if i==1 else (0,-95),
                   ha='left' if i==1 else 'right',textcoords='offset points',color=RUST,
                   arrowprops=dict(arrowstyle='-',lw=.8,color=RUST,shrinkB=5,
                                   connectionstyle='angle,angleA=0,angleB=90'))
    b.set(xlabel='Words ordered by rating SD',ylabel='Rating SD',ylim=(.6,2.6))
    save(f,'02-variation')


def stability():
    f,(a,b)=canvas('03','Overlap of nearest neighbors',
        '13,718 matched words. Both panels report the fraction of shared neighbors. The vertical scales differ.')
    r=read('overlap')
    for ax,pairs in [(a,[('W VA vs VAD','Warriner'),('NRC VA vs VAD','NRC')]),
                     (b,[('VA across','VA'),('VAD across','VAD'),('chance','Random reference')])]:
        for (c,label),color,marker in zip(pairs,[BLUE,RUST,MUTED],['o','x','.']):
            ax.plot(r.K,r[c]*100,marker=marker,label=label,color=color,ls='-' if color==BLUE else '--')
        ax.set(xscale='log',xlabel='Neighbors per word (log scale)',ylabel='Shared neighbors (%)')
        ax.set_xticks(r.K,labels=r.K)
        ax.minorticks_off()
        ax.set_ylim(bottom=0)
        ax.legend(loc='upper left',fontsize=9)
    a.set_title('Adding dominance within a lexicon')
    b.set_title('Matching across lexicons')
    save(f,'03-neighbors')

    f,axs=canvas('04','Two views of the same word vectors',
        '13,713 unit-length GloVe vectors. Color shows Warriner valence, added after projection.',height=5.6)
    coords=read('projection')
    arr=read('embedded')
    assert arr.word.equals(coords.word)
    idx=np.random.default_rng(42).permutation(len(arr))
    var=float((OUT / 'pca.txt').read_text())
    for ax,key,title in zip(axs,['PCA','UMAP'],[f'PCA  /  {var:.2%} of variance','UMAP  /  cosine distance']):
        ax.scatter(coords[key+'1'][idx],coords[key+'2'][idx],c=arr.v_w[idx],s=5,alpha=.66,
                   vmin=1,vmax=9,cmap=CM,lw=0)
        ax.set_title(title)
        ax.axis('off')
    bar=f.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(1,9),cmap=CM),
                   cax=f.add_axes([.32,.08,.36,.022]),orientation='horizontal',ticks=[1,5,9])
    bar.ax.set_xticklabels(['1   Unpleasant','5','Pleasant   9'])
    save(f,'04-projections')

    f,a=canvas('05','How closely do the distance rankings agree?',
        'Spearman correlations from 30 samples of 500 words. Lines show the range across samples and dots mark medians.',1,5.7)
    f.subplots_adjust(left=.31)
    names=['Warriner   VA vs VAD','NRC   VA vs VAD','VA   across lexicons','VAD   across lexicons',
           'Warriner   VA vs GloVe','Warriner   VAD vs GloVe','NRC   VA vs GloVe','NRC   VAD vs GloVe']
    for i,(_,v) in enumerate(read('rsa').iloc[:,1:].items()):
        col=BLUE if i<4 else RUST
        a.plot([v.min(),v.max()],[i,i],color=col,lw=2)
        a.scatter(v.median(),i,s=46,color=col)
        a.text(v.max()+.021,i,f'{v.median():.3f}',va='center',color=col)
    a.set_yticks(range(8),labels=names)
    a.set(xlim=(-.02,1.08),ylim=(7.5,-.5),xlabel='Spearman ρ')
    a.set_axisbelow(True)
    a.grid(axis='x',color=GRID)
    save(f,'05-distances')


def prediction():
    cv=read('cv')
    f, axes = canvas('06', 'Predicting emotion ratings with and without GloVe',
        'Warriner VAD, 1,117 words. Dots show mean changes. Lines span ten repetitions of five-fold cross-validation.',
        height=5.8)
    f.subplots_adjust(left=.135, wspace=.21, top=.68, bottom=.18)
    scores = cv[cv.Model.isin(['VAD', 'Combined'])]
    order = ['anger', 'sadness', 'fear', 'disgust', 'happiness']
    settings = [
        ('R2', 'Change in held-out R²', 'Higher is better', (-.004, .070), .0018),
        ('MAE', 'Change in mean absolute error', 'Lower is better, on a 1–5 scale', (-.024, .016), .001),
    ]
    for j, (metric, title, caption, limits, pad) in enumerate(settings):
        ax = axes[j]
        table = scores.pivot(index=['Target', 'seed'], columns='Model', values=metric)
        change = table.Combined - table.VAD
        ax.set_title(title)
        ax.axvline(0, color=MUTED, lw=.9, ls='--')
        ax.set_yticks(range(5), labels=[x.capitalize() for x in order] if j == 0 else ['']*5)
        ax.set(xlim=limits, ylim=(4.6, -.6), xlabel=caption)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=GRID, lw=.7)
        if j == 1:
            ax.set_xticks([-.02, -.01, 0, .01])
        for i, label in enumerate(order):
            vals = change.loc[label]
            avg = vals.mean()
            color = BLUE if (avg if j==0 else -avg) > 0 else RUST
            ax.plot([vals.min(), vals.max()], [i, i], color=color, lw=2)
            ax.scatter(avg, i, color=color, s=48, zorder=3)
            ax.text(vals.max()+pad, i, f'{avg:+.4f}', va='center', color=color, fontsize=9,
                    bbox=dict(facecolor='white', edgecolor='none', pad=.5))
    save(f, '06-predictions')

    f,axs=canvas('07','Semantic neighbors can differ in valence',
        'Six nearest GloVe neighbors per word, ordered by rank. Orange lines show the query word’s Warriner valence.',4,5.0)
    f.subplots_adjust(left=.105,wspace=.93)
    n=read('neighbors')
    data=read('embedded').set_index('word')
    for ax,q in zip(axs,['anger','fear','disgust','relief']):
        g=n.query("query == @q and space == 'GloVe' and rank <= 6")
        ax.axvline(data.loc[q,'v_w'],color=RUST,lw=1.6)
        ax.scatter(g.valence,np.arange(6),s=33,color=BLUE,zorder=3)
        ax.set_yticks(range(6),labels=g.neighbor,fontsize=8)
        ax.set(xlim=(1,9),xticks=[1,5,9],ylim=(5.4,-.6),xlabel='Valence')
        ax.set_title(q.capitalize())
        ax.spines['left'].set_visible(False)
        ax.grid(axis='y',color=GRID,lw=.7)
    save(f,'07-cases')
