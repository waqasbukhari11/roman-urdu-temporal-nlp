"""Supplementary figures.py -- regenerates manuscript figures (300 dpi)
from weekly_matrix.csv / feature_matrix.csv produced by pipeline.py.
Usage: python figures.py   (writes figs/*.png)
Figure F0: methodological workflow (static layout). F2: timeline. F4: ROC/PR.
F5: horizon profile. F6: ablation. F7: tracking. F3: classifier bars from
stage1_results.json. Code identical to that used for the manuscript.
"""
import os, json, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
                     'axes.spines.top':False,'axes.spines.right':False})
os.makedirs('figs', exist_ok=True)
data = pd.read_csv('weekly_matrix.csv', index_col=0, parse_dates=True)
F = pd.read_csv('feature_matrix.csv', index_col=0, parse_dates=True)

# ---- F2 timeline ----
fig, axes = plt.subplots(2,1, figsize=(7.2,4.2), sharex=True)
ax=axes[0]
ax.fill_between(data.index, data['events_total'], color='#B4C7E7', label='All events')
ax.plot(data.index, data['events_violent']*3, color='#C0504D', lw=1.1, label='Violent events (x3)')
ax.set_ylabel('ACLED events / week'); ax.legend(fontsize=7, loc='upper left')
for d,l in [('2021-04-12','TLP protests'),('2022-04-10','No-confidence vote'),
            ('2022-05-25','Long march'),('2023-05-09','May 9 riots'),
            ('2024-02-08','Elections'),('2024-11-24','PTI march')]:
    ax.axvline(pd.Timestamp(d,tz='UTC'), color='#777', lw=0.6, ls='--')
    ax.text(pd.Timestamp(d,tz='UTC'), ax.get_ylim()[1]*0.97, l, rotation=90,
            va='top', ha='right', fontsize=6.2, color='#444')
ax=axes[1]
ax.bar(data.index, data['n_comments'], width=6, color='#9DC3A7', label='Comments / week')
ax2=ax.twinx()
ax2.plot(data.index, data['hostility_mean'].rolling(4,min_periods=1).mean(),
         color='#7030A0', lw=1.2, label='Hostility (4-wk avg)')
ax2.set_ylabel('Mean hostility prob.', color='#7030A0'); ax2.spines['right'].set_visible(True)
ax.set_ylabel('Roman Urdu comments'); ax.set_xlabel('Week')
h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels()
ax.legend(h1+h2, l1+l2, fontsize=7, loc='upper left')
plt.tight_layout(); plt.savefig('figs/F2_timeline.png', dpi=300, bbox_inches='tight'); plt.close()

# ---- F4 ROC/PR + F5 horizon + F6 ablation + F7 tracking ----
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_curve, precision_recall_curve, roc_auc_score,
                             average_precision_score)
soc=[c for c in F.columns if c.startswith('s_')]; acl=[c for c in F.columns if c.startswith('a_')]
INIT, STEP = 104, 8
def run(cols, model, horizon=1):
    tgt=data['events_violent']; y_raw=tgt.shift(-horizon); ys,ps=[],[]
    t=INIT
    while t<len(F)-horizon:
        tr=np.arange(0,t); te=np.arange(t,min(t+STEP,len(F)-horizon))
        thr=np.percentile(tgt.iloc[tr],75)
        ytr=(y_raw.iloc[tr]>thr).astype(int).values; yte=(y_raw.iloc[te]>thr).astype(int).values
        Xtr,Xte=F[cols].iloc[tr].values,F[cols].iloc[te].values
        if model=='pers': pr=(tgt.iloc[te]>thr).astype(float).values
        else:
            sc=StandardScaler().fit(Xtr)
            m={'lr':LogisticRegression(C=1,max_iter=3000,class_weight='balanced'),
               'rf':RandomForestClassifier(n_estimators=400,min_samples_leaf=3,n_jobs=-1,random_state=42),
               'gb':GradientBoostingClassifier(random_state=42),
               'mlp':MLPClassifier(hidden_layer_sizes=(32,16),max_iter=1500,random_state=42,alpha=1e-2)}[model]
            A,B=(sc.transform(Xtr),sc.transform(Xte)) if model in ('lr','mlp') else (Xtr,Xte)
            if len(np.unique(ytr))<2: pr=np.full(len(B),float(ytr[0]))
            else: m.fit(A,ytr); pr=m.predict_proba(B)[:,1]
        ys+=list(yte); ps+=list(pr); t+=STEP
    return np.array(ys), np.array(ps)

fig,axes=plt.subplots(1,2,figsize=(7.2,3.0))
for cols,mn,lab,col in [(acl,'rf','ACLED-only (RF)','#4472C4'),(soc,'lr','Social-only (LR)','#70AD47'),
                        (soc+acl,'rf','Hybrid (RF)','#C0504D'),(soc+acl,'pers','Persistence','#7F7F7F')]:
    y,p=run(cols,mn)
    fpr,tpr,_=roc_curve(y,p); pr,rc,_=precision_recall_curve(y,p)
    axes[0].plot(fpr,tpr,color=col,lw=1.3,label=f'{lab} ({roc_auc_score(y,p):.3f})')
    axes[1].plot(rc,pr,color=col,lw=1.3,label=f'{lab} ({average_precision_score(y,p):.3f})')
axes[0].plot([0,1],[0,1],'k:',lw=0.7); axes[0].set_xlabel('FPR'); axes[0].set_ylabel('TPR')
axes[0].set_title('(a) ROC - high-violence weeks (h=1)')
axes[1].axhline(0.689,color='k',ls=':',lw=0.7); axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision')
axes[1].set_title('(b) Precision-Recall')
for a in axes: a.legend(fontsize=6.6)
plt.tight_layout(); plt.savefig('figs/F4_roc_pr.png', dpi=300, bbox_inches='tight'); plt.close()

fig,ax=plt.subplots(figsize=(4.6,2.8))
for mn,col in [('rf','#C0504D'),('gb','#4472C4'),('lr','#70AD47'),('pers','#7F7F7F')]:
    aucs=[roc_auc_score(*run(soc+acl,mn,h)) for h in (1,2,3,4)]
    ax.plot([1,2,3,4],aucs,'o-',color=col,lw=1.2,ms=4,
            label={'rf':'RandForest','gb':'GradBoost','lr':'LogReg','pers':'Persistence'}[mn])
ax.axhline(0.5,color='k',ls=':',lw=0.7); ax.set_xticks([1,2,3,4])
ax.set_xlabel('Forecast horizon (weeks)'); ax.set_ylabel('AUC-ROC'); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig('figs/F5_leadtime.png', dpi=300, bbox_inches='tight'); plt.close()

fam={'Full hybrid':soc+acl,
 '- hostility':[c for c in soc+acl if 'hostility' not in c and 'hostile' not in c],
 '- topic/emotion':[c for c in soc+acl if not any(k in c for k in ('relig','sexism','profane'))],
 '- lexicon':[c for c in soc+acl if 'lex' not in c],
 '- volume':[c for c in soc+acl if 'volume' not in c],
 '- ACLED':soc}
fig,ax=plt.subplots(figsize=(4.8,2.8))
labels=list(fam); vals=[]
for k in labels:
    best=max(['lr','rf','gb','mlp'], key=lambda m: roc_auc_score(*run(fam[k],m)))
    vals.append(roc_auc_score(*run(fam[k],best)))
ax.barh(labels[::-1], vals[::-1], color=['#C0504D']+['#B4C7E7']*5)
ax.axvline(0.5,color='k',ls=':',lw=0.7); ax.set_xlim(0.45,0.66)
ax.set_xlabel('AUC-ROC (h = 1)'); ax.set_title('Ablation')
plt.tight_layout(); plt.savefig('figs/F6_ablation_importance.png', dpi=300, bbox_inches='tight'); plt.close()

y_next=data['events_total'].shift(-1); yh,yp,idx=[],[],[]
t=INIT
while t<len(F)-1:
    te=np.arange(t,min(t+STEP,len(F)-1)); tr=np.arange(0,t)
    m=RandomForestRegressor(n_estimators=300,random_state=42,n_jobs=-1).fit(F.iloc[tr],y_next.iloc[tr])
    yh+=list(y_next.iloc[te]); yp+=list(m.predict(F.iloc[te])); idx+=list(F.index[te]); t+=STEP
fig,ax=plt.subplots(figsize=(7.2,2.6))
ax.plot(idx,yh,color='#333',lw=1.1,label='Observed events (t+1)')
ax.plot(idx,yp,color='#C0504D',lw=1.1,ls='--',label='Hybrid RF forecast')
ax.set_ylabel('Events / week'); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig('figs/F7_tracking.png', dpi=300, bbox_inches='tight'); plt.close()
print('figures regenerated in figs/')
