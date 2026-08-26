"""
Supplementary Code -- Full Reproducible Pipeline
Paper: A Low-Resource NLP and Computational Social-Science Framework for
Detecting Social-Media Escalation Indicators and Forecasting Their Temporal
Association with Offline Unrest (Roman Urdu, Pakistan 2021-2024)

Inputs (same directory):
  ruhsold/                          clone of github.com/haroonshakeel/roman_urdu_hate_speech
  roman_urdu_comments_2021_2024.csv collected via collect_youtube_comments.py (supplementary)
  pakistan_2021_2024.csv            ACLED Pakistan export (2021-2024)

Outputs: stage results JSON, weekly_matrix.csv, feature_matrix.csv, figs/*.png
Requires: scikit-learn, pandas, numpy, scipy, matplotlib, joblib
Run: python pipeline.py
"""
import pandas as pd, numpy as np, re, json, joblib, warnings, os
warnings.filterwarnings('ignore')
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (f1_score, accuracy_score, roc_auc_score,
    average_precision_score, brier_score_loss, mean_absolute_error, mean_squared_error)

RNG = 42

def clean(s):
    s = str(s).lower()
    s = re.sub(r'http\S+|www\.\S+', ' ', s)
    s = re.sub(r'[^a-z0-9\s]', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()

# ================= STAGE 1: Layer-1 classifiers (RUHSOLD) =================
def stage1():
    def load(task):
        tr = pd.read_csv(f'ruhsold/task_{task}_train.tsv', sep='\t', header=None,
                         names=['text','label'], quoting=3)
        te = pd.read_csv(f'ruhsold/task_{task}_test.tsv', sep='\t', header=None,
                         names=['text','label'], quoting=3)
        for d in (tr, te): d['text'] = d['text'].map(clean)
        return tr, te
    res = {}
    tr, te = load(1)
    word = TfidfVectorizer(ngram_range=(1,2), max_features=60000, sublinear_tf=True, min_df=2)
    char = TfidfVectorizer(analyzer='char_wb', ngram_range=(2,5), max_features=80000,
                           sublinear_tf=True, min_df=2)
    Xtr = hstack([word.fit_transform(tr.text), char.fit_transform(tr.text)]).tocsr()
    Xte = hstack([word.transform(te.text), char.transform(te.text)]).tocsr()
    for name, m in {
        'LR': LogisticRegression(C=4, max_iter=2000, class_weight='balanced'),
        'LinearSVC': LinearSVC(C=1, class_weight='balanced'),
        'RF': RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RNG)}.items():
        m.fit(Xtr, tr.label); pred = m.predict(Xte)
        res[f'task1_{name}'] = {'macro_f1': round(f1_score(te.label, pred, average='macro'),4),
                                'accuracy': round(accuracy_score(te.label, pred),4)}
    clf1 = LogisticRegression(C=4, max_iter=2000, class_weight='balanced').fit(Xtr, tr.label)
    tr2, te2 = load(2)
    word2 = TfidfVectorizer(ngram_range=(1,2), max_features=60000, sublinear_tf=True, min_df=2)
    char2 = TfidfVectorizer(analyzer='char_wb', ngram_range=(2,5), max_features=80000,
                            sublinear_tf=True, min_df=2)
    Xtr2 = hstack([word2.fit_transform(tr2.text), char2.fit_transform(tr2.text)]).tocsr()
    Xte2 = hstack([word2.transform(te2.text), char2.transform(te2.text)]).tocsr()
    clf2 = LogisticRegression(C=4, max_iter=2000, class_weight='balanced').fit(Xtr2, tr2.label)
    pred2 = clf2.predict(Xte2)
    res['task2_LR'] = {'macro_f1': round(f1_score(te2.label, pred2, average='macro'),4),
                       'accuracy': round(accuracy_score(te2.label, pred2),4)}
    joblib.dump({'word':word,'char':char,'clf1':clf1,'word2':word2,'char2':char2,'clf2':clf2},
                'classifiers.joblib')
    json.dump(res, open('stage1_results.json','w'), indent=2)
    print('stage1:', res)

# ============ STAGE 2: corpus scoring -> weekly feature matrix ============
def stage2():
    M = joblib.load('classifiers.joblib')
    lex = set(w.strip().lower() for w in open('ruhsold/Hate_Words_RomanUrdu_Lower.txt') if w.strip())
    df = pd.read_csv('roman_urdu_comments_2021_2024.csv')
    df['published_at'] = pd.to_datetime(df['published_at'], utc=True)
    df['ctext'] = df['text'].map(clean); df = df[df['ctext'].str.len() > 0].copy()
    X1 = hstack([M['word'].transform(df.ctext), M['char'].transform(df.ctext)]).tocsr()
    df['p_hostile'] = M['clf1'].predict_proba(X1)[:,0]
    X2 = hstack([M['word2'].transform(df.ctext), M['char2'].transform(df.ctext)]).tocsr()
    P2 = M['clf2'].predict_proba(X2); c2 = list(M['clf2'].classes_)
    for lbl, name in [(2,'p_relig'),(3,'p_sexism'),(4,'p_profane')]:
        df[name] = P2[:, c2.index(lbl)]
    toks = df['ctext'].str.split()
    df['lex_density'] = toks.map(lambda ws: sum(w in lex for w in ws)/max(len(ws),1))
    df['like_count'] = df['like_count'].fillna(0).clip(lower=0)
    def lw(d):
        w = 1.0 + d['like_count'].to_numpy(dtype=float)
        return float(np.average(d['p_hostile'], weights=w)) if len(d) else np.nan
    g = df.set_index('published_at').groupby(pd.Grouper(freq='W-MON'))
    wk = pd.DataFrame({
        'n_comments': g.size(), 'hostility_mean': g['p_hostile'].mean(),
        'hostile_share': g['p_hostile'].apply(lambda s: (s>0.5).mean()),
        'relig_mean': g['p_relig'].mean(), 'sexism_mean': g['p_sexism'].mean(),
        'profane_mean': g['p_profane'].mean(), 'lex_density': g['lex_density'].mean(),
        'like_w_host': g.apply(lw)})
    wk['log_volume'] = np.log1p(wk['n_comments'])
    ac = pd.read_csv('pakistan_2021_2024.csv', low_memory=False)
    ac['event_date'] = pd.to_datetime(ac['event_date'], utc=True)
    violent = ['Riots','Battles','Violence against civilians','Explosions/Remote violence']
    ga = ac.set_index('event_date').groupby(pd.Grouper(freq='W-MON'))
    aw = pd.DataFrame({'events_total': ga.size(), 'fatalities': ga['fatalities'].sum()})
    aw['events_violent'] = ac[ac.event_type.isin(violent)].set_index('event_date') \
        .groupby(pd.Grouper(freq='W-MON')).size()
    aw['events_protest'] = ac[ac.event_type=='Protests'].set_index('event_date') \
        .groupby(pd.Grouper(freq='W-MON')).size()
    aw = aw.fillna(0)
    data = wk.join(aw, how='outer').loc['2021-01-04':'2024-12-28']
    soc = ['hostility_mean','hostile_share','relig_mean','sexism_mean','profane_mean',
           'lex_density','like_w_host']
    data[soc] = data[soc].ffill(limit=2)              # sparse-week smoothing (disclosed)
    data['n_comments'] = data['n_comments'].fillna(0)
    data['log_volume'] = np.log1p(data['n_comments'])
    data = data.fillna(0)
    data.to_csv('weekly_matrix.csv'); print('stage2: weekly matrix', data.shape)

# ================= STAGE 3: rolling-origin experiments =================
INIT, STEP = 104, 8
def build_features(data):
    soc_base = ['hostility_mean','hostile_share','relig_mean','sexism_mean','profane_mean',
                'lex_density','like_w_host','log_volume']
    ac_base = ['events_total','events_violent','events_protest','fatalities']
    F = pd.DataFrame(index=data.index)
    for c in soc_base:
        F[f's_{c}'] = data[c]
        F[f's_{c}_r4'] = data[c].rolling(4, min_periods=1).mean()
        F[f's_{c}_d1'] = data[c].diff().fillna(0)
    for c in ac_base:
        for lag in (0,1,2,3): F[f'a_{c}_l{lag}'] = data[c].shift(lag)
        F[f'a_{c}_r4'] = data[c].rolling(4, min_periods=1).mean()
    return F.fillna(0)

def models():
    return {
      'LogReg': ('scaled', LogisticRegression(C=1.0, max_iter=3000, class_weight='balanced')),
      'RandForest': ('raw', RandomForestClassifier(n_estimators=400, min_samples_leaf=3,
                                                   n_jobs=-1, random_state=RNG)),
      'GradBoost': ('raw', GradientBoostingClassifier(random_state=RNG)),
      'MLP': ('scaled', MLPClassifier(hidden_layer_sizes=(32,16), max_iter=1500,
                                      random_state=RNG, alpha=1e-2))}

def rolling_eval(F, target, cols, horizon=1):
    y_raw = target.shift(-horizon)
    out = {n: {'y':[], 'p':[]} for n in list(models())+['Persistence']}
    t = INIT
    while t < len(F) - horizon:
        tr = np.arange(0, t); te = np.arange(t, min(t+STEP, len(F)-horizon))
        thr = np.percentile(target.iloc[tr], 75)     # train-window threshold: no leakage
        ytr = (y_raw.iloc[tr] > thr).astype(int).values
        yte = (y_raw.iloc[te] > thr).astype(int).values
        Xtr, Xte = F[cols].iloc[tr].values, F[cols].iloc[te].values
        out['Persistence']['y'] += list(yte)
        out['Persistence']['p'] += list((target.iloc[te] > thr).astype(float).values)
        sc = StandardScaler().fit(Xtr)
        for name, (mode, m) in models().items():
            A, B = (sc.transform(Xtr), sc.transform(Xte)) if mode=='scaled' else (Xtr, Xte)
            if len(np.unique(ytr)) < 2: pr = np.full(len(B), ytr[0], float)
            else: m.fit(A, ytr); pr = m.predict_proba(B)[:,1]
            out[name]['y'] += list(yte); out[name]['p'] += list(pr)
        t += STEP
    res = {}
    for name, d in out.items():
        y, p = np.array(d['y']), np.array(d['p'])
        res[name] = {'AUC_ROC': round(roc_auc_score(y,p),4) if len(set(y))>1 else None,
                     'AUC_PR': round(average_precision_score(y,p),4),
                     'F1@0.5': round(f1_score(y, p>=0.5),4),
                     'Brier': round(brier_score_loss(y, np.clip(p,0,1)),4),
                     'pos_rate': round(y.mean(),3), 'n_test': int(len(y))}
    return res

def stage3():
    data = pd.read_csv('weekly_matrix.csv', index_col=0, parse_dates=True)
    F = build_features(data); F.to_csv('feature_matrix.csv')
    soc = [c for c in F.columns if c.startswith('s_')]
    acl = [c for c in F.columns if c.startswith('a_')]
    SETS = {'ACLED-only': acl, 'Social-only': soc, 'Hybrid': soc+acl}
    ALL = {f'{t}|{fs}': rolling_eval(F, series, cols, 1)
           for t, series in [('HighTotalEvents', data['events_total']),
                             ('HighViolentEvents', data['events_violent'])]
           for fs, cols in SETS.items()}
    LEAD = {h: rolling_eval(F, data['events_violent'], SETS['Hybrid'], h) for h in (1,2,3,4)}
    fam = {'no_hostility':[c for c in SETS['Hybrid'] if 'hostility' not in c and 'hostile' not in c],
           'no_topic_emotion':[c for c in SETS['Hybrid'] if not any(k in c for k in ('relig','sexism','profane'))],
           'no_lexicon':[c for c in SETS['Hybrid'] if 'lex' not in c],
           'no_volume':[c for c in SETS['Hybrid'] if 'volume' not in c],
           'no_acled':[c for c in SETS['Hybrid'] if not c.startswith('a_')],
           'full':SETS['Hybrid']}
    ABL = {}
    for k, cols in fam.items():
        r_ = rolling_eval(F, data['events_violent'], cols, 1)
        bb = max(r_, key=lambda m: (r_[m]['AUC_ROC'] or 0))
        ABL[k] = {'best_model': bb, **r_[bb]}
    # continuous tracking
    y_next = data['events_total'].shift(-1)
    yh, yp, ypers, ysn = [], [], [], []
    t = INIT
    while t < len(F)-1:
        te = np.arange(t, min(t+STEP, len(F)-1)); tr = np.arange(0, t)
        m = RandomForestRegressor(n_estimators=300, random_state=RNG, n_jobs=-1) \
            .fit(F.iloc[tr], y_next.iloc[tr])
        yh += list(y_next.iloc[te]); yp += list(m.predict(F.iloc[te]))
        ypers += list(data['events_total'].iloc[te])
        ysn += list(data['events_total'].shift(51).iloc[te]
                    .fillna(data['events_total'].iloc[tr].mean()))
        t += STEP
    yh = np.array(yh)
    CONT = {'RF_hybrid': {'MAE': round(mean_absolute_error(yh,yp),2),
                          'RMSE': round(np.sqrt(mean_squared_error(yh,yp)),2)},
            'Persistence': {'MAE': round(mean_absolute_error(yh,ypers),2),
                            'RMSE': round(np.sqrt(mean_squared_error(yh,ypers)),2)},
            'SeasonalNaive': {'MAE': round(mean_absolute_error(yh,ysn),2),
                              'RMSE': round(np.sqrt(mean_squared_error(yh,ysn)),2)}}
    json.dump({'main':ALL,'lead':LEAD,'ablation':ABL,'continuous':CONT},
              open('stage3_results.json','w'), indent=2)
    print('stage3 done')

if __name__ == '__main__':
    stage1(); stage2(); stage3()
    print('Pipeline complete. Figure generation: see figures.py (supplementary).')

# ============ STAGE 4: inference & sensitivity (bootstrap, adaptive thr, wave contrast) ============
def stage4():
    import itertools
    data = pd.read_csv('weekly_matrix.csv', index_col=0, parse_dates=True)
    F = build_features(data)
    soc = [c for c in F.columns if c.startswith('s_')]
    acl = [c for c in F.columns if c.startswith('a_')]
    rng = np.random.RandomState(42)

    def preds(cols, horizon, thr_mode='train'):
        tgt = data['events_violent']; y_raw = tgt.shift(-horizon)
        store = {n: {'y': [], 'p': []} for n in list(models()) + ['Persistence']}
        t = INIT
        while t < len(F) - horizon:
            tr = np.arange(0, t); te = np.arange(t, min(t + STEP, len(F) - horizon))
            if thr_mode == 'train':
                thr = np.percentile(tgt.iloc[tr], 75)
                ytr = (y_raw.iloc[tr] > thr).astype(int).values
            else:  # causal rolling 52-week threshold
                thr = np.percentile(tgt.iloc[max(0, t - 52):t], 75)
                thrs = [np.percentile(tgt.iloc[max(0, i - 52):max(i, 8)], 75) for i in tr]
                ytr = (y_raw.iloc[tr].values > np.array(thrs)).astype(int)
            yte = (y_raw.iloc[te] > thr).astype(int).values
            Xtr, Xte = F[cols].iloc[tr].values, F[cols].iloc[te].values
            store['Persistence']['y'] += list(yte)
            store['Persistence']['p'] += list((tgt.iloc[te] > thr).astype(float).values)
            sc = StandardScaler().fit(Xtr)
            for name, (mode, m) in models().items():
                A, B = (sc.transform(Xtr), sc.transform(Xte)) if mode == 'scaled' else (Xtr, Xte)
                if len(np.unique(ytr)) < 2:
                    pr = np.full(len(B), float(ytr[0]))
                else:
                    m.fit(A, ytr); pr = m.predict_proba(B)[:, 1]
                store[name]['y'] += list(yte); store[name]['p'] += list(pr)
            t += STEP
        return store

    def ci(y, p, metric, B=5000):
        y, p = np.array(y), np.array(p); v = []
        for _ in range(B):
            i = rng.randint(0, len(y), len(y))
            if len(set(y[i])) < 2: continue
            v.append(metric(y[i], p[i]))
        return [round(x, 3) for x in np.percentile(v, [2.5, 97.5])]

    def paired_p(y, p1, p2, metric, B=5000):
        """One-sided paired bootstrap p-value for model1 > model2."""
        y, p1, p2 = map(np.array, (y, p1, p2)); w = 0; tot = 0
        for _ in range(B):
            i = rng.randint(0, len(y), len(y))
            if len(set(y[i])) < 2: continue
            tot += 1; w += metric(y[i], p1[i]) > metric(y[i], p2[i])
        return round(1 - w / tot, 3)

    out = {}
    for h in (1, 2):
        S = preds(soc + acl, h); Sa = preds(acl, h)
        best = max(models(), key=lambda m: roc_auc_score(S[m]['y'], S[m]['p']))
        besta = max(models(), key=lambda m: roc_auc_score(Sa[m]['y'], Sa[m]['p']))
        y = S[best]['y']
        out[f'h{h}'] = {
            'hybrid_best': best, 'acled_best': besta,
            'hybrid_AUC_CI': ci(y, S[best]['p'], roc_auc_score),
            'p_vs_acled_ROC': paired_p(y, S[best]['p'], Sa[besta]['p'], roc_auc_score),
            'p_vs_acled_PR': paired_p(y, S[best]['p'], Sa[besta]['p'], average_precision_score),
            'p_vs_persist_ROC': paired_p(y, S[best]['p'], S['Persistence']['p'], roc_auc_score),
            'p_vs_persist_PR': paired_p(y, S[best]['p'], S['Persistence']['p'], average_precision_score)}
        Sr = preds(soc + acl, h, thr_mode='roll')
        bestr = max(models(), key=lambda m: roc_auc_score(Sr[m]['y'], Sr[m]['p']))
        out[f'adaptive_h{h}'] = {
            'best': bestr,
            'AUC': round(roc_auc_score(Sr[bestr]['y'], Sr[bestr]['p']), 4),
            'persist_AUC': round(roc_auc_score(Sr['Persistence']['y'], Sr['Persistence']['p']), 4),
            'pos_rate': round(np.mean(Sr[bestr]['y']), 3)}
    json.dump(out, open('stage4_inference.json', 'w'), indent=2)
    print('stage4:', out)

# WAVE CONTRAST (Section 4.6): wave 1 = rows collected before the v5 expansion.
# In the released corpus the first 5,560 rows are wave 1 (append-order collection);
# rerun stage2+stage3 on df.iloc[:5560] vs the full file to reproduce Table 6.
