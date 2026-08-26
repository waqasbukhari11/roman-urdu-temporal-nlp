"""Scale-matched sampling experiment v2 (compact).
Fixes: fixed estimator (no max-selection), all arms subsampled, n=4000."""
import warnings; warnings.filterwarnings('ignore')
import json, numpy as np, pandas as pd, joblib
from scipy.sparse import hstack
from pipeline import clean, build_features, rolling_eval

N, SEEDS, H, PRIMARY, W1 = 4000, 5, 2, 'RandForest', 5560

def score(df, M, lex):
    d = df.copy()
    d['published_at'] = pd.to_datetime(d['published_at'], utc=True)
    d['ctext'] = d['text'].map(clean)
    d = d[d['ctext'].str.len() > 0].copy()
    X1 = hstack([M['word'].transform(d.ctext), M['char'].transform(d.ctext)]).tocsr()
    d['p_hostile'] = M['clf1'].predict_proba(X1)[:, 0]
    X2 = hstack([M['word2'].transform(d.ctext), M['char2'].transform(d.ctext)]).tocsr()
    P2 = M['clf2'].predict_proba(X2); c2 = list(M['clf2'].classes_)
    for lbl, nm in [(2,'p_relig'), (3,'p_sexism'), (4,'p_profane')]:
        d[nm] = P2[:, c2.index(lbl)]
    d['lex_density'] = d['ctext'].str.split().map(
        lambda ws: sum(t in lex for t in ws)/max(len(ws), 1))
    d['like_count'] = d['like_count'].fillna(0).clip(lower=0)
    return d

def weekly(d, aw):
    lw = lambda x: float(np.average(x['p_hostile'],
                weights=1.0+x['like_count'].to_numpy(float))) if len(x) else np.nan
    g = d.set_index('published_at').groupby(pd.Grouper(freq='W-MON'))
    wk = pd.DataFrame({'n_comments':g.size(), 'hostility_mean':g['p_hostile'].mean(),
        'hostile_share':g['p_hostile'].apply(lambda s:(s>0.5).mean()),
        'relig_mean':g['p_relig'].mean(), 'sexism_mean':g['p_sexism'].mean(),
        'profane_mean':g['p_profane'].mean(), 'lex_density':g['lex_density'].mean(),
        'like_w_host':g.apply(lw)})
    wk['log_volume'] = np.log1p(wk['n_comments'])
    data = wk.join(aw, how='outer').loc['2021-01-04':'2024-12-28']
    soc = ['hostility_mean','hostile_share','relig_mean','sexism_mean',
           'profane_mean','lex_density','like_w_host']
    data[soc] = data[soc].ffill(limit=2)
    data['n_comments'] = data['n_comments'].fillna(0)
    data['log_volume'] = np.log1p(data['n_comments'])
    return data.fillna(0)

def acled():
    ac = pd.read_csv('pakistan_2021_2024.csv', low_memory=False)
    ac['event_date'] = pd.to_datetime(ac['event_date'], utc=True)
    V = ['Riots','Battles','Violence against civilians','Explosions/Remote violence']
    g = ac.set_index('event_date').groupby(pd.Grouper(freq='W-MON'))
    aw = pd.DataFrame({'events_total':g.size(), 'fatalities':g['fatalities'].sum()})
    aw['events_violent'] = ac[ac.event_type.isin(V)].set_index('event_date') \
        .groupby(pd.Grouper(freq='W-MON')).size()
    aw['events_protest'] = ac[ac.event_type=='Protests'].set_index('event_date') \
        .groupby(pd.Grouper(freq='W-MON')).size()
    return aw.fillna(0)

def draw(df, n, seed):
    rng = np.random.default_rng(seed); d = df.copy()
    d['_w'] = pd.to_datetime(d['published_at'], utc=True).dt.to_period('W-MON')
    f = n/len(d); parts = []
    for _, gp in d.groupby('_w'):
        k = min(max(1, int(round(len(gp)*f))), len(gp))
        parts.append(gp.sample(n=k, random_state=int(rng.integers(0, 2**31))))
    o = pd.concat(parts)
    if len(o) > n: o = o.sample(n=n, random_state=seed)
    elif len(o) < n:
        r = d.drop(o.index)
        if len(r): o = pd.concat([o, r.sample(n=min(n-len(o), len(r)), random_state=seed)])
    return o.drop(columns='_w')

def ev(data):
    F = build_features(data); tgt = data['events_violent']
    soc = [c for c in F.columns if c.startswith('s_')]
    acl = [c for c in F.columns if c.startswith('a_')]
    hy = rolling_eval(F, tgt, soc+acl, horizon=H)
    ac = rolling_eval(F, tgt, acl, horizon=H)
    pm = {m: {'hybrid':hy[m]['AUC_PR'], 'acled':ac[m]['AUC_PR'],
              'delta':hy[m]['AUC_PR']-ac[m]['AUC_PR']}
          for m in hy if m != 'Persistence'}
    return {'per_model':pm, 'primary':pm[PRIMARY], 'persist':hy['Persistence']['AUC_PR']}

M = joblib.load('classifiers.joblib')
lex = set(w.strip().lower() for w in open('ruhsold/Hate_Words_RomanUrdu_Lower.txt') if w.strip())
aw = acled(); df = pd.read_csv('roman_urdu_comments_2021_2024.csv')
w1, w2 = df.iloc[:W1].copy(), df.iloc[W1:].copy()

print(f'v2  n={N} seeds={SEEDS} h={H} primary={PRIMARY}')
print(f'wave1={len(w1)} ({N/len(w1):.0%})  wave2={len(w2)} ({N/len(w2):.0%})  full={len(df)} ({N/len(df):.0%})\n')

R, chk = {}, []
for arm, pool, base in [('A_wave1',w1,100), ('B_wave2',w2,200), ('C_full',df,300)]:
    print(arm); runs = []
    for s in range(SEEDS):
        r = ev(weekly(score(draw(pool, N, base+s), M, lex), aw))
        runs.append(r); p = r['primary']; chk.append(p['acled'])
        print(f"   seed{s} hybrid={p['hybrid']:.3f} acled={p['acled']:.3f} "
              f"delta={p['delta']:+.3f} persist={r['persist']:.3f}")
    R[arm] = runs; print()

print('='*60)
print(f"ACLED invariance spread={max(chk)-min(chk):.4f}",
      'OK' if max(chk)-min(chk) < 1e-6 else '<-- WARNING')
print('\nSUMMARY (primary, mean +/- sd)')
S = {}
for a, runs in R.items():
    d = [r['primary']['delta'] for r in runs]; h = [r['primary']['hybrid'] for r in runs]
    S[a] = {'hybrid':float(np.mean(h)), 'hybrid_sd':float(np.std(h, ddof=1)),
            'delta':float(np.mean(d)), 'delta_sd':float(np.std(d, ddof=1))}
    print(f"  {a:9s} hybrid={np.mean(h):.3f}+/-{np.std(h,ddof=1):.3f}  "
          f"delta={np.mean(d):+.3f}+/-{np.std(d,ddof=1):.3f}")

print('\nPER-MODEL delta (mean)')
mods = list(R['A_wave1'][0]['per_model'])
print('  ' + 'model'.ljust(12) + ''.join(a.split('_')[0].rjust(10) for a in R))
PM = {}
for m in mods:
    row = {a: float(np.mean([r['per_model'][m]['delta'] for r in runs])) for a, runs in R.items()}
    PM[m] = row
    print('  ' + m.ljust(12) + ''.join(f"{row[a]:+10.3f}" for a in R))

gap = S['A_wave1']['delta'] - S['B_wave2']['delta']
pooled = float(np.sqrt((S['A_wave1']['delta_sd']**2 + S['B_wave2']['delta_sd']**2)/2))
agree = sum(1 for m in mods if PM[m]['A_wave1'] > PM[m]['B_wave2'])
print('\n' + '='*60)
print(f"  A sweep          delta={S['A_wave1']['delta']:+.3f} +/- {S['A_wave1']['delta_sd']:.3f}")
print(f"  B event-anchored delta={S['B_wave2']['delta']:+.3f} +/- {S['B_wave2']['delta_sd']:.3f}")
print(f"  C mixed          delta={S['C_full']['delta']:+.3f} +/- {S['C_full']['delta_sd']:.3f}")
print(f"  gap A-B={gap:+.3f}  pooled sd={pooled:.3f}", end='')
if pooled > 0: print(f"  -> {gap/pooled:.1f} sd")
else: print()
print(f"  models agreeing on sign: {agree}/{len(mods)}")
if pooled > 0 and abs(gap) > 2*pooled and agree >= len(mods)-1:
    print("\n  VERDICT: effect holds. Claim STANDS.")
else:
    print("\n  VERDICT: effect NOT robust. Claim must be WEAKENED.")

json.dump({'config':{'n':N,'seeds':SEEDS,'horizon':H,'primary':PRIMARY},
           'summary':S,'per_model':PM,'gap':gap,'pooled_sd':pooled},
          open('subsample_results_v2.json','w'), indent=2)
print('\nwritten: subsample_results_v2.json')
