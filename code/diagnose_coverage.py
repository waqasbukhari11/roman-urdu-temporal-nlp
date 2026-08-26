"""
DIAGNOSTIC — run this BEFORE re-running the experiment.

Checks whether wave 1 and wave 2 cover the same weeks. If they do not, the
original comparison confounds sampling STRATEGY with temporal COVERAGE, and
the reported effect may be partly or wholly an artefact of empty-week
imputation rather than of how the text was sampled.

Run:  python diagnose_coverage.py
"""
import pandas as pd
import numpy as np

WAVE1_N = 5560
CORPUS = 'roman_urdu_comments_2021_2024.csv'
WINDOW = ('2021-01-04', '2024-12-28')

df = pd.read_csv(CORPUS)
df['published_at'] = pd.to_datetime(df['published_at'], utc=True)

wave1 = df.iloc[:WAVE1_N].copy()
wave2 = df.iloc[WAVE1_N:].copy()

def weekly_counts(d, label):
    s = (d.set_index('published_at')
           .groupby(pd.Grouper(freq='W-MON'))
           .size()
           .loc[WINDOW[0]:WINDOW[1]])
    full_idx = pd.date_range(WINDOW[0], WINDOW[1], freq='W-MON', tz='UTC')
    s = s.reindex(full_idx, fill_value=0)
    nonempty = int((s > 0).sum())
    print(f'{label:22s} n={len(d):6,}  weeks_in_window={len(s)}  '
          f'non-empty={nonempty}  empty={len(s)-nonempty}')
    print(f'{"":22s} median/wk={s[s>0].median():.0f}  '
          f'max/wk={s.max()}  mean/wk={s.mean():.1f}')
    return s

print('WEEK COVERAGE DIAGNOSTIC')
print('=' * 68)
s1 = weekly_counts(wave1, 'wave 1 (sweep)')
print()
s2 = weekly_counts(wave2, 'wave 2 (event-anchored)')
print()
sf = weekly_counts(df,    'full corpus')

print()
print('=' * 68)
print('VERDICT')
print('=' * 68)
e1 = int((s1 == 0).sum())
e2 = int((s2 == 0).sum())
print(f'  wave 1 empty weeks : {e1}')
print(f'  wave 2 empty weeks : {e2}')
print(f'  difference         : {abs(e1 - e2)}')
print()
if abs(e1 - e2) > 10:
    print('  *** CONFOUND PRESENT ***')
    print('  The arms differ substantially in temporal coverage.')
    print('  Empty weeks are forward-filled (<=2wk) then zero-filled, so the')
    print('  arms differ in how much of their series is imputed rather than')
    print('  observed. The strategy effect is NOT cleanly identified.')
    print()
    print('  Remedy: restrict all arms to the intersection of weeks that are')
    print('  non-empty in BOTH waves, then re-run. This costs sample size but')
    print('  makes the comparison valid.')
    common = int(((s1 > 0) & (s2 > 0)).sum())
    print(f'  weeks non-empty in both waves: {common}')
else:
    print('  Coverage is comparable across waves.')
    print('  The strategy comparison is not confounded by week coverage.')

# concentration check: is wave 2 clustered on few weeks?
print()
print('CONCENTRATION (event-anchored sampling should be spikier)')
print('=' * 68)
for s, label in ((s1, 'wave 1'), (s2, 'wave 2')):
    pos = s[s > 0].sort_values(ascending=False)
    top10 = pos.head(10).sum() / pos.sum()
    gini_like = pos.std() / pos.mean()
    print(f'  {label:8s} top-10 weeks hold {top10:.1%} of comments  '
          f'| cv={gini_like:.2f}')
