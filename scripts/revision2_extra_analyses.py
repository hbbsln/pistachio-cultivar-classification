"""Additional analyses for the second revision (no GPU needed; runs in about 1 minute).

1. Most similar non-linked image pairs (MobileNetV2 cosine similarity >= 0.95)   -> Section 3.1, Supplementary Fig. S4
2. Seed-42 bootstrap CIs of the selected model, resampling duplicate groups       -> Table 8
3. McNemar tests with images and with duplicate groups as the unit               -> Supplementary Table S2
4. Robustness: cluster bootstrap of hybrid vs fine-tuned differences              -> Section 3.12, Supplementary Table S3
5. Caliper measurements of the independently collected nuts                      -> Table 16

Usage:  python scripts/revision2_extra_analyses.py  [RESULTS_DIR]  [CALIPER_XLSX]
Defaults: results_v5_1 and external_set/caliper_measurements_KR_ST.xlsx. Outputs go to results_v5_1/revision2/.
Needs results_v5_1/features/MobileNetV2_RGB.npy (written by the main notebook) and the add-on 2 outputs.
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest, ttest_ind
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef, cohen_kappa_score, roc_auc_score

RES = sys.argv[1] if len(sys.argv) > 1 else 'results_v5_1'
CAL = sys.argv[2] if len(sys.argv) > 2 else os.path.join('external_set', 'caliper_measurements_KR_ST.xlsx')
OUT = os.path.join(RES, 'revision2')
os.makedirs(OUT, exist_ok=True)
SEL = 'RGB+EfficientNetB0+SVM'

fl = pd.read_csv(os.path.join(RES, 'splits', 'file_list.csv'))
g = pd.read_csv(os.path.join(RES, 'splits', 'duplicate_groups.csv')).sort_values('index').group.values

# 1. near-duplicate inspection list
F = np.load(os.path.join(RES, 'features', 'MobileNetV2_RGB.npy'))
F = F / np.linalg.norm(F, axis=1, keepdims=True)
S = F @ F.T
iu = np.triu_indices(len(fl), 1)
sim = S[iu]; nl = g[iu[0]] != g[iu[1]]
for thr in (0.95, 0.96, 0.97):
    print(f'non-linked pairs with similarity >= {thr}: {int((sim[nl] >= thr).sum())}')
idx = np.where(nl & (sim >= 0.95))[0]
P = pd.DataFrame({'i': iu[0][idx], 'j': iu[1][idx], 'similarity': sim[idx]}).sort_values('similarity', ascending=False)
P['file_i'] = fl.file.values[P.i]; P['file_j'] = fl.file.values[P.j]
P['same_class'] = fl.label.values[P.i] == fl.label.values[P.j]
print(f'share of these pairs from different cultivars: {100 * (1 - P.same_class.mean()):.1f}%')
P.to_csv(os.path.join(OUT, 'nonlinked_pairs_similarity_ge_095.csv'), index=False)

# 2. group bootstrap CIs (seed 42, selected model)
pr = pd.read_csv(os.path.join(RES, 'predictions', 'per_image_test_predictions_all_experiments.csv'))
pr['correct'] = pr.y_true == pr.y_pred
pr['group'] = g[pr['index'].values]
t = pr[(pr.experiment == 'single') & (pr.model == SEL) & (pr.seed == 42)].reset_index(drop=True)


def mets(d):
    return dict(accuracy=d.correct.mean(), balanced_accuracy=balanced_accuracy_score(d.y_true, d.y_pred),
                macro_f1=f1_score(d.y_true, d.y_pred, average='macro'), kappa=cohen_kappa_score(d.y_true, d.y_pred),
                mcc=matthews_corrcoef(d.y_true, d.y_pred), auc=roc_auc_score(d.y_true, d.score))


rng = np.random.default_rng(42); groups = t.group.unique(); gi = t.groupby('group').indices
boot = {k: [] for k in mets(t)}
for _ in range(2000):
    ii = np.concatenate([gi[u] for u in rng.choice(groups, len(groups), replace=True)])
    for k, v in mets(t.iloc[ii]).items():
        boot[k].append(v)
ci = pd.DataFrame([{'metric': k, 'value': mets(t)[k], 'ci_low': np.percentile(v, 2.5), 'ci_high': np.percentile(v, 97.5)} for k, v in boot.items()])
ci.to_csv(os.path.join(OUT, 'table8_group_bootstrap_ci.csv'), index=False)
print(ci.round(4).to_string(index=False))

# 3. McNemar with images and duplicate groups as the unit
others = {'HOG+SVM': 'hand', 'LBP+SVM': 'hand', 'Fine-tuned MobileNetV2 (end-to-end)': 'ft', 'Fine-tuned EfficientNetB0 (end-to-end)': 'ft',
          'Fine-tuned ResNet50 (end-to-end)': 'ft', 'RGB+EfficientNetB0+SVM + aug': 'aug'}
rows = []
for o, fam in others.items():
    for s in [42, 0, 123, 7, 2025]:
        a = pr[(pr.model == SEL) & (pr.experiment == 'single') & (pr.seed == s)].set_index('index')
        b = pr[(pr.model == o) & (pr.seed == s)].set_index('index').reindex(a.index)
        for unit in ('image', 'group'):
            if unit == 'image':
                ca, cb = a.correct.values, b.correct.values
            else:
                ga = a.groupby('group').correct.all()
                cb = b.assign(group=a.group).groupby('group').correct.all().reindex(ga.index).values
                ca = ga.values
            n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
            rows.append(dict(model_B=o, family=fam, seed=s, unit=unit, n=len(ca), both_correct=int((ca & cb).sum()), b=n01, c=n10,
                             both_wrong=int((~ca & ~cb).sum()), p_exact=binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0))
M = pd.DataFrame(rows)
M['p_holm'] = M.groupby(['family', 'unit']).p_exact.transform(lambda p: multipletests(p, method='holm')[1])
M.to_csv(os.path.join(OUT, 'mcnemar_image_vs_group.csv'), index=False)
print(M.groupby(['family', 'unit']).p_holm.agg(lambda x: int((x < 0.05).sum())).rename('significant'))

# 4. robustness: cluster bootstrap (duplicate groups, all seeds) of hybrid vs fine-tuned differences
rb = pd.read_csv(os.path.join(RES, 'addon2', 'predictions_robustness_matched.csv'))
rb['group'] = g[rb['index'].values]
cls = {c: i for i, c in enumerate(np.sort(rb.group.unique()))}   # duplicate groups that occur in the test sets
rb['ci'] = rb.group.map(cls).values
K = len(cls)
rng = np.random.default_rng(42)
Wt = rng.multinomial(K, np.ones(K) / K, size=10000).astype(np.float32)
piv = rb.pivot_table(index=['perturbation', 'seed', 'index', 'ci'], columns='model', values='correct', aggfunc='first').reset_index()
hyb = ['Hybrid RGB+EfficientNetB0+SVM', 'Hybrid RGB+EfficientNetB0+SVM + augmentation']
cnn = ['Fine-tuned MobileNetV2', 'Fine-tuned EfficientNetB0', 'Fine-tuned ResNet50']
rows = []
for pert, gg in piv.groupby('perturbation', sort=False):
    n_c = np.bincount(gg.ci, minlength=K).astype(np.float32)
    for h in hyb:
        for c in cnn:
            d = (gg[h].astype(float) - gg[c].astype(float)).values
            bd = (Wt @ np.bincount(gg.ci, weights=d, minlength=K).astype(np.float32)) / (Wt @ n_c)
            p = min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean()))   # twice the smaller tail proportion
            rows.append(dict(hybrid=h, cnn=c, perturbation=pert, diff_pp=100 * d.mean(), ci_low_pp=100 * np.percentile(bd, 2.5),
                             ci_high_pp=100 * np.percentile(bd, 97.5), p_boot=p))
Bt = pd.DataFrame(rows)
Bt['p_holm_boot'] = Bt.groupby('hybrid').p_boot.transform(lambda p: multipletests(p, method='holm')[1])
Bt.to_csv(os.path.join(OUT, 'robustness_cluster_bootstrap.csv'), index=False)
print('significant (cluster bootstrap, Holm):', Bt.groupby('hybrid').p_holm_boot.apply(lambda x: int((x < 0.05).sum())).to_dict())

# 5. caliper measurements
T = pd.read_excel(CAL, sheet_name='Tüm Veriler').dropna(subset=['Kod'])
T = T[T.Grup.isin(['KR', 'ST'])].copy()
for c in ['Boy', 'Genişlik', 'Kalınlık']:
    T[c] = pd.to_numeric(T[c], errors='coerce')
T['Dg'] = (T.Boy * T['Genişlik'] * T['Kalınlık']) ** (1 / 3)
T['sphericity'] = T.Dg / T.Boy
rows = []
for c in ['Boy', 'Genişlik', 'Kalınlık', 'Dg', 'sphericity']:
    a, b = T[T.Grup == 'KR'][c], T[T.Grup == 'ST'][c]
    rows.append(dict(trait=c, kirmizi_mean=a.mean(), kirmizi_sd=a.std(), siirt_mean=b.mean(), siirt_sd=b.std(),
                     welch_p=ttest_ind(a, b, equal_var=False).pvalue))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'table16_caliper_summary.csv'), index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
print('outputs written to', os.path.abspath(OUT))
