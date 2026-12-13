"""Step 10: repeated-measures ANOVA + Holm post-hoc; Friedman + Nemenyi. Same 5 folds for all 5 models."""
import pandas as pd, scipy.stats as ss, scikit_posthocs as sp, pingouin as pg
from common import *
if step_done("s7"): print("s7 already done - skipping"); raise SystemExit(0)
best = json.load(open(f"{CK}/best.json")); df = pd.read_csv(f"{RES}/metrics/cv_scores_per_fold.csv"); df = df[df.balance == best["balance"]]
M = df.pivot(index="fold", columns="model", values="balanced_acc")[MODELS]; M.to_csv(f"{RES}/metrics/stats_fold_scores.csv")
out = []
try:
    an = pg.rm_anova(data=df, dv="balanced_acc", within="model", subject="fold", detailed=True); an.to_csv(f"{RES}/metrics/stats_rm_anova.csv", index=False)
    ph = pg.pairwise_tests(data=df, dv="balanced_acc", within="model", subject="fold", padjust="holm", parametric=True); ph.to_csv(f"{RES}/metrics/stats_posthoc_paired_t_holm.csv", index=False)
    pa = float(an.filter(regex="^p.unc$").iloc[0, 0]); out.append(f"Repeated-measures ANOVA p={pa:.4g}")
except Exception as e:
    out.append(f"RM-ANOVA failed: {e}"); pa = float("nan")
fr = ss.friedmanchisquare(*[M[m] for m in MODELS]); nem = sp.posthoc_nemenyi_friedman(M.values); nem.index = nem.columns = MODELS; nem.to_csv(f"{RES}/metrics/stats_nemenyi.csv")
out.append(f"Friedman chi2={fr.statistic:.3f} p={fr.pvalue:.4g}")
rk = M.rank(axis=1, ascending=False).mean().rename("mean_rank"); tab = pd.concat([M.mean().rename("mean_bal_acc"), M.std().rename("std"), rk], axis=1).sort_values("mean_rank"); tab.to_csv(f"{RES}/metrics/stats_ranking.csv")
sig = (pa < 0.05) or (fr.pvalue < 0.05)
out.append("Differences between models ARE statistically significant (p<0.05)." if sig else "Differences between models are NOT statistically significant (p>=0.05); the ranking is descriptive only. With 5 folds the tests have low power.")
open(f"{RES}/metrics/stats_summary.txt", "w").write("\n".join(out)); [log(o) for o in out]; mark_done("s7")
