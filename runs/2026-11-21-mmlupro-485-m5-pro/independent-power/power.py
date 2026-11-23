"""Questions needed per registered panel so that BOTH seeds pass (+0.10 pp) with a given probability.
Discordance (share of questions where the two policies disagree in correctness) from the 406/847 runs."""
import numpy as np
from scipy.stats import norm
disc = {"MMLU-179 (103303)": (20+23)/179, "MMLU-179 (103307)": (13+32)/179,
        "TabMWP-223 (103303)": (31+38)/223, "TabMWP-223 (103307)": (44+42)/223,
        "MMLU-Pro-847 (from CI)": None}
# 847: back out discordance from the reported paired 95% CI half-width (seed 103303: [1.89, 7.44] pp)
hw = (7.44-1.89)/2/100; disc["MMLU-Pro-847 (from CI)"] = (hw/1.96)**2*847 + 0.046**2
def p_pass(delta, p, n, rho=0.3):
    sd = np.sqrt(max(p - delta**2, 1e-9)/n); z = (delta-0.001)/sd
    # two seeds, correlated through shared questions; bivariate normal orthant probability
    from scipy.stats import multivariate_normal as mvn
    return mvn(mean=[0,0], cov=[[1,rho],[rho,1]]).cdf([z,z])
rows=[]
for name,p in disc.items():
    line=[f"{name:24s} disc={p:.3f}"]
    for d in (0.01,0.02,0.03,0.05):
        n=next((n for n in range(50,20001,25) if p_pass(d,p,n)>=0.8),None)
        line.append(f"δ={100*d:.0f}pp→n≥{n}")
    rows.append("  ".join(line))
print("\n".join(rows))
print("\nCurrent sizes: pass prob for both seeds at n=179/223/847")
for d in (0.01,0.02,0.03,0.05):
    print(f"δ={100*d:.0f}pp", " ".join(f"{k.split()[0]}:{p_pass(d,v,int(k.split('-')[1].split()[0])):.2f}" for k,v in disc.items() if '103303' in k or '847' in k))
