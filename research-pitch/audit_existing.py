"""Read existing LNR results and six cached trajectories; never import a likelihood."""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())

def describe(path):
    result=read(path)
    if result.get("benchmark")!="lnr" or "families" not in result.get("diagnostics",{}) or "likelihood" not in result:
        return None
    diagnostics=result["diagnostics"]
    families=diagnostics["families"]
    worst={}
    for field,chooser in (("ess",min),("rhat",max)):
        values=[(float(value),family,row["names"][i]) for family,row in families.items()
                for i,value in enumerate(row[field]) if value is not None and np.isfinite(value)]
        score,family,name=chooser(values)
        worst[field]={"value":score,"family":family,"name":name}
    keys=("sampler","source_sha256","seed","chains","warmup","iterations","proposal","guide_components",
          "diagonal_warmup","population_sweeps","local_surrogate","scale_selection","interweave",
          "covariance_transport","scale_transport_kernel","hamiltonian_kernel","hamiltonian_schedule",
          "covariance_scans","fixed_coupling","local_refresh")
    cost=result["likelihood"]
    return {"name":path.parent.name,"summary":str(path.relative_to(ROOT)),"summary_sha256":sha(path),
            "config":{key:result[key] for key in keys if key in result},"likelihood":cost,
            "stage_cost":result.get("stage_cost",{}),"min_ess":diagnostics["min_ess"],"max_rhat":diagnostics["max_rhat"],
            "worst":worst,"families":{name:{"min_ess":row["min_ess"],"max_rhat":row["max_rhat"]} for name,row in families.items()},
            "wall_seconds":result.get("wall_seconds"),
            "mean_rows_per_callback":cost["factor_rows"]/cost["physical_callbacks"],
            "grouped_fraction":cost["same_factor_grouped_rows"]/cost["factor_rows"]}

paths=set()
for folder in ("lmm-lnr-study","lmm-efficiency-study","lmm-adaptive-study","lmm-refinement-study"):
    paths.update((ROOT/"output"/folder).glob("lnr*/summary.json"))
paths.update((ROOT/"output/lmm-refinement-study/jump-rate-study").glob("lnr*/summary.json"))
paths.update((ROOT/"output/lmm-refinement-study/surrogate-integration").rglob("lnr*/summary.json"))
rows=[row for path in sorted(paths) if (row:=describe(path)) is not None]
# No costs are summed: reused-parent lineages in this inventory overlap.
(OUT/"evidence-ledger.json").write_text(json.dumps({"new_true_likelihood_rows":0,"new_cheap_likelihood_rows":0,
    "rows":rows,"count":len(rows),"cost_scope":"Per-method full bills, not a unique research sum; shared-parent lineages overlap."},indent=2)+"\n")

suffix="transport-hamiltonian-components4-selection-warmup-diagonal-jumps-marginal-plus-scale-slice"
base=ROOT/"output/lmm-refinement-study/surrogate-integration/population-surrogate-prototype"
subjects=[row["subject"] for row in csv.DictReader((ROOT/"benchmarks/data/forstmann/subjects.csv").open())]
features=[]
for seed in (20260905,20260906):
    directories={"manual":ROOT/f"output/lmm-lnr-study/lnr-quadratic_t-w6000-s{seed}-{suffix}",
                 "N100_GP":base/f"candidate-replication-study/lnr-n100-w1000-s{seed}-candidate",
                 "common_GP":base/f"common-warmup-study/lnr-n0-w6000-s{seed}-common-warmup"}
    for label,folder in directories.items():
        path=folder/"draws.npz"
        with np.load(path,allow_pickle=False) as record:
            ll=record["log_likelihood"]
            locals_=record["local_draws"]
        total=ll.sum(axis=-1)
        factor_mean=ll[:,-1000:].mean(axis=1)
        gap=np.ptp(factor_mean,axis=0)
        cloud_variance=locals_[:,-1000:,:,11].var(axis=2,ddof=1)
        assert np.all(cloud_variance>0)
        logvar=np.log(cloud_variance)
        largest=np.argsort(gap)[-3:][::-1]
        features.append({"label":label,"seed":seed,"draws":str(path.relative_to(ROOT)),"sha256":sha(path),
             "initial500_total_log_likelihood_mean":total[:,:500].mean(axis=1).tolist(),
             "last1000_total_log_likelihood_mean":total[:,-1000:].mean(axis=1).tolist(),
             "last1000_total_log_likelihood_q10_q90":np.quantile(total[:,-1000:],[.1,.9],axis=1).T.tolist(),
             "largest_last1000_factor_mean_spreads":[{"subject":subjects[i],"spread":float(gap[i]),"chain_means":factor_mean[:,i].tolist()} for i in largest],
             "last1000_t0_Eneutral_cloud_log_variance_mean":logvar.mean(axis=1).tolist(),
             "last1000_t0_Eneutral_cloud_log_variance_q10_q90":np.quantile(logvar,[.1,.9],axis=1).T.tolist()})
(OUT/"cached-features.json").write_text(json.dumps({"new_true_likelihood_rows":0,"new_cheap_likelihood_rows":0,
     "interpretation":"Arithmetic on cached unconstrained local draws and cached likelihoods only. Last1000 window is a descriptive post-hoc discriminator of gross poor-fit basins versus cloud variability, not an estimator of basin mass or convergence.","runs":features},indent=2)+"\n")
for row in sorted(rows,key=lambda r:r["min_ess"],reverse=True)[:12]:
    print(row["name"],row["min_ess"],row["max_rhat"],row["likelihood"]["factor_rows"])
print("CACHED")
for row in features:
    print(row["label"],row["seed"],np.round(row["last1000_total_log_likelihood_mean"],2).tolist(),"neutral cloud logvar",np.round(row["last1000_t0_Eneutral_cloud_log_variance_mean"],2).tolist(),"top",row["largest_last1000_factor_mean_spreads"][0])
