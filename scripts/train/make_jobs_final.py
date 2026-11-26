"""Write the job specs of the final model (data version 2): GlioTRUST's image network "dn121v2" and the standard
image-only baselines, one JSON file per fold, and print the job names in queue order.

  python scripts/train/make_jobs_final.py > jobs/queue_final.txt
Specs go to $GLIOTRUST_JOBS (default <repo>/jobs); run one with  python scripts/train/run_cv.py --job jobs/<name>.json
Order: radiomics expert (a command line, shown as a comment) and image networks at unseen hospitals (LOCO) first, then the cross-validation test folds.
dn121v2 = baseline:densenet121 (4 sequences + tumour mask, age and sex, WHO head), seeds 0-2.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_jobs import COHORTS, DN, R18, train  # noqa: E402

INDEX = "index_v2.csv"
SHELL = "$GLIOTRUST_DATA/meta/radiomics_store_shell_v2.npz"
STD = {"use_tab": False, "use_mask": False}                     # a standard 3-D CNN: the 4 sequences only
STD_HP = {"loss_w": {"idh": 1.0, "codel": 1.0, "type3": 0.5, "mgmt": 0.5, "grade": 0.5, "surv": 0.3, "aux": 0.0,
                     "concept": 0.0}}                           # no mask-derived concept targets either


def expert(job, kind, seeds):
    """The TabPFN radiomics expert is a script, not a run_cv job: the queue gets the command to run."""
    return [f"# python scripts/train/expert_v3.py --index {INDEX} --store {SHELL} --tag tabpfn_shell_v2 --kind {kind} "
            f"--seeds {seeds} --vram 0.15    ({job})"]


def main():
    q = expert("exp_v2_loco", "loco", "0,1,2")
    for seed in (0, 1, 2):
        for c in COHORTS:
            q += train(f"dn121v2_s{seed}_loco{c}", "baseline:densenet121", "dn121v2", {}, seed, DN, "loco", c, index=INDEX)
    for seed in (0, 1, 2):
        for c in COHORTS:
            q += train(f"std_dn121_s{seed}_loco{c}", "baseline:densenet121", "std_dn121", STD, seed, DN, "loco", c,
                       hp=STD_HP, index=INDEX)
            q += train(f"std_r18_s{seed}_loco{c}", "baseline:resnet18", "std_r18", STD, seed, R18, "loco", c,
                       hp=STD_HP, index=INDEX)
    q += expert("exp_v2_cv", "cv", "0,1,2")
    for seed in (0, 1, 2):
        for k in range(5):
            q += train(f"dn121v2_s{seed}_cv{k}", "baseline:densenet121", "dn121v2", {}, seed, DN, "cv", k, index=INDEX)
            q += train(f"std_dn121_s{seed}_cv{k}", "baseline:densenet121", "std_dn121", STD, seed, DN, "cv", k,
                       hp=STD_HP, index=INDEX)
            q += train(f"std_r18_s{seed}_cv{k}", "baseline:resnet18", "std_r18", STD, seed, R18, "cv", k,
                       hp=STD_HP, index=INDEX)
    print("\n".join(q))


if __name__ == "__main__":
    main()
