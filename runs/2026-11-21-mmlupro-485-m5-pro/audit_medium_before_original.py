"""On source triples, check whether the existing 64-token continuation recovers long-only wins."""
from collections import Counter
from pathlib import Path
import sys

from fit_range_actions import sources
from fit_range_original_pairs import ROOT, SEEDS, make, train_bank
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def run(root):
    out=root/ROOT/"range-training-mixed/original-pairs/stratified";bank={r["id"]:r for r in sources(root)}
    a,b=train_bank(root);rows=a+b
    for k,z in read(out/"AUDIT.json")["by_id"].items():rows.append(make(k,bank[k]["question"],z["outcomes"]))
    by_seed={};joint=Counter();details=[]
    for r in rows:
        k=r["id"];flags=[];mids=[];cheaper=[]
        for i,s in enumerate(SEEDS):
            f,o=r["outcomes"][i];mid=bank[k]["outcomes"][i][2]
            win=f[0]<o[0];flags.append(win);mids.append(mid[0]);cheaper.append(mid[1]<o[1] and mid[2]<=o[2])
            stats=by_seed.setdefault(str(s),Counter());stats.update(n=1,original_rescue=int(win),middle_rescues=int(win and mid[0]),
              middle_rescues_lower_both=int(win and mid[0] and cheaper[-1]),fixed_hits=f[0],middle_hits=mid[0],original_hits=o[0],
              fixed_gen=f[1],middle_gen=mid[1],original_gen=o[1],fixed_total=f[2],middle_total=mid[2],original_total=o[2])
        if all(flags):
            joint.update(n=1,middle_both=int(all(mids)),middle_both_at_lower_bills=int(all(mids) and all(cheaper)))
        details.append(dict(id=k,original_rescue=flags,middle_correct=mids,lower_bills=cheaper))
    atomic(out/"MEDIUM_RESCUE.json",dict(training_only=True,independent=False,source=hash_file(out/"AUDIT.json"),
        matrices=[hash_file(root/ROOT/p) for p in ("sciq/word-numbers/action-matrix/MATRIX.json","range-training-mixed/actions/MATRIX.json")],
        runner=hash_file(Path(__file__)),by_seed=by_seed,joint=joint,rows=details,
        scope="47 source questions. Medium=fixed continuation up to 64 after native gate. Archived arm, component bills, no new timing. No assumption that regrouped trajectories coincide. Lower bills requires lower generation and nonincreasing total."))
    print(by_seed,joint)

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
