import sys, pickle
from multiprocessing import Pool
sys.path.insert(0, '.')
from anytime_lib import load
from checkpoints import build
if __name__ == '__main__':
    R = load('/home/claude/trajectories.jsonl')
    with Pool(2) as p:
        B = p.map(build, R, chunksize=20)
    pickle.dump((R, B), open('/home/claude/anytime/ckpt.pkl', 'wb'))
    print(len(B), sum(len(b['rows']) for b in B))
