import os
import pickle
from datetime import datetime

import config as C

def save_pickle(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f)

def load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def save_log(log, meta, exp_name):
    os.makedirs(C.LOG_DIR, exist_ok=True)
    fname = os.path.join(C.LOG_DIR, f"log_{exp_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl")
    save_pickle({'log': log, 'meta': meta}, fname)
    print(f'Saved log: {fname}')
    return fname