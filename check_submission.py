import numpy as np
import pandas as pd

s = pd.read_csv('output/submission.csv')
template = pd.read_csv('data/sample_submission.csv')
if not s.columns.equals(template.columns) or not s.id.equals(template.id):
    raise ValueError('Unexpected columns or ID order')
p = s.iloc[:, 1:].to_numpy(dtype=float)
if not (np.isfinite(p) & (p >= 0) & (p <= 1)).all():
    raise ValueError('Invalid probability')
print(len(s), 'rows OK')
