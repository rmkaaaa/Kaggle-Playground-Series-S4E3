from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.multioutput import MultiOutputClassifier

out = Path('output')
out.mkdir(exist_ok=True)
# %% Seven binary outcomes | Семь бинарных признаков дефекта
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
sample = pd.read_csv('data/sample_submission.csv')
labels = list(sample.columns[1:])
X = train[test.columns].drop(columns='id')
Y = train[labels]
assert len(labels) == 7 and Y.isin([0, 1]).all().all()
assert test.id.equals(sample.id) and train.id.is_unique
print(X.shape, test.shape, Y.sum(axis=1).value_counts().to_dict())
print(Y.mean().round(4))
# %% Fixed 64/16/20 split | Фиксированное разбиение
group = Y.idxmax(axis=1).where(Y.sum(axis=1) == 1, 'mixed_or_none')
dev, hold = train_test_split(X.index, test_size=.2, stratify=group, random_state=31)
fit, val = train_test_split(dev, test_size=.2, stratify=group.loc[dev], random_state=31)
print(len(fit), len(val), len(hold))
# %% Compare per-class AUC | Сравнение AUC по классам
trials, predictions = {}, {}
def record(name, p):
    auc = roc_auc_score(Y.loc[val], p, average=None)
    predictions[name] = p
    trials[name] = dict(macro=float(auc.mean()), **dict(zip(labels, auc.tolist())))
    print(name, round(auc.mean(), 6), auc.round(4))

record('prior', np.tile(Y.loc[fit].mean(), (len(val), 1)))
# %% Linear reference | Линейная модель
def predict(model, x, y, target):
    fitted = MultiOutputClassifier(model).fit(x, y)
    return np.column_stack([p[:, 1] for p in fitted.predict_proba(target)])

models = {}
def run(name, model, frame=X):
    models[name] = model
    record(name, predict(model, frame.loc[fit], Y.loc[fit], frame.loc[val]))

run('linear', make_pipeline(StandardScaler(), LogisticRegression(max_iter=800)))
# %% Depth limit | Ограничение глубины
run('tree', DecisionTreeClassifier(max_depth=6, min_samples_leaf=25, random_state=31))
# %% Average trees | Усреднение деревьев
run('forest', RandomForestClassifier(n_estimators=70, min_samples_leaf=4, random_state=31))
# %% Boosting | Бустинг
def boost(leaves):
    return HistGradientBoostingClassifier(max_iter=90, learning_rate=.07,
        max_leaf_nodes=leaves, l2_regularization=1, early_stopping=False, random_state=31)
run('boost', boost(12))
# %% More leaves | Больше листьев
run('deep', boost(31))
# %% Geometry and light | Геометрия и яркость
def augment(x):
    w = (x.X_Maximum - x.X_Minimum).clip(lower=1)
    h = (x.Y_Maximum - x.Y_Minimum).clip(lower=1)
    return x.assign(width=w, height=h, aspect=w/h, density=x.Pixels_Areas/(w*h),
                    light=x.Sum_of_Luminosity/x.Pixels_Areas.clip(lower=1),
                    contrast=x.Maximum_of_Luminosity-x.Minimum_of_Luminosity)

run('geometry', boost(12), augment(X))
# %% Equal blend | Среднее двух моделей
record('blend', (predictions['geometry'] + predictions['forest'])/2)
best = max(models.keys() | {'blend'}, key=lambda n: (trials[n]['macro'], n))
print('Selected', best)
# %% Untouched holdout | Отложенная выборка
def refit(rows, target):
    parts = ['geometry', 'forest'] if best == 'blend' else [best]
    result = []
    for name in parts:
        transform = augment if name == 'geometry' else lambda x: x
        result.append(predict(models[name], transform(X.loc[rows]), Y.loc[rows], transform(target)))
    return np.mean(result, axis=0)

score = roc_auc_score(Y.loc[hold], refit(dev, X.loc[hold]), average=None)
trials['holdout'] = dict(model=best, macro=float(score.mean()), **dict(zip(labels, score.tolist())))
print(trials['holdout'])
# %% Full training set | Обучение на всех данных
submission = sample.copy()
submission[labels] = refit(X.index, test[X.columns])
submission.to_csv(out/'submission.csv', index=False)
(out/'trials.json').write_text(json.dumps(trials, indent=2)+'\n')
print(submission.shape)
