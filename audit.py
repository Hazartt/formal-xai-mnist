import csv
import numpy as np
from model import dataset, load, logits
from pilot import bounds, certified, EPS

net = load()
A,b,W,c = net
assert max(abs(A).max(),abs(W).max()) < 10000
assert abs(b).max()<10**8 and abs(c).max()<10**10
X,Y = dataset()
rows = list(csv.DictReader(open('results.csv')))
assert len(rows)==150
for row in rows:
    i = int(row['index'])
    x,y = X[i].numpy().astype('int64'), int(Y[i])
    assert logits(x,net).argmax()==y==int(row['y'])
    mask = np.zeros(784,bool)
    mask[list(map(int,row['fixed'].split()))] = True
    assert mask.sum()==int(row['count'])
    assert certified(*bounds(x,mask,net),y,net)==(row['status']=='verified')
    if row['status']=='counterexample':
        t = np.frombuffer(bytes.fromhex(row['witness_hex']),dtype='uint8')
        assert np.array_equal(x[mask],t[mask]) and abs(t-x).max()<=EPS
        assert logits(t,net).argmax()!=y
        if i==0:
            print('witness prediction', logits(t,net).argmax())
print('Checked',len(rows))
