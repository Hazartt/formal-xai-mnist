import csv
from collections import Counter
from time import perf_counter
import numpy as np
from model import dataset, load, logits

EPS = 26

def bounds(x, fixed, net):
    A, b, W, c = net
    delta = EPS * ~fixed
    lo, hi = np.maximum(0, x-delta), np.minimum(255, x+delta)
    left, right = A*lo, A*hi
    return np.minimum(left,right).sum(1)+b, np.maximum(left,right).sum(1)+b

def margins(low, high, y, net):
    _, _, W, c = net
    diff = W[y]-W
    return np.minimum(diff*low.clip(0), diff*high.clip(0)).sum(1)+c[y]-c

def certified(low, high, y, net):
    return np.all(np.delete(margins(low, high, y, net), y)>0)

def explain(x, y, net):
    A, b, W, c = net
    z = A@x+b
    grad = (W[y]*(z>0))@A
    order = np.argsort(abs(grad), kind='stable')
    fixed = np.ones(784, bool)
    low = high = z
    for j in order:
        u = -min(EPS,x[j])*A[:,j]
        v = min(EPS,255-x[j])*A[:,j]
        l, h = low+np.minimum(u,v), high+np.maximum(u,v)
        if certified(l,h,y,net):
            fixed[j] = False
            low, high = l,h
    return fixed, order

def check(x,y,fixed,net):
    low, high = bounds(x,fixed,net)
    m = margins(low,high,y,net)
    margin = int(np.delete(m,y).min())
    if margin>0:
        return 'verified', margin, ''
    A,b,W,c = net
    for k in np.argsort(m):
        if k==y or m[k]>0:
            continue
        direction = np.sign(((W[k]-W[y])*((A@x+b)>0))@A)
        trial = (x+EPS*direction*~fixed).clip(0,255)
        if logits(trial,net).argmax()!=y:
            return 'counterexample', margin, trial.astype('uint8').tobytes().hex()
    return 'unknown', margin, ''

def run():
    net = load()
    X,Y = dataset()
    X = X.numpy().astype('int64')
    ids = np.flatnonzero(logits(X,net).argmax(1)==Y.numpy())[:50]
    counts = Counter()
    with open('results.csv','w',newline='') as f:
        out = csv.writer(f)
        out.writerow('index y method eps count fraction generate_s verify_s status margin witness_hex fixed'.split())
        for i in ids:
            x,y = X[i],int(Y[i])
            start = perf_counter()
            mask, order = explain(x,y,net)
            for name in ('IBP-delete','saliency','top32'):
                if name!='IBP-delete':
                    start = perf_counter()
                    A,b,W,c = net
                    rank = np.argsort(abs((W[y]*((A@x+b)>0))@A),kind='stable')
                    mask = np.isin(np.arange(784),rank[784-(32 if name=="top32" else mask.sum()):])
                mid = perf_counter()
                result = check(x,y,mask,net)
                elapsed = perf_counter()-mid
                counts[name,result[0]] += 1
                out.writerow([i,y,name,EPS,mask.sum(),mask.mean(),mid-start,elapsed,*result,
                              ' '.join(map(str,np.flatnonzero(mask)))])
    print(counts)

if __name__=='__main__':
    run()

