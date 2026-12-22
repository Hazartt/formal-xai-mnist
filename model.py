import sys
import numpy as np
import torch
from torchvision.datasets import MNIST

def dataset(train=False):
    d = MNIST('data', train=train, download=True)
    return d.data.reshape(-1, 784), d.targets

def train():
    torch.manual_seed(17)
    torch.use_deterministic_algorithms(True)
    x, y = dataset(True)
    model = torch.nn.Sequential(torch.nn.Linear(784, 48), torch.nn.ReLU(), torch.nn.Linear(48, 10))
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    for _ in range(6):
        for i in torch.randperm(len(y)).split(256):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x[i].float()/255), y[i])
            loss.backward()
            opt.step()
    # Common positive logit denominator 255 * 1024**2
    params = [np.rint(p.detach().double().numpy()*s).astype('int64')
              for p, s in zip(model.parameters(), [1024, 255*1024, 1024, 255*1024**2])]
    np.savez('model.npz', A=params[0], b=params[1], W=params[2], c=params[3])

def load():
    with np.load('model.npz') as f:
        return tuple(f[k] for k in 'AbWc')

def logits(x, net):
    A, b, W, c = net
    return np.maximum(x @ A.T + b, 0) @ W.T + c

if __name__ == '__main__':
    torch.set_num_threads(4)
    if '--train' in sys.argv:
        train()
    x, y = dataset()
    pred = logits(x.numpy(), load()).argmax(1)
    print('correct', (pred == y.numpy()).sum(), '/', len(pred))
    if '--index' in sys.argv:
        i = int(sys.argv[sys.argv.index('--index')+1])
        print(i, 'label', int(y[i]), 'prediction', pred[i])
