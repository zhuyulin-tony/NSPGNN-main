import torch
import os
import os.path as osp
import matplotlib.pyplot as plt 
import seaborn as sns
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import argparse
import time
import pyro
from utils import get_dataset, Crocodile
import torch_geometric.transforms as T
from torch_geometric.data import Data
from torch_sparse import SparseTensor
import random
from multiprocessing import Process
from torch_geometric.utils import to_dense_adj, remove_self_loops
from NSPGCN_model import NSPGCN
from utils import accuracy
from sklearn.metrics import confusion_matrix
from utils import normalize_adj_tensor
from utils import load_data

parser = argparse.ArgumentParser()
parser.add_argument('--trial', type=int, default=10, help='trial.')
parser.add_argument('--seed', type=int, default=666, help='seed')
parser.add_argument('--dataset', default='chameleon', choices=['cora', 'citeseer', 'chameleon', 'squirrel', 'crocodile'])
parser.add_argument('--num_gcn_hidden', type=int, default=64, help='Number pf layers for gat')
parser.add_argument('--num_layers', type=int, default=3, choices=[2,3])
parser.add_argument('--patience', type=int, default=10000, help='Patience for early stopping.')
parser.add_argument('--epochs_gcn', type=int, default=500, choices=[8000])
parser.add_argument('--lr_gcn', type=float, default=0.01)
parser.add_argument('--device', default='cuda:0', type=str, help='cuda/cpu')
parser.add_argument('--attack', default=True, type=bool, help='attack')
parser.add_argument('--attack_model', default='Minmax', type=str, choices=['Mettack', 'Minmax'], help='attack model')
parser.add_argument('--ptb_rate', type=float, default=0.25, choices=[0.01,0.05,0.1,0.15,0.2,0.25], help='ptb_rate')
parser.add_argument('--k1', type=float, default=10, choices=[1,5,10,15,20,25,30], help='number of nearest neighbors for kNN graph.')
parser.add_argument('--k2', type=float, default=10, choices=[1,5,10,15,20,25,30], help='number of nearest neighbors for kNN graph.')

torch.cuda.empty_cache()
torch.cuda.init()
args = parser.parse_args()

test_acc_lst = []
for trial in range(args.trial): 
    np.random.seed(args.seed+trial)
    torch.manual_seed(args.seed+trial)
    if args.device != 'cpu':
        torch.cuda.manual_seed(args.seed+trial)
    
    dirs = '/'
    save_dir = dirs+'/'+args.dataset
    try:
        os.makedirs(save_dir)
    except:
        pass
    
    if args.dataset in ['cora', 'citeseer']:
        adj, features, labels = load_data(dataset=args.dataset)
        adj = np.array(adj.todense())
        features = np.array(features.todense())
        adj = torch.from_numpy(adj).to(args.device).float()
        adj.fill_diagonal_(0.)
        n_node = len(adj)
        edge_index = adj.nonzero().T
        adj_torch = SparseTensor(row=edge_index[0], col=edge_index[1], 
                                 value=torch.ones((edge_index.shape[1])).to(args.device), 
                                 sparse_sizes=(n_node, n_node)).to(args.device)
        features_torch = torch.from_numpy(features)
        data = Data(x=features_torch, edge_index=edge_index, y=torch.from_numpy(labels).long())
        features_torch = data.x.to(args.device)
        labels = data.y.cpu().data.numpy().reshape(-1,).astype('int')
    
    if args.dataset in ['Amazon-Photo']:
        path = osp.expanduser('dataset')
        path = osp.join(path, args.dataset)
        dataset = get_dataset(path, args.dataset)
        data = dataset[0]
        data.edge_index, _ = remove_self_loops(data.edge_index, torch.ones((data.edge_index.shape[1])).to(args.device))
        adj_torch = SparseTensor(row=data.edge_index[0], 
                                     col=data.edge_index[1], 
                                     value=torch.ones((data.edge_index.shape[1])),
                                     sparse_sizes=(data.num_nodes, data.num_nodes)).to(args.device)
        features_torch = data.x.to(args.device)
        labels = data.y.cpu().data.numpy().reshape(-1,).astype('int')
    
    if args.dataset in ['chameleon', 'squirrel']:
        # use everything from "geom_gcn_preprocess=False" and
        # only the node label y from "geom_gcn_preprocess=True"
        path = osp.expanduser('dataset')
        path = osp.join(path, args.dataset)
        dataset, data = get_dataset(path, args.dataset)
        data.edge_index, _ = remove_self_loops(data.edge_index, torch.ones((data.edge_index.shape[1])).to(args.device))
        adj_torch = SparseTensor(row=data.edge_index[0], 
                                 col=data.edge_index[1], 
                                 value=torch.ones((data.edge_index.shape[1]))).to(args.device)
        features_torch = data.x.to(args.device)
        labels = dataset[0].y.cpu().data.numpy().reshape(-1,).astype('int')
    
    if args.dataset == 'crocodile':
        path = osp.expanduser('dataset')
        path = osp.join(path, args.dataset)
        dataset, data = get_dataset(path, args.dataset)
        labels = np.loadtxt(save_dir+'/labels.txt')
        dataset.data.y = torch.from_numpy(labels).long()
        data.y = torch.from_numpy(labels).long()
        data.edge_index, _ = remove_self_loops(data.edge_index, torch.ones((data.edge_index.shape[1])).to(args.device))
        adj_torch = SparseTensor(row=data.edge_index[0], 
                                 col=data.edge_index[1], 
                                 value=torch.ones((data.edge_index.shape[1]))).to(args.device)
        features_torch = data.x.to(args.device)
        labels = dataset[0].y.cpu().data.numpy().reshape(-1,).astype('int')
    
    if args.dataset in ['chameleon', 'squirrel', 'crocodile']:
        data = data.to(args.device)
        
    labels = torch.from_numpy(labels).to(args.device).long()
    idx_train = np.loadtxt(save_dir+'/idx_train.txt', dtype='int32')
    idx_val = np.loadtxt(save_dir+'/idx_val.txt', dtype='int32')
    idx_labeled = np.concatenate((idx_train, idx_val))
    idx_test = np.loadtxt(save_dir+'/idx_test.txt', dtype='int32')
    
    n_node = adj_torch.size(0)
    n_class = int(labels.max().item()+1)

    if args.attack:
        if args.attack_model == 'Mettack':
            adj_mod = torch.from_numpy(np.loadtxt(save_dir+'/adj_mettack_'+str(args.ptb_rate)+'.txt')).to(args.device)
            adj_mod.fill_diagonal_(0.)
        elif args.attack_model == 'Minmax':
            adj_mod = torch.from_numpy(np.loadtxt(save_dir+'/adj_minmax_'+str(args.ptb_rate)+'.txt')).to(args.device)
            adj_mod.fill_diagonal_(0.)
        edge_index_mod = adj_mod.nonzero().T
        adj_torch = SparseTensor(row=edge_index_mod[0], 
                                 col=edge_index_mod[1], 
                                 value=torch.ones((edge_index_mod.shape[1])).to(args.device), 
                                 sparse_sizes=(n_node, n_node)).to(args.device)
    
    adj = adj_torch.to_dense()
    
    "deploy models"
    model = NSPGCN(in_size=features_torch.shape[1], 
                   hidden_size=args.num_gcn_hidden, 
                   out_size=n_class, 
                   num_layers=args.num_layers, 
                   n_node=n_node,
                   dropout=0.5,
                   device=args.device).to(args.device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr_gcn)
    
    adj_knn1 = model.get_kNN_graph(features_torch, adj, args.k1, order=1)
    adj_knn2 = model.get_kNN_graph(features_torch, adj, args.k1, order=2)
    adj_knn_inv1 = model.get_kNN_graph_inv(features_torch, adj, args.k2, order=1)
    adj_knn_inv2 = model.get_kNN_graph_inv(features_torch, adj, args.k2, order=2)
    adj_knn1 = normalize_adj_tensor(adj_knn1, adj_knn1.device)
    adj_knn2 = normalize_adj_tensor(adj_knn2, adj_knn2.device)
    adj_knn_inv1 = normalize_adj_tensor(adj_knn_inv1, adj_knn_inv1.device)
    adj_knn_inv2 = normalize_adj_tensor(adj_knn_inv2, adj_knn_inv2.device)
    
    best_epoch, best_acc = -1, 0.
    for epoch in range(args.epochs_gcn):
        model.train()
        optimizer.zero_grad()
        outs = model(adj_knn1, adj_knn2, adj_knn_inv1, adj_knn_inv2, features_torch)
        train_loss = F.nll_loss(outs[idx_train], labels[idx_train])
        preds = outs.argmax(1).long()
        preds[idx_labeled] = labels[idx_labeled]
        
        train_loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            outs = model(adj_knn1, adj_knn2, adj_knn_inv1, adj_knn_inv2, features_torch)
            train_loss = F.nll_loss(outs[idx_train], labels[idx_train])
            val_loss = F.nll_loss(torch.log(outs[idx_val]), labels[idx_val])
            val_acc = accuracy(outs[idx_val], labels[idx_val])
            test_acc = accuracy(outs[idx_test], labels[idx_test])
    
        if val_acc >= best_acc:
            best_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), save_dir+'/checkpoint/'+str(args.dataset)+'_best_NSPGCN_'+str(args.attack_model)+'_'+str(args.ptb_rate))
            patience = 0
        else:
            patience += 1
        if patience == args.patience:
            print('\nEarly stopping at epoch {}'.format(epoch))
            running_epoch = epoch
            break
        print('epoch', epoch, 'train loss', np.round(train_loss.item(),3), 
              'val acc', np.round(val_acc.item(),3), 'test acc', np.round(test_acc.item(),3))
    
    model.load_state_dict(torch.load(save_dir+'/checkpoint/'+str(args.dataset)+'_best_NSPGCN_'+str(args.attack_model)+'_'+str(args.ptb_rate)))
    test_accs = []
    for s in range(1):
        
        np.random.seed(args.seed+s)
        torch.manual_seed(args.seed+s)
        if args.device != 'cpu':
            torch.cuda.manual_seed(args.seed+s)
        
        model.eval()
        with torch.no_grad():
            outs = model(adj_knn1, adj_knn2, adj_knn_inv1, adj_knn_inv2, features_torch)
            preds = outs.argmax(1).long()
            test_acc = (preds[idx_test] == labels[idx_test]).sum() / len(idx_test)
            test_accs.append(test_acc.item())
    test_accs = np.array(test_accs)
    print('best test acc', test_accs.mean())
    test_acc_lst.append(test_acc.item())

print('test acc mean', np.array(test_acc_lst).mean())
print('test acc std', np.array(test_acc_lst).std())
