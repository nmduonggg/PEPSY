from torch.utils.data import Dataset
import numpy as np
import os
import pickle
import random

from torch.utils.data import Dataset
import numpy as np
import os
import pickle
import random

class PTBXLReduceDataset(Dataset):
    def __init__(self, root, download=True, 
                 standard_scaler=True, train=True, 
                 crop_length=250, valid=False, pm=0.0, ps=0.0,
                 impute_path=None):
        self.root = root
        self.standard_scaler = standard_scaler
        self.train = train
        self.crop_length = crop_length
        self.pm=pm
        self.ps=ps
        self.imputation = (impute_path != None)

        if not os.path.exists(self.root):
            if download:
                print('Downloading PTBXL Dataset...', end=' ')
                os.makedirs(root, exist_ok=True)
                os.system('bash ./benchmark/ptbxl_classification_lm/download.sh')
                print('done!')
            else:
                raise RuntimeError('Dataset not found. You can use download=True to download it')
        if self.train:
            self.x = np.load(os.path.join(self.root, 'x_train.npy'), allow_pickle=True, fix_imports=True)        # (3170, 1000, 12)
            self.y = np.load(os.path.join(self.root, 'y_train.npy'), allow_pickle=True, fix_imports=True)        # (3170,)
            self.y[self.y == 1] = 0
            self.y[self.y == 5] = 1
            self.y[self.y == 6] = 2
            self.y[self.y == 7] = 3
            self.y[self.y == 8] = 4
        else:
            self.x = np.load(os.path.join(self.root, 'x_test.npy'), allow_pickle=True, fix_imports=True)
            self.y = np.load(os.path.join(self.root, 'y_test.npy'), allow_pickle=True, fix_imports=True)
            self.y[self.y == 1] = 0
            self.y[self.y == 5] = 1
            self.y[self.y == 6] = 2
            self.y[self.y == 7] = 3
            self.y[self.y == 8] = 4
        if self.standard_scaler:
            self.ss = pickle.load(open(os.path.join(self.root, 'standard_scaler.pkl'), 'rb'))
            x_tmp = list()
            for x in self.x:
                x_shape = x.shape
                x_tmp.append(self.ss.transform(x.flatten()[:, np.newaxis]).reshape(x_shape))
            self.x = np.array(x_tmp)
            # import pdb; pdb.set_trace()
            
        self.impute = None
        impute_path = None
        if impute_path is not None:
            if self.train:
                self.impute = np.load(os.path.join(impute_path, 'x_train.npy'), allow_pickle=True, fix_imports=True)
            else:
                self.impute = np.load(os.path.join(impute_path, 'x_test.npy'), allow_pickle=True, fix_imports=True)
            
    def standardize(self, x):
        mean = np.mean(x, axis=1, keepdims=True)
        std = np.std(x, axis=1, keepdims=True)
        return (x - mean) / std
    
    def adjust_crop_length(self, crop_length):
        print("Reset crop length to: ", crop_length)
        self.crop_length = crop_length
        return
            
    def normalize(self, x): 
        pmax = np.max(x, axis=1, keepdims=True) 
        pmin = np.min(x, axis=1, keepdims=True) 
        return (x - pmin) / (pmax - pmin + 1e-9)
    
    def __len__(self):
        return self.y.shape[0]
    
    def __getitem__(self, index):
        x = self.x[index]
        y = self.y[index]
        start_idx = random.randint(0, x.shape[0] - self.crop_length - 1)
        # start_idx=0
        x = x[start_idx:start_idx + self.crop_length].transpose().astype(np.float32)
        
        x = self.normalize(x).astype(np.float32)
        x = x.astype(np.float32)
        y = y.astype(np.float32)
        self.impute=None
        if self.impute is None:
            return x, y
        else:
            imp = self.impute[index]    # LxC
            imp = imp[:self.crop_length].transpose().astype(np.float32)
            imp = self.normalize(imp).astype(np.float32)
            
            return x, imp, y
    
if __name__ == '__main__':
    dataset = PTBXL_REDUCE_Dataset(root='./benchmark/RAW_DATA/PTBXL_REDUCE', standard_scaler=True, train=True)
