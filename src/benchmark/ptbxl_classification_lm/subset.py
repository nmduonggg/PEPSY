import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Subset
import random

class ClientSubset(Subset):
    """Custom Subset for local missing setting
    """
    def __init__(self, dataset, indices, seed=0):
        super(ClientSubset, self).__init__(dataset, indices)
        self.x_missing = dict()
        self.seed=seed
        self.crop_length = self.dataset.crop_length
        
    def reset_missing_dict(self):
        self.x_missing = dict()
    
    def local_missing_setup(self, leads, ps, pm, local_missing_leads=None):
        """
        Local missing setup for client dataset. Will be called after clients have their own datasets
        args:
            leads: client leads
        """
        self.reset_missing_dict()
        random.seed(self.seed)
        if local_missing_leads is None:
            local_missing_leads = sorted(leads, key=lambda x: random.random())[:int(len(leads)*pm)]
            local_missing_leads.sort()
        
        missing_indices_leads = list()
        for i, ml in enumerate(local_missing_leads):
            random.seed(self.seed+i)
            tmp_indices = sorted(self.indices, key=lambda x: random.random())
            
            if i < len(local_missing_leads)-1:
                missing_indices = tmp_indices[:int(len(tmp_indices)*ps)]
                missing_indices_leads.append(missing_indices)   # list of list
            else:
                have_most_miss = set()
                for j, indices_lead in enumerate(missing_indices_leads):
                    if j==0: have_most_miss = set(indices_lead)
                    else:
                        have_most_miss = have_most_miss.intersection(set(indices_lead))
                valid_indices = list(set(tmp_indices) - have_most_miss)
                valid_indices = sorted(valid_indices, key=lambda x: random.random())
                
                missing_indices = valid_indices[:int(len(valid_indices)*ps)]
                missing_indices_leads.append(missing_indices)
                
            
        missing_indices = list()
        for ml_indices in missing_indices_leads:
            missing_indices += ml_indices
        missing_indices = set(missing_indices)
        print(f"Missing leads {local_missing_leads} from {leads} with {ps*100}%")
        x_missing = {}
        
        for idx in missing_indices: # idx in self.dataset
            x_orig, y = self.dataset[idx]
            x_new = x_orig[:, :]    # 12 x D
            for i, lead in enumerate(local_missing_leads):
                if idx in missing_indices_leads[i]:
                    x_new[lead, :] = -1
            x_missing[idx] = (x_new, y)
            
        self.x_missing = x_missing
        
    def global_missing_setup(self, leads, ps, pm):
        # only use for motivation
        self.reset_missing_dict()
        random.seed(self.seed)
        
        full_leads = list(range(12))
        x_missing = {}
        
        for idx in self.indices:
            x_orig, y = self.dataset[idx]
            x_new = x_orig[:, :]
            for fl in full_leads:
                if fl not in leads: # missing
                    x_new[fl, :] = -1
            x_missing[idx] = (x_new, y)
        self.x_missing = x_missing
        
        
    def save_data_dist(self, pm, ps, fn=None):
        
        cnt = [0 for i in range(12)]
        dist = np.zeros([12*40, self.__len__(), 3])
        # loop over dataset
        for i in range(self.__len__()):
            x, y = self.__getitem__(i)
            nleads = x.shape[0]
            for lid in range(nleads):
                if x[lid, 0] != -1:  
                    cnt[lid] += 1
                    dist[lid*40: (lid+1)*40, i, :] = np.array((255, 165, 0)) # orange
                else: 
                    dist[lid*40: (lid+1)*40, i, :] = (0, 0, 255)   # blue
                    continue
                
        # visualize
        fig = plt.figure(figsize=(8, 6))
        x_draw = [f'{i+1}' for i in range(12)]
        y1 = [c / self.__len__() for c in cnt]
        y2 = [1 for i in range(12)]
        plt.bar(x_draw, y2, color='blue')
        plt.bar(x_draw, y1, color='orange')
        plt.rc('xtick', labelsize=18)
        plt.rc('ytick', labelsize=18)
        plt.xlabel('Modality index', fontsize=20)
        plt.ylabel('Propotion in the dataset', fontsize=20)
        plt.tight_layout()
        fn = f"config_{pm}_{ps}.png" if fn is None else "config_"+fn
        fn_dist = f"dist_{pm}_{ps}.png" if fn is None else "dist_"+fn
        fig.savefig(
            os.path.join(f"./visualize_notebooks/plots/", fn), )
        plt.close(fig)
        
        if "client" not in fn:
            fig = plt.figure(figsize=(8, 6))
            plt.imshow(dist.astype(np.uint8)[:, 0:600, :])
            plt.yticks(ticks=np.arange(0, 40 * 12 + 1, 40),
                    labels=np.arange(0, 13))
            plt.xticks(ticks=np.arange(0, 600, 200).tolist() + [600],
                    labels=np.arange(0, 600, 200).tolist() + [600])
            plt.rc('xtick', labelsize=18)
            plt.rc('ytick', labelsize=18)
            plt.xlabel('Sample index', fontsize=20)
            plt.ylabel('Modality index', fontsize=20)
            fig.savefig(
                os.path.join(f"/home/manhduong/Local-Missing-FL/visualize_notebooks/plots/", fn_dist), )
        
        
    def adjust_crop_length(self, crop_length):
        self.dataset.adjust_crop_length(crop_length)
        self.crop_length = crop_length
        return
    
    def __getitem__(self, idx):
        if isinstance(idx, list):
            outs = list()
            for i in idx:
                orig_idx = idx[i]
                if orig_idx in self.x_missing:
                    x, y = self.x_missing[orig_idx]
                    x = x[:, :self.crop_length]
                    out = (x, y)
                else:
                    out = self.dataset[orig_idx]
                outs.append(out)
            return outs
        orig_idx = self.indices[idx]
        out = self.x_missing[orig_idx] if orig_idx in self.x_missing else self.dataset[orig_idx]
        return out
    
    def __getitems__(self, indices):
        # add batched sampling support when parent dataset supports it.
        # see torch.utils.data._utils.fetch._MapDatasetFetcher
        outs = list()
        for idx in indices:
            orig_idx = self.indices[idx]
            if orig_idx in self.x_missing:
                x, y = self.x_missing[orig_idx]
                x = x[:, :self.crop_length]
                out = (x, y)
            else:
                out = self.dataset[orig_idx]
            outs.append(out)
        return outs
    
    def __len__(self):
        return len(self.indices)
    
class ImputedClientSubset(ClientSubset):
    def __init__(self, dataset, indices, seed=0):
        super().__init__(dataset, indices, seed)
        
    def local_missing_setup(self, leads, ps, pm, local_missing_leads=None):
        """
        Local missing setup for client dataset. Will be called after clients have their own datasets.
        In Imputed version, the batch contains 3 elements: x, imputed, y.
        args:
            leads: client leads
        """
        self.reset_missing_dict()
        random.seed(self.seed)
        if local_missing_leads is None:
            local_missing_leads = sorted(leads, key=lambda x: random.random())[:int(len(leads)*pm)]
            local_missing_leads.sort()
        
        missing_indices_leads = list()
        for i, ml in enumerate(local_missing_leads):
            random.seed(self.seed+i)
            tmp_indices = sorted(self.indices, key=lambda x: random.random())
            
            if i < len(local_missing_leads)-1:
                missing_indices = tmp_indices[:int(len(tmp_indices)*ps)]
                missing_indices_leads.append(missing_indices)   # list of list
            else:
                have_most_miss = set()
                for j, indices_lead in enumerate(missing_indices_leads):
                    if j==0: have_most_miss = set(indices_lead)
                    else:
                        have_most_miss = have_most_miss.intersection(set(indices_lead))
                valid_indices = list(set(tmp_indices) - have_most_miss)
                valid_indices = sorted(valid_indices, key=lambda x: random.random())
                
                missing_indices = valid_indices[:int(len(valid_indices)*ps)]
                missing_indices_leads.append(missing_indices)
                
            
        missing_indices = list()
        for ml_indices in missing_indices_leads:
            missing_indices += ml_indices
        missing_indices = set(missing_indices)
        print(f"Missing leads {local_missing_leads} from {leads} with {ps*100}%")
        x_missing = {}
        
        for idx in missing_indices: # idx in self.dataset
            x_orig, y = self.dataset[idx]
            x_new = x_orig[:, :]    # 12 x D
            for i, lead in enumerate(local_missing_leads):
                if idx in missing_indices_leads[i]:
                    x_new[lead, :] = -1 # simply replace
            x_missing[idx] = (x_new, y)
            
        self.x_missing = x_missing
        
    def __getitem__(self, idx):
        if isinstance(idx, list):
            return self.__getitems__(idx)
        
        orig_idx = self.indices[idx]
        out = self.x_missing[orig_idx] if orig_idx in self.x_missing else self.dataset[orig_idx]
        return out
    
    def __getitems__(self, indices):
        # add batched sampling support when parent dataset supports it.
        # see torch.utils.data._utils.fetch._MapDatasetFetcher
        outs = list()
        for idx in indices:
            orig_idx = self.indices[idx]
            if orig_idx in self.x_missing:
                x, y = self.x_missing[orig_idx]
                x = x[:, :self.crop_length]
                out = (x, y)
            else:
                x, y = self.dataset[orig_idx]
                out = (x, y)
            outs.append(out)
        return outs