from .dataset import EDFDataset
from benchmark.toolkits import DefaultTaskGen
from benchmark.toolkits import ClassificationCalculator
from benchmark.toolkits import IDXTaskPipe
import os
import ujson
import importlib
import random
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score
import numpy as np
import json
import matplotlib.pyplot as plt
import cv2

import warnings
warnings.filterwarnings('ignore')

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
        
    def save_data_dist(self, pm, ps, fn=None):
        
        cnt = [0 for i in range(7)]
        dist = np.zeros([7*40, self.__len__(), 3])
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
        x_draw = [f'{i+1}' for i in range(7)]
        y1 = [c / self.__len__() for c in cnt]
        y2 = [1 for i in range(7)]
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
            plt.yticks(ticks=np.arange(0, 40 * 7 + 1, 40),
                    labels=np.arange(0, 8))
            plt.xticks(ticks=np.arange(0, 600, 200).tolist() + [600],
                    labels=np.arange(0, 600, 200).tolist() + [600])
            plt.rc('xtick', labelsize=18)
            plt.rc('ytick', labelsize=18)
            plt.xlabel('Sample index', fontsize=20)
            plt.ylabel('Modality index', fontsize=20)
            fig.savefig(
                os.path.join(f"./visualize_notebooks/plots/", fn_dist), )
        
        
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

class TaskPipe(IDXTaskPipe):
    TaskDataset = ClientSubset
    @classmethod
    def load_task(cls, task_path):
        with open(os.path.join(task_path, 'data.json'), 'r') as inf:
            feddata = ujson.load(inf)
        class_path = feddata['datasrc']['class_path']
        class_name = feddata['datasrc']['class_name']
        
        origin_class = getattr(importlib.import_module(class_path), class_name)
        origin_train_data = cls.args_to_dataset(origin_class, feddata['datasrc']['train_args'])
        origin_test_data = cls.args_to_dataset(origin_class, feddata['datasrc']['test_args'])
        test_data = cls.TaskDataset(origin_test_data, [_ for _ in range(len(origin_test_data))])
        train_datas = []
        valid_datas = []
        modalities_list = []
        for i, name in enumerate(feddata['client_names']):
            train_data = feddata[name]['dtrain']    # sample idx
            valid_data = feddata[name]['dvalid']
            if cls._cross_validation:
                k = len(train_data)
                train_data.extend(valid_data)
                random.shuffle(train_data)
                all_data = train_data
                train_data = all_data[:k]
                valid_data = all_data[k:]
            if cls._train_on_all:
                train_data.extend(valid_data)
            train_datas.append(cls.TaskDataset(origin_train_data, train_data, seed=i))
            valid_datas.append(cls.TaskDataset(origin_train_data, valid_data, seed=i))
            modalities_list.append(feddata[name]['modalities'])
            # modalities_list.append(list(range(12)))
        return train_datas, valid_datas, test_data, feddata['client_names'], modalities_list

def save_task(generator):
    """
    Store the splited indices of the local data in the original dataset (source dataset) into the disk as .json file
    The input 'generator' must have attributes:
        :taskpath: string. the path of storing
        :train_data: the training dataset which is a dict {'x':..., 'y':...}
        :test_data: the testing dataset which is a dict {'x':..., 'y':...}
        :train_cidxs: a list of lists of integer. The splited indices in train_data of the training part of each local dataset
        :valid_cidxs: a list of lists of integer. The splited indices in train_data of the valiadtion part of each local dataset
        :client_names: a list of strings. The names of all the clients, which is used to index the clients' data in .json file
        :source_dict: a dict that contains parameters which is necessary to dynamically importing the original Dataset class and generating instances
                For example, for MNIST using this task pipe, the source_dict should be like:
                {'class_path': 'torchvision.datasets',
                    'class_name': 'MNIST',
                    'train_args': {'root': '"'+MNIST_rawdata_path+'"', 'download': 'True', 'transform': 'transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])','train': 'True'},
                    'test_args': {'root': '"'+MNIST_rawdata_path+'"', 'download': 'True', 'transform': 'transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])', 'train': 'False'}
                }
        :return:
    """
    feddata = {
        'store': 'IDX',
        'client_names': generator.cnames,
        'dtest': [i for i in range(len(generator.test_data))],
        'datasrc': generator.source_dict
    }
    for cid in range(len(generator.cnames)):
        if generator.specific_training_leads:
            # import pdb; pdb.set_trace()
            feddata[generator.cnames[cid]] = {
                'modalities': generator.specific_training_leads[cid],
                'dtrain': generator.train_cidxs[cid],
                'dvalid': generator.valid_cidxs[cid]
            }
        else:
            feddata[generator.cnames[cid]] = {
                'dtrain': generator.train_cidxs[cid],
                'dvalid': generator.valid_cidxs[cid]
            }
    with open(os.path.join(generator.taskpath, 'data.json'), 'w') as outf:
        ujson.dump(feddata, outf, default=convert)
    return
    
def convert(o):
    if isinstance(o, np.int64): return int(o)  
    raise TypeError

def iid_divide(l, g):
    """
    https://github.com/TalwalkarLab/leaf/blob/master/data/utils/sample.py
    divide list `l` among `g` groups
    each group has either `int(len(l)/g)` or `int(len(l)/g)+1` elements
    returns a list of groups
    """
    num_elems = len(l)
    group_size = int(len(l) / g)
    num_big_groups = num_elems - g * group_size
    num_small_groups = g - num_big_groups
    glist = []
    for i in range(num_small_groups):
        glist.append(l[group_size * i: group_size * (i + 1)])
    bi = group_size * num_small_groups
    group_size += 1
    for i in range(num_big_groups):
        glist.append(l[bi + group_size * i:bi + group_size * (i + 1)])
    return glist


def split_list_by_indices(l, indices):
    """
    divide list `l` given indices into `len(indices)` sub-lists
    sub-list `i` starts from `indices[i]` and stops at `indices[i+1]`
    returns a list of sub-lists
    """
    res = []
    current_index = 0
    for index in indices:
        res.append(l[current_index: index])
        current_index = index

    return res


def by_labels_non_iid_split(dataset, n_classes, n_clients, n_clusters, alpha, frac, seed=1234):
    """
    split classification dataset among `n_clients`. The dataset is split as follow:
        1) classes are grouped into `n_clusters`
        2) for each cluster `c`, samples are partitioned across clients using dirichlet distribution

    Inspired by the split in "Federated Learning with Matched Averaging"__(https://arxiv.org/abs/2002.06440)

    :param dataset:
    :type dataset: torch.utils.Dataset
    :param n_classes: number of classes present in `dataset`
    :param n_clients: number of clients
    :param n_clusters: number of clusters to consider; if it is `-1`, then `n_clusters = n_classes`
    :param alpha: parameter controlling the diversity among clients
    :param frac: fraction of dataset to use
    :param seed:
    :return: list (size `n_clients`) of subgroups, each subgroup is a list of indices.
    """
    if n_clusters == -1:
        n_clusters = n_classes

    rng_seed = (seed if (seed is not None and seed >= 0) else int(time.time()))
    rng = random.Random(rng_seed)
    np.random.seed(rng_seed)

    all_labels = list(range(n_classes))
    rng.shuffle(all_labels)
    clusters_labels = iid_divide(all_labels, n_clusters)        #cluster=class

    label2cluster = dict()  # maps label to its cluster
    for group_idx, labels in enumerate(clusters_labels):
        for label in labels:
            label2cluster[label] = group_idx
    # get subset
    n_samples = int(len(dataset) * frac)
    selected_indices = np.random.randint(0, len(dataset), n_samples)

    clusters_sizes = np.zeros(n_clusters, dtype=int)
    clusters = {k: [] for k in range(n_clusters)}       # class:[indices]
    for idx in selected_indices:
        _, label = dataset[idx]
        # import pdb; pdb.set_trace()
        group_id = label2cluster[int(label)]
        clusters_sizes[group_id] += 1
        clusters[group_id].append(idx)

    for _, cluster in clusters.items():
        rng.shuffle(cluster)

    clients_indices = [[] for _ in range(n_clients)]        
    clients_counts = np.zeros((n_clusters, n_clients), dtype=np.int64)  # number of samples by client from each cluster
    
    for cluster_id in range(n_clusters):
            weights = np.random.dirichlet(alpha=alpha * np.ones(n_clients))
            clients_counts[cluster_id] = np.random.multinomial(clusters_sizes[cluster_id], weights)

    
    clients_counts = np.cumsum(clients_counts, axis=1)

    for cluster_id in range(n_clusters):
        cluster_split = split_list_by_indices(clusters[cluster_id], clients_counts[cluster_id])

        for client_id, indices in enumerate(cluster_split):
            # clients_indices[client_id] += list(indices)
            clients_indices[client_id] += indices
            # import pdb; pdb.set_trace()

                    
    return clients_indices


def noniid_partition(generator):
    print(generator)
    labels = np.unique(generator.train_data.y)
    # import pdb; pdb.set_trace()
    clients_indices = by_labels_non_iid_split(generator.train_data, labels.shape[0], generator.num_clients, labels.shape[0], generator.skewness, frac=1, seed=generator.seed)
    # import pdb; pdb.set_trace()
    return clients_indices    


def iid_partition(generator):
    print(generator)
    # import pdb; pdb.set_trace()
    labels = np.unique(generator.train_data.y)
    local_datas = [[] for _ in range(generator.num_clients)]
    for label in labels:
        permutation = np.random.permutation(np.where(generator.train_data.y == label)[0])
        split = np.array_split(permutation, generator.num_clients)
        for i, idxs in enumerate(split):
            local_datas[i] += idxs.tolist()
    # import pdb; pdb.set_trace()
    return local_datas
    

class TaskGen(DefaultTaskGen):
    def __init__(self, dist_id, num_clients=1, skewness=0.5, local_hld_rate=0.0, seed=0, 
                 percentages=None, missing=False, modal_equality=False, modal_missing_case3=False, 
                 modal_missing_case4=False, imputation=False):
        super(TaskGen, self).__init__(benchmark='edf_classification_lm',
                                      dist_id=dist_id,
                                      num_clients=num_clients,
                                      skewness=skewness,
                                      rawdata_path='./benchmark/RAW_DATA/SLEEP_EDF/final_data',
                                      local_hld_rate=local_hld_rate,
                                      seed = seed
                                      )
        if self.dist_id == 1:
            self.partition = noniid_partition
        else:
            self.partition = iid_partition
        # self.local_holdout = local_holdout
        self.num_classes = 5
        self.save_task = save_task
        self.visualize = self.visualize_by_class
        self.source_dict = {
            'class_path': 'benchmark.edf_classification_lm.dataset',
            'class_name': 'EDFDataset',
            'train_args': {
                'root': '"'+self.rawdata_path+'"',
                'download': 'True',
                'standard_scaler': 'True',
                'train':'True',
            },
            'test_args': {
                'root': '"'+self.rawdata_path+'"',
                'download': 'True',
                'standard_scaler': 'True',
                'train': 'False'
            }
        }
        
        self.missing = missing
        self.modal_equality = modal_equality
        self.modal_missing_case3 = modal_missing_case3
        self.modal_missing_case4 = modal_missing_case4
        self.specific_training_leads = None
        self.local_holdout_rate = 0.0

       
        self.specific_training_leads = [
            list(range(5)) for _ in range(self.num_clients)
        ]
        self.taskname = self.taskname + '_full_modal_local_missing'
        self.taskpath = os.path.join(self.task_rootpath, self.taskname)

    # def local_holdout(self, local_datas, shuffle=False):
    #     """split each local dataset into train data and valid data according the rate."""
    #     train_cidxs = []
    #     valid_cidxs = []
    #     for local_data in local_datas:
    #         if shuffle:
    #             np.random.shuffle(local_data)
    #         k = int(len(local_data) * (1-self.local_holdout_rate))
    #         train_cidxs.append(local_data[:k])
    #         valid_cidxs.append(local_data[k:])
    #     return train_cidxs, valid_cidxs

    def load_data(self):
        self.train_data = EDFDataset(
            root=self.rawdata_path,
            download=True,
            standard_scaler=True,
            train=True, 
        )
        # self.valid_data = PTBXLReduceDataset(
        #     root=self.rawdata_path,
        #     download=True,
        #     standard_scaler=True,
        #     train=True,
        #     valid=True
        # )
        # import pdb; pdb.set_trace()
        self.test_data = EDFDataset(
            root=self.rawdata_path,
            download=True,
            standard_scaler=True,
            train=False,
        )
    
    # def local_holdout(self, local_datas, shuffle=False):
    #     """split each local dataset into train data and valid data according the rate."""
    #     train_cidxs = []
    #     valid_cidxs = []
    #     for local_data in local_datas:
    #         if shuffle:
    #             np.random.shuffle(local_data)
    #         k = int(len(local_data) * (1-self.local_holdout_rate))
    #         train_cidxs.append(local_data[:k])
    #         valid_cidxs.append(local_data[k:])
        
    #     return train_cidxs, valid_cidxs
    
class TaskCalculator(ClassificationCalculator):
    def __init__(self, device, optimizer_name='sgd'):
        super(TaskCalculator, self).__init__(device, optimizer_name)
        self.n_leads = 7
        self.DataLoader = DataLoader

    def train_one_step(self, model, data, leads,
                       quantile=0.75, matrix=None, contrastive_weight=0.2,
                       top_k=3):
        """
        :param model: the model to train
        :param data: the training dataset
        :param matrix: weight for adjacency matrix A
        :return: dict of train-one-step's result, which should at least contains the key 'loss'
        """
        tdata = self.data_to_device(data)
        # import pdb; pdb.set_trace()
        # try:
        #     loss = model(tdata[0], tdata[-1], leads, 
        #                 quantile=quantile, matrix=matrix,
        #                 contrastive_weight=contrastive_weight, top_k=top_k)
        # except:
        #     loss = model(tdata[0], tdata[-1], leads, 
        #                 quantile=quantile, matrix=matrix,
        #                 contrastive_weight=contrastive_weight)
        loss = model(tdata[0], tdata[-1], leads, 
                    quantile=quantile, matrix=matrix,
                    contrastive_weight=contrastive_weight, top_k=top_k)
            
        return {'loss': loss}

    @torch.no_grad()
    def test(self, model, dataset, leads, 
             quantile=0.75, batch_size=64, num_workers=0, 
             matrix=None, contrastive_weight=0.2):
        """
        Metric = [mean_accuracy, mean_loss]
        :param model:
        :param dataset:
        :param batch_size:
        :return: [mean_accuracy, mean_loss]
        """
        model.eval()
        if batch_size==-1:batch_size=len(dataset)
        data_loader = self.get_data_loader(dataset, batch_size=batch_size, num_workers=num_workers)
        total_loss = 0.0
        labels = list()
        predicts = list()
        for batch_id, batch_data in enumerate(data_loader):
            batch_data = self.data_to_device(batch_data)
            labels.extend(batch_data[1].cpu().tolist())
            # import pdb; pdb.set_trace()
            
            loss_leads, loss, outputs = model(batch_data[0], batch_data[-1],
                                              leads, quantile=quantile, matrix=matrix,
                                              contrastive_weight=contrastive_weight)
            total_loss += loss.item() * len(batch_data[-1])
            cur_predict = torch.softmax(outputs, dim=1)
            predicts.extend(torch.argmax(torch.softmax(outputs, dim=1), dim=1).cpu().tolist())
        
        labels = np.array(labels)
        predicts = np.array(predicts)
        accuracy = accuracy_score(labels, predicts)
        return {
            'loss': total_loss / len(dataset),
            'acc': accuracy
        }
        
    @torch.no_grad()
    def evaluate(self, model, dataset, leads, batch_size=64, num_workers=0):
        """
        Metric = [mean_accuracy, mean_loss]
        :param model:
        :param dataset:
        :param batch_size:
        :return: [mean_accuracy, mean_loss]
        """
        model.eval()
        if batch_size==-1:batch_size=len(dataset)
        data_loader = self.get_data_loader(dataset, batch_size=batch_size, num_workers=num_workers)
        # import pdb; pdb.set_trace()    

        # total_loss = []
        labels = list()
        predicts = list()
        total_loss = list()
        for batch_id, batch_data in enumerate(data_loader):
            batch_data = self.data_to_device(batch_data)
            labels.extend(batch_data[1].cpu().tolist())
            logvar, loss_, outputs = model(batch_data[0], batch_data[-1], leads)
            # import pdb; pdb.set_trace()    
            logvar = torch.exp(torch.tensor(logvar).to(outputs.device))
            
            total_loss.append(torch.exp(logvar))
            
        
        loss_eval = torch.mean(torch.cat(total_loss, dim=0))

        return loss_eval


    @torch.no_grad()
    def server_test(self, model, dataset, leads, batch_size=64, num_workers=0):
        """
        Metric = [mean_accuracy, mean_loss]
        :param model:
        :param dataset:
        :param batch_size:
        :return: [mean_accuracy, mean_loss]
        """
        model.eval()
        if batch_size==-1:batch_size=len(dataset)
        data_loader = self.get_data_loader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
        result = dict() 
        for test_combi_index in range(len(leads)):
            total_loss = 0.0
            labels = list()
            predicts = list()   
            # loss_each_modal = [[] for i in range(self.n_leads)]
            # loss_each_modal = [0]*12
            for batch_id, batch_data in enumerate(data_loader):
                batch_data = self.data_to_device(batch_data)
                labels.extend(batch_data[1].cpu().tolist())
                loss_leads, loss, outputs = model(batch_data[0], batch_data[-1], leads[test_combi_index])

                total_loss += loss.item() * len(batch_data[-1])
                predicts.extend(torch.argmax(torch.softmax(outputs, dim=1), dim=1).cpu().tolist())
            labels = np.array(labels)
            predicts = np.array(predicts)
            accuracy = accuracy_score(labels, predicts)
            
            result['loss'+str(test_combi_index+1)] = total_loss / len(dataset)
            result['acc'+str(test_combi_index+1)] = accuracy

        return result
    
    @torch.no_grad()
    def lm_server_test(self, model, dataset, leads, rates,
                       quantile=0.75, visualize=False, matrix=None,
                       batch_size=64, num_workers=0, ps=0.0,
                       pm=0.0, contrastive_weight=0.2, local_missing_leads=None):
        """
        Metric = [mean_accuracy, mean_loss]
        :param model:
        :param dataset:
        :param batch_size:
        :return: [mean_accuracy, mean_loss]
        """
        model.eval()
        if batch_size==-1:batch_size=len(dataset)
        dataset = ClientSubset(dataset, range(len(dataset)), 10000)
        
        result = dict() 
        for index in range(len(rates)):
            dataset.local_missing_setup(leads[0], ps=rates[index][0], pm=rates[index][1],
                                        local_missing_leads=local_missing_leads)
            # dataset.save_data_dist(pm=rates[index][1], ps=rates[index][0])
            data_loader = self.get_data_loader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
            
            total_loss = 0.0
            labels = list()
            predicts = list()   
            for batch_id, batch_data in enumerate(data_loader):
                batch_data = self.data_to_device(batch_data)
                labels.extend(batch_data[1].cpu().tolist())
                test_unc, loss, outputs = model(batch_data[0], batch_data[-1], 
                                                leads[0], quantile=quantile, 
                                                visualize=visualize, matrix=matrix,
                                                contrastive_weight=contrastive_weight)
                
                total_loss += loss.item() * len(batch_data[-1])
                predicts.extend(torch.argmax(torch.softmax(outputs, dim=1), dim=1).cpu().tolist())
            labels = np.array(labels)
            predicts = np.array(predicts)
            # print(predicts)
            accuracy = accuracy_score(labels, predicts)
            
            if visualize: 
                stored_features = {}
                for k, v in model.stored_features.items():
                    if len(v) > 0:
                        stored_features[k] = torch.cat(v, dim=0).cpu().numpy()
                np.save('./visualize_notebooks/features.npy', stored_features)
            
            result['loss'+str(index+1)] = total_loss / len(dataset)
            result['acc'+str(index+1)] = accuracy

        return result
    
    @torch.no_grad()
    def full_modal_server_test(self, model, dataset, leads, batch_size=64, num_workers=0):
        """
        Metric = [mean_accuracy, mean_loss]
        :param model:
        :param dataset:
        :param batch_size:
        :return: [mean_accuracy, mean_loss]
        """
        model.eval()
        if batch_size==-1:batch_size=len(dataset)
        data_loader = self.get_data_loader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        total_loss = 0.0
        labels = list()
        predicts = list()
        for batch_id, batch_data in enumerate(data_loader):
            batch_data = self.data_to_device(batch_data)
            labels.extend(batch_data[1].cpu().tolist())
            loss, outputs = model(batch_data[0], batch_data[-1], leads)
            total_loss += loss.item() * len(batch_data[-1])
            predicts.extend(torch.argmax(torch.softmax(outputs, dim=1), dim=1).cpu().tolist())
        labels = np.array(labels)
        predicts = np.array(predicts)
        accuracy = accuracy_score(labels, predicts)
        return {
            'loss': total_loss / len(dataset),
            'acc': accuracy
        }