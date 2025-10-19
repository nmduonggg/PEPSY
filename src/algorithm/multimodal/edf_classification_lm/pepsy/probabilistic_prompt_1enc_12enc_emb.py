from ....fedbase import BasicServer, BasicClient
import utils.system_simulator as ss
from utils import fmodule
import copy
import collections
import utils.fflow as flw
import os
import torch
import numpy as np

from algorithm.multimodal.ptbxl_classification_lm.pepsy._nonparametric_aggregation import *

class Server(BasicServer):
    def __init__(self, option, model, clients, test_data = None):
        super(Server, self).__init__(option, model, clients, test_data)
        self.n_leads = 5
        self.list_testing_leads = [
            list(range(self.n_leads))
        ]
        self.num_outer_loops = option['num_outer_loops']
        self.pm = option['pm']
        self.ps = option['ps']
        self.list_testing_rates = [
            [self.ps, self.pm]
        ]
        self.quantile = option['graph_quantile']
        self.checkpoints_dir = os.path.join('fedtask', option['task'], 'checkpoints', f"{option['ps']}_{option['pm']}_{option['graph_quantile']}")
        os.makedirs(self.checkpoints_dir, exist_ok=True)
        
        self.test_metric = None # update after each iteration
        self.best_metric = 0.0    # acc
        self.visualize=option['visualize']
        if self.visualize:
            print("[WARN] Visualize mode for debugging...")
        self.option = option
        self.correlation_matrix = None
        

    def run(self):
        """
        Start the federated learning symtem where the global model is trained iteratively.
        """
        flw.logger.time_start('Total Time Cost')
        for round in range(1, self.num_rounds+1):
            self.current_round = round
            ss.clock.step()
            # using logger to evaluate the model
            flw.logger.info("--------------Round {}--------------".format(round))
            flw.logger.time_start('Time Cost')
            
            # get current best acc
            if self.test_metric is not None: 
                self.best_metric = max(self.best_metric, self.test_metric['acc1']) 
            
            if flw.logger.check_if_log(round, self.eval_interval) and round > 1:   # initial check before any training starts
                flw.logger.time_start('Eval Time Cost')
                flw.logger.log_once()   # testing phase happen here !
                flw.logger.time_end('Eval Time Cost') 
                
            # check condition for saving best weight
            if self.test_metric is not None:
                if self.test_metric['acc1'] > self.best_metric:
                    self.best_metric = self.test_metric['acc1']
                    print(f'New best metric: {self.best_metric}')
                    self.save_checkpoints() # save current checkpoints
                
            # check if early stopping
            if flw.logger.early_stop(): break
            # federated train
            self.iterate(round)
            # decay learning rate
            self.global_lr_scheduler(round)
            flw.logger.time_end('Time Cost')
        flw.logger.info("--------------Final Evaluation--------------")
        flw.logger.time_start('Eval Time Cost')
        flw.logger.log_once()
        flw.logger.time_end('Eval Time Cost')
        flw.logger.info("=================End==================")
        flw.logger.time_end('Total Time Cost')
        # save results as .json file
        flw.logger.save_output_as_json()
        return
    
    def save_checkpoints(self):
        print("Saving global model checkpoints!")
        outdir = os.path.join(self.checkpoints_dir, 'PEPSY', 'global-model')
        os.makedirs(outdir, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(outdir, f'model.pt'))

    def load_checkpoints(self):
        if os.path.exists(os.path.join(self.checkpoints_dir, 'Original_MTM', 'global-model')):
            print("Loading global model checkpoints!")
            self.model.load_state_dict(torch.load(os.path.join(self.checkpoints_dir, 'global-model', 'model.pt')))

    def iterate(self, round):
        """
        The standard iteration of each federated round that contains three
        necessary procedure in FL: client selection, communication and model aggregation.
        :param
            t: the number of current round
        """
        # sample clients: MD sampling as default
        self.selected_clients = self.sample()
        # training
        conmmunitcation_result = self.communicate(self.selected_clients)
        models = conmmunitcation_result['model']
        modalities_list = conmmunitcation_result['modalities']
        
        nonparametric_agg = round > self.option['num_fedavg_rounds']  # fedavg first round to avoid collapse
        print("Nonparam: ", nonparametric_agg)
        self.model = self.aggregate(models, modalities_list, nonparametric_agg=nonparametric_agg)
        return

    @torch.no_grad()
    def aggregate(self, models: list, modalities_list: list, nonparametric_agg=True):
        print(f"Select {len(self.selected_clients)}/{len(self.clients)} clients: {self.selected_clients}")
        
        n_models = len(models)
        new_model = copy.deepcopy(self.model)
        
        #---------------------------------------# Everything except for prompt
        # feature extractor
        for m in range(self.n_leads):
            p = list()
            chosen_models = list()
            for k, client_id in enumerate(self.selected_clients):
                if m in modalities_list[k]:
                    p.append(self.clients[client_id].datavol)
                    chosen_models.append(models[k])
            if len(p) == 0:
                continue
            new_model.sim_projectors[m] = fmodule._model_sum([
                model.sim_projectors[m] * pk for model, pk in zip(models, p)
            ]) / sum(p)
            new_model.pre_extractors[m] = fmodule._model_sum([
                model.pre_extractors[m] * pk for model, pk in zip(models, p)
            ]) / sum(p)
        # classifier
        p = [self.clients[client_id].datavol for client_id in self.selected_clients]
        new_model.classifier = fmodule._model_sum([
            model.classifier * pk for model, pk in zip(models, p)
        ]) / sum(p)
        new_model.feature_extractors[0] = fmodule._model_sum([
            model.feature_extractors[0] * pk for model, pk in zip(models, p)
        ]) / sum(p)
        new_model.global_fuser = fmodule._model_sum([
            model.global_fuser * pk for model, pk in zip(models, p)
        ]) / sum(p)
        new_model.embeddings = fmodule._model_sum([
            model.embeddings * pk for model, pk in zip(models, p)
        ]) / sum(p)
        new_model.pool.features_proj = fmodule._model_sum([
            model.pool.features_proj * pk for model, pk in zip(models, p)
        ]) / sum(p)
        
        if not nonparametric_agg:
            new_model.pool = fmodule._model_sum([
                model.pool * pk for model, pk in zip(models, p)
            ]) / sum(p)
            new_model.reset_trained_prompts_checklist()
            
            return new_model
        
        #----------------------------------# prompt aggregation
        temp = list()
        # Prompt aggregation
        union_prompts_checklist = torch.zeros(new_model.pool.prompt.shape[0],dtype=torch.int)   # len = pool size
        nonzero_index = torch.nonzero(new_model.trained_prompts_checklist).flatten()
        union_prompts_checklist[nonzero_index] = 1
        # import pdb; pdb.set_trace()
        for client_idx in range(n_models):  # track the total training times of each prompt after a communication round
            # import pdb; pdb.set_trace()
            nonzero_index = torch.nonzero(models[client_idx].trained_prompts_checklist).flatten()
            # print(client_idx, union_prompts_checklist, nonzero_index)
            union_prompts_checklist[nonzero_index] = 1
            
        for client_idx in range(n_models):  # take all prompts from current clients which are trained
            # import pdb; pdb.set_trace()
            # temp.append(copy.deepcopy(models[client_idx].pool.prompt[torch.nonzero(union_prompts_checklist).flatten()]))
            temp.append(models[client_idx].pool.prompt[torch.nonzero(union_prompts_checklist).flatten()].clone())
        
        
        temp = torch.stack(temp, dim=0) # temp is n_clients x prompt_length x 768: 20, 5, 768
        
        agg = NonparametricAgg(128, n_hidden=64).to(temp.device)
        # import pdb; pdb.set_trace()
        temp = agg(temp, outer_loop=self.num_outer_loops)
        # print("Passed one")
        #print(temp.shape)
        del agg
        with torch.no_grad():
            new_model.pool.prompt = nn.Parameter(temp, requires_grad=True)
            for k in range(n_models):
                self.clients[self.selected_clients[k]].local_model.pool.prompt = nn.Parameter(temp, requires_grad=True)
        print(temp.shape[0])
        
        new_model.reset_trained_prompts_checklist()
        for k in range(n_models):
            self.clients[self.selected_clients[k]].local_model.reset_trained_prompts_checklist()
        return new_model
    
    def test(self, model=None):
        """
        Evaluate the model on the test dataset owned by the server.
        :param
            model: the model need to be evaluated
        :return:
            metrics: specified by the task during running time (e.g. metric = [mean_accuracy, mean_loss] when the task is classification)
        """
        # return dict()
        if model is None: model=self.model
        if self.test_data:
            return self.calculator.lm_server_test(
                model=model,
                dataset=self.test_data,
                batch_size=self.option['test_batch_size'],
                leads=self.list_testing_leads,
                rates=self.list_testing_rates,
                ps=self.ps,
                pm=self.pm,
                quantile=self.quantile,
                visualize=self.visualize,
                contrastive_weight=self.option['contrastive_weight']
            )
        else:
            return None

    def test_on_clients(self, dataflag='train'):
        """
        Validate accuracies and losses on clients' local datasets
        :param
            dataflag: choose train data or valid data to evaluate
        :return
            metrics: a dict contains the lists of each metric_value of the clients
        """
        all_metrics = collections.defaultdict(list)
        for client_id in self.selected_clients:
            c = self.clients[client_id]
            client_metrics = c.test(self.model, dataflag)
            if client_metrics is None: continue
            for met_name, met_val in client_metrics.items():
                all_metrics[met_name].append(met_val)
        return all_metrics


class Client(BasicClient):
    def __init__(self, option, modalities, name='', train_data=None, valid_data=None):
        super(Client, self).__init__(option, name, train_data, valid_data)
        self.n_leads = 5
        self.pm = option['pm']
        self.ps = option['ps']
        self.quantile = option['graph_quantile']
        self.train_data = train_data
        self.train_data.local_missing_setup(modalities, self.ps, self.pm)   # local missing setting -  store the indices of missing as -1
        self.valid_data.local_missing_setup(modalities, self.ps, self.pm)
        self.fedmsplit_prox_lambda = option['fedmsplit_prox_lambda']
        self.modalities = modalities
        self.local_model = None
        self.top_k = option['top_k']
        
        self.correlation_matrix = None
        self.contrastive_weight = option['contrastive_weight']
        
        # self.train_data.save_data_dist(pm=self.pm, ps=self.ps, fn=f'client_{self.name}_{self.pm}_{self.ps}.png')

    def pack(self, model):
        """
        Packing the package to be send to the server. The operations of compression
        of encryption of the package should be done here.
        :param
            model: the locally trained model
        :return
            package: a dict that contains the necessary information for the server
        """
        return {
            "model" : model,
            "modalities": self.modalities
        }

    def reply(self, svr_pkg):
        """
        Reply to server with the transmitted package.
        The whole local procedure should be planned here.
        The standard form consists of three procedure:
        unpacking the server_package to obtain the global model,
        training the global model, and finally packing the updated
        model into client_package.
        :param
            svr_pkg: the package received from the server
        :return:
            client_pkg: the package to be send to the server
        """
        model = self.unpack(svr_pkg)
        # if self.local_model is None:
        #     self.local_model = copy.deepcopy(model)
        self.local_model = copy.deepcopy(model)
        self.train(self.local_model)
        cpkg = self.pack(self.local_model)
        return cpkg

    @ss.with_completeness
    @fmodule.with_multi_gpus
    def train(self, model):
        """
        Standard local training procedure. Train the transmitted model with local training dataset.
        :param
            model: the global model
        :return
        """
        model.train()
        optimizer = self.calculator.get_optimizer(
            model=model,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            momentum=self.momentum
        )
        for iter in range(self.num_steps):
            # get a batch of data
            batch_data = self.get_batch_data()
            if batch_data[-1].shape[0] == 1:
                continue
            model.zero_grad()
            # calculate the loss of the model on batched dataset through task-specified calculator
            loss_leads, loss, outputs = self.calculator.train_one_step(
                model=model,
                data=batch_data,
                leads=self.modalities,
                quantile=self.quantile,
                matrix=self.correlation_matrix,
                contrastive_weight=self.contrastive_weight,
                top_k=self.top_k
            )['loss']
            loss.backward()
            
            # torch.nn.utils.clip_grad_norm(model.parameters(), 100)
            
            optimizer.step()
        return

    @fmodule.with_multi_gpus
    def test(self, model, dataflag='train'):
        """
        Evaluate the model with local data (e.g. training data or validating data).
        :param
            model:
            dataflag: choose the dataset to be evaluated on
        :return:
            metric: specified by the task during running time (e.g. metric = [mean_accuracy, mean_loss] when the task is classification)
        """
        
        if dataflag == "train":
            dataset = self.train_data
        elif dataflag == "valid" and len(self.valid_data) > 0:
            dataset = self.valid_data
        else:
            return
        return self.calculator.test(
            model=model,
            dataset=dataset,
            leads=self.modalities,
            quantile=self.quantile,
            contrastive_weight=self.contrastive_weight
        )