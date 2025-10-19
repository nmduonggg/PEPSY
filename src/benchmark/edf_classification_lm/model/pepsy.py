from typing import Any
import torch
import os
from torch import nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import random

import math
from functools import reduce
from operator import mul
from torch.nn.modules.utils import _pair
from utils.fmodule import FModule

class InceptionBlock1D(FModule):
    def __init__(self, input_channels):
        super(InceptionBlock1D, self).__init__()
        self.input_channels = input_channels
        self.bottleneck = nn.Conv1d(self.input_channels, 32, kernel_size=1, stride=1, bias=False)
        self.convs_conv1 = nn.Conv1d(32, 32, kernel_size=39, stride=1, padding=19, bias=False)
        self.convs_conv2 = nn.Conv1d(32, 32, kernel_size=19, stride=1, padding=9, bias=False)
        self.convs_conv3 = nn.Conv1d(32, 32, kernel_size=9, stride=1, padding=4, bias=False)
        self.convbottle_maxpool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1, dilation=1, ceil_mode=False)
        self.convbottle_conv = nn.Conv1d(self.input_channels, 32, kernel_size=1, stride=1, bias=False)
        self.bnrelu_bn = nn.BatchNorm1d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.bnrelu_relu = nn.ReLU()
    def forward(self, x):
        bottled = self.bottleneck(x)
        y = torch.cat([
            self.convs_conv1(bottled),
            self.convs_conv2(bottled),
            self.convs_conv3(bottled),
            self.convbottle_conv(self.convbottle_maxpool(x))
        ], dim=1)
        out = self.bnrelu_relu(self.bnrelu_bn(y))
        return out

class Shortcut1D(FModule):
    def __init__(self, input_channels):
        super(Shortcut1D, self).__init__()
        self.input_channels = input_channels
        self.act_fn = nn.ReLU(inplace=True)
        self.conv = nn.Conv1d(self.input_channels, 128, kernel_size=1, stride=1, bias=False)
        self.bn = nn.BatchNorm1d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
    def forward(self, inp, out):
        return self.act_fn(out + self.bn(self.conv(inp)))
        
class Inception1DBase(FModule):
    def __init__(self, input_channels=1):
        super(Inception1DBase, self).__init__()
        self.input_channels = input_channels
        # inception backbone
        self.inceptionbackbone_1 = InceptionBlock1D(input_channels=self.input_channels)
        self.inceptionbackbone_2 = InceptionBlock1D(input_channels=128)
        self.inceptionbackbone_3 = InceptionBlock1D(input_channels=128)
        self.inceptionbackbone_4 = InceptionBlock1D(input_channels=128)
        self.inceptionbackbone_5 = InceptionBlock1D(input_channels=128)
        self.inceptionbackbone_6 = InceptionBlock1D(input_channels=128)
        # shortcut
        self.shortcut_1 = Shortcut1D(input_channels=self.input_channels)
        self.shortcut_2 = Shortcut1D(input_channels=128)
        # pooling
        self.ap = nn.AdaptiveAvgPool1d(output_size=1)
        self.mp = nn.AdaptiveMaxPool1d(output_size=1)
        # flatten
        self.flatten = nn.Flatten()
        self.bn_1 = nn.BatchNorm1d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.dropout_1 = nn.Dropout(p=0.25, inplace=False)
        self.ln_1 = nn.Linear(256, 128, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.bn_2 = nn.BatchNorm1d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.dropout_2 = nn.Dropout(p=0.5, inplace=False)
        # self.ln_2 = nn.Linear(128, 71, bias=True)
    def forward(self, x):
        # inception backbone
        input_res = x
        x = self.inceptionbackbone_1(x)
        x = self.inceptionbackbone_2(x)
        x = self.inceptionbackbone_3(x)
        x = self.shortcut_1(input_res, x)
        input_res = x.clone()
        x = self.inceptionbackbone_4(x)
        x = self.inceptionbackbone_5(x)
        x = self.inceptionbackbone_6(x)
        x = self.shortcut_2(input_res, x)
        # input_res = x.clone()
        # head
        x = torch.cat([self.mp(x), self.ap(x)], dim=1)
        x = self.flatten(x)
        x = self.bn_1(x)
        x = self.dropout_1(x)
        x = self.ln_1(x)
        x = self.relu(x)
        x = self.bn_2(x)
        x = self.dropout_2(x)
        return x
        
class ContrastiveWeight(nn.Module):

    def __init__(self):
        super(ContrastiveWeight, self).__init__()
        self.temperature = 0.2

        self.bce = torch.nn.BCELoss()
        self.softmax = torch.nn.Softmax(dim=-1)
        self.log_softmax = torch.nn.LogSoftmax(dim=-1)
        self.kl = torch.nn.KLDivLoss(reduction='batchmean')
        self.num_leads = 5

    def get_positive_and_negative_mask(self, similarity_matrix, cur_batch_size, batch_emb_mask=None):
        # batch_emb_mask = missing_mask -> 1- to get having mask 
        diag = np.eye(cur_batch_size)
        mask = torch.from_numpy(diag)
        mask = mask.type(torch.bool)

        oral_batch_size = cur_batch_size // self.num_leads

        positives_mask = np.zeros(similarity_matrix.size())
        for i in range(self.num_leads):
            ll = np.eye(cur_batch_size, cur_batch_size, k=oral_batch_size * i)
            lr = np.eye(cur_batch_size, cur_batch_size, k=-oral_batch_size * i)
            positives_mask += ll
            positives_mask += lr
            

        positives_mask = torch.from_numpy(positives_mask).to(similarity_matrix.device)
        if batch_emb_mask is not None:
            batch_emb_mask = 1 - batch_emb_mask
            positives_mask = (positives_mask * batch_emb_mask)*(batch_emb_mask.T)
        positives_mask[mask] = 0

        negatives_mask = 1 - positives_mask
        negatives_mask[mask] = 0

        return positives_mask.type(torch.bool), negatives_mask.type(torch.bool)

    def forward(self, batch_emb_om, batch_emb_mask=None):
        cur_batch_shape = batch_emb_om.shape

        # get similarity matrix among mask samples
        norm_emb = F.normalize(batch_emb_om, dim=1)
        similarity_matrix = torch.matmul(norm_emb, norm_emb.transpose(0, 1))

        # get positives and negatives similarity
        positives_mask, negatives_mask = self.get_positive_and_negative_mask(similarity_matrix, cur_batch_shape[0], batch_emb_mask)

        positives = similarity_matrix[positives_mask].view(cur_batch_shape[0], -1)
        negatives = similarity_matrix[negatives_mask].view(cur_batch_shape[0], -1)

        # generate predict and target probability distributions matrix
        logits = torch.cat((positives, negatives), dim=-1)
        y_true = torch.cat(
            (torch.ones(cur_batch_shape[0], positives.shape[-1]), torch.zeros(cur_batch_shape[0], negatives.shape[-1])),
            dim=-1).to(batch_emb_om.device).float()

        # multiple positives - KL divergence
        predict = self.log_softmax(logits / self.temperature)
        loss = self.kl(predict, y_true)

        return loss, similarity_matrix, logits, positives_mask
    
class AggregationRebuild(nn.Module):

    def __init__(self):
        super(AggregationRebuild, self).__init__()
        self.temperature = 0.2
        self.softmax = torch.nn.Softmax(dim=-1)
        self.mse = torch.nn.MSELoss()

    def forward(self, similarity_matrix, batch_emb_om):
        cur_batch_shape = batch_emb_om.shape

        # get the weight among (oral, oral's masks, others, others' masks)
        similarity_matrix /= self.temperature

        similarity_matrix = similarity_matrix - torch.eye(cur_batch_shape[0]).to(
            similarity_matrix.device).float() * 1e12
        rebuild_weight_matrix = self.softmax(similarity_matrix) # (BxM)x(BxM)

        batch_emb_om = batch_emb_om.reshape(cur_batch_shape[0], -1) # (BxM)xD

        # generate the rebuilt batch embedding (oral, others, oral's masks, others' masks)
        rebuild_batch_emb = torch.matmul(rebuild_weight_matrix, batch_emb_om)

        # get oral' rebuilt batch embedding
        rebuild_oral_batch_emb = rebuild_batch_emb.reshape(cur_batch_shape[0], cur_batch_shape[1], -1)

        return rebuild_weight_matrix, rebuild_oral_batch_emb

class SimilarityProjector(FModule):
    def __init__(self):
        super(SimilarityProjector, self).__init__()
        self.ln = nn.Sequential(
            nn.Linear(128*3, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )
    
    def forward(self, x):
        return self.ln(x)
    
class ModalityEncoder(FModule):
    def __init__(self, input_channels=1):
        super(ModalityEncoder, self).__init__()
        self.input_channels = input_channels
        self.bottleneck = nn.Conv1d(self.input_channels, 32, kernel_size=1, stride=1, bias=False)
        self.convs_conv1 = nn.Conv1d(32, 32, kernel_size=39, stride=1, padding=19, bias=False)
        self.convs_conv2 = nn.Conv1d(32, 32, kernel_size=39, stride=1, padding=19, bias=False)
        self.finalizer = nn.Sequential(
            nn.Conv1d(32, 16, kernel_size=39, stride=1, padding=19, bias=False), 
            nn.ReLU(), 
            nn.Conv1d(16, 1, kernel_size=39, stride=1, padding=19, bias=True)
        )
    def forward(self, x):
        shortcut = x.clone()
        x = self.bottleneck(x)
        x = F.relu(self.convs_conv1(x))
        x = F.relu(self.convs_conv2(x))
        
        out = self.finalizer(x) + shortcut
        
        return out

class GlobalFuser(FModule):
    def __init__(self):
        super(GlobalFuser, self).__init__()
        self.masking = nn.Sequential(
            nn.Conv2d(2, 32, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(32, 8, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(8, 1, 3, 1, 1))
        # self.finalizer = nn.Conv1d(1, 1, 1, 1, 0)
    
    def forward(self, old, new):
        old = old.unsqueeze(1)
        new = new.unsqueeze(1)
        all_feat = torch.cat([old, new], dim=1)
        mask = torch.sigmoid(self.masking(all_feat))
        all_feat = old * mask + new * (1-mask)
        # all_feat = self.finalizer(all_feat)
        return all_feat.squeeze(1), mask.squeeze(1)
    
class Classifier(FModule):
    def __init__(self):
        super(Classifier, self).__init__()
        self.n_leads = 5
        self.ln1 = nn.Linear(128*self.n_leads*3, 128, True) # x3 due to 3 different features (including prompt)
        self.ln2 = nn.Linear(128, 5, True)
    
    def forward(self, x):       #()
        return self.ln2(F.relu(self.ln1(x)))
    
def init_weights(module):
    if isinstance(module, (nn.Linear, nn.Embedding)):
        module.weight.data.normal_(mean=0.0, std=0.02)
    elif isinstance(module, nn.LayerNorm):
        module.bias.data.zero_()
        module.weight.data.fill_(1.0)
    if isinstance(module, nn.Linear) and module.bias is not None:
        module.bias.data.zero_()
        
class FLinear(FModule):
    def __init__(self, emb_dim=128):
        super().__init__()
        self.ln = nn.Linear(emb_dim*2, emb_dim, bias=False)
        self.weight = self.ln.weight
    def forward(self, x):
        return self.ln(x)

class Pool(FModule):
    def __init__(self, patch_size=16, embed_dim=128, pool_size=10, top_k=3, dropout_value=0.0):
        super(Pool, self).__init__()
        patch_size_pair = _pair((patch_size, patch_size))
        self.top_k = top_k
        self.pool_size = pool_size
        self.prompt = nn.Parameter(torch.zeros(pool_size, embed_dim))
        self.features_proj = FLinear()
        self.features_dropout = nn.Dropout(dropout_value)

        # Prompt initialization (uniform distribution)
        # val = math.sqrt(6. / float(3 * reduce(mul, patch_size_pair, 1) + embed_dim))
        val = math.sqrt(6. / float(2 * embed_dim))
        nn.init.uniform_(self.prompt.data, -val, val)
        nn.init.uniform_(self.features_proj.weight, -1, 1)

    def l2_normalize(self, x, dim=None, epsilon=1e-12):
        square_sum = torch.sum(x ** 2, dim=dim, keepdim=True)
        x_inv_norm = torch.rsqrt(torch.maximum(square_sum, torch.tensor(epsilon, device=x.device)))
        return x * x_inv_norm

    def forward(self, x_embed, cls_features=None):
        current_pool_size = self.prompt.shape[0]
        
        # if cls_features is None:
        #     x_embed_mean = torch.max(x_embed, dim=1)[0] 
        # else:
        #     x_embed_mean = cls_features
        
        x_embed_mean = x_embed
        
        prompt_norm = self.l2_normalize(self.prompt, dim=1) # Pool_size, C
        x_embed_mean = self.features_proj(self.features_dropout(x_embed_mean))      # B, 768
        x_embed_norm = self.l2_normalize(x_embed_mean, dim=1) # B, C=768   
         
        similarity = torch.matmul(x_embed_norm, prompt_norm.t()) # B, Pool_size
        _, idx = torch.topk(similarity, k=self.top_k, dim=1) # B, top_k
        # if self.batchwise_prompt:
        prompt_id, id_counts = torch.unique(idx, return_counts=True, sorted=True)       
        # prompt_id: [ 1,  2,  4,  7,  8,  9, 12, 13, 14, 15, 18, 19, 20, 21, 22, 23, 24]
        # id_counts: [284,   1, 511,  44,   4,   1, 511,   2, 170, 511,  14, 240,   4,   5, 168,  81,   9]
        # import pdb; pdb.set_trace()
        # print("current pool size", current_pool_size)
        # if current_pool_size > 10:
        #     import pdb; pdb.set_trace()
        if prompt_id.shape[0] < current_pool_size:
            prompt_id = torch.cat([prompt_id, torch.full((current_pool_size - prompt_id.shape[0],), torch.min(idx.flatten()), device=prompt_id.device)])    # current_pool_size=27  
            # [ 1,  2,  4,  7,  8,  9, 12, 13, 14, 15, 18, 19, 20, 21, 22, 23, 24,  1, 1,  1,  1,  1,  1,  1,  1,  1,  1]
            id_counts = torch.cat([id_counts, torch.full((current_pool_size - id_counts.shape[0],), 0, device=id_counts.device)])                           # current_pool_size=27  
            # [284,   1, 511,  44,   4,   1, 511,   2, 170, 511,  14, 240,   4,   5, 168,  81,   9,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0]
        _, major_idx = torch.topk(id_counts, k=self.top_k) # top_k most  frequently exists in id_counts      
        # [511, 511, 511, 284, 240], [ 9,  6,  2,  0, 11]
        major_prompt_id = prompt_id[major_idx] # top_k      
        # [15, 12,  4,  1, 19]
        # print("major_prompt_id", major_prompt_id)
        # expand to batch
        # import pdb; pdb.set_trace()
        idx = major_prompt_id.expand(x_embed.shape[0], -1) # B, top_k
        self.top_k_idx = idx[0]
        # print("idx", idx.shape, self.top_k_idx)
        # idx torch.Size([512, 5]) tensor([15, 12,  4,  1, 19], device='cuda:0')
        
        batched_prompt = self.prompt[idx] # B, top_k, C
        batched_key_norm = prompt_norm[idx]
        
        x_embed_norm = x_embed_norm.unsqueeze(1) # B, 1, C
        sim = batched_key_norm * x_embed_norm # B, top_k, C
        reduce_sim = torch.sum(sim) / x_embed.shape[0]
        
        return reduce_sim, batched_prompt
    
class SpecificEmbedding(FModule):
    def __init__(self):
        super(SpecificEmbedding, self).__init__()
        self.hidden_dim = 128
        self.n_leads = 5
        self.imputation = nn.Parameter(torch.randn(1, self.n_leads, self.hidden_dim)*0.01)
    
    def forward(self, x):
        return self.imputation
    
class Model(FModule):
    def __init__(self):
        super(Model, self).__init__()
        self.n_leads = 5
        self.hidden_dim = 128
        self.feature_extractors = nn.ModuleList(
            [Inception1DBase(input_channels=1)]
        )
        # self.relation_embedders = nn.ModuleList()
        self.sim_projectors = nn.ModuleList()
        self.pre_extractors = nn.ModuleList() 
        for i in range(self.n_leads):
            self.sim_projectors.append(SimilarityProjector())
            self.pre_extractors.append(ModalityEncoder(input_channels=1))
        
        self.embeddings = SpecificEmbedding()
        self.pool = Pool()    
        
        self.classifier = Classifier()
        self.criterion = nn.CrossEntropyLoss(
            weight = torch.tensor([1.0, 1.0, 0.5, 1.5, 1.0])
        )
        
        self.contrastive_weight = ContrastiveWeight() 
        self.rebuilder = AggregationRebuild()
        self.global_fuser = GlobalFuser()
        # self.graph_conv = FinalGCN()

        self.trained_prompts_checklist = torch.zeros(self.pool.prompt.shape[0], dtype=torch.float32)
        
        self.stored_features = {
            'final_feature': [],
            'before_fuse': [],
            'after_rebuild': [],
            'after_fuse': [],
            'label': [],
            'missing_mask': [],
            'alpha_old': []
        }
        
    def checking_trained_prompt(self):
        # import pdb; pdb.set_trace()
        if self.pool.top_k_idx.device != self.trained_prompts_checklist.device:
            self.trained_prompts_checklist = self.trained_prompts_checklist.to(self.pool.top_k_idx.device)
        self.trained_prompts_checklist[self.pool.top_k_idx] += 1.0
        # print("Done check train prompts")
        
    def reset_trained_prompts_checklist(self):
        self.trained_prompts_checklist = torch.zeros(self.pool.prompt.shape[0], dtype=torch.torch.float32)
        
        
    def forward(self, x, y, leads, quantile=0.75, visualize=False, matrix=None, contrastive_weight=0.1, examine_emb=False): # x: B x 12 x C
        batch_size = y.shape[0]
        features = torch.zeros(size=(batch_size, self.n_leads, self.hidden_dim), dtype=torch.float32, device=y.device)
        # sim_features_inter = torch.zeros(size=(batch_size*12, self.hidden_dim), dtype=torch.float32, device=y.device)
        sim_features_intra = torch.zeros(size=(batch_size, self.n_leads, self.hidden_dim), dtype=torch.float32, device=y.device)    # +1 for embedding
        ori_features_intra = torch.zeros(size=(batch_size, self.n_leads, self.hidden_dim), dtype=torch.float32, device=y.device)
        
        total_lead_ind = [*range(self.n_leads)]
        
        missing_mask_total = list()
        
        ##---------------- start
                
        for lead in total_lead_ind:    
            
            # filter indices of missing modality
            pseudo_x = x[..., lead, 0].clone()
            
            pseudo_id = pseudo_x == -1
            missing_indices = pseudo_id.nonzero()   # Nx[id1,idx] -> Nx2: N is num of missing points
            missing_mask = torch.zeros([batch_size])
            for pair in missing_indices:
                missing_mask[pair] = 1
                
            missing_mask = missing_mask.reshape(-1, 1).to(y.device)
            missing_mask_total.append(missing_mask)
            
            # pre-extract
            feature = self.pre_extractors[lead](x[:, lead, :].view(batch_size, 1, -1))  # Bx1xC
            feature = feature * (1-missing_mask.reshape(-1, 1, 1))
            feature = self.feature_extractors[0](feature)   # after shared encoder
            
            # reduce_sim, batched_prompts = self.pool(feature, cls_features=None)    # features: BxMxH
            # feature = feature + torch.mean(batched_prompts, dim=1)  # Bx128
            feature = feature * (1 - missing_mask)  
            
            features[:,lead:(lead+1), :] = feature.unsqueeze(1) # Bx1xH
        
        if examine_emb:
            features = features.clone().detach().requires_grad_()
        
        missing_mask_total = torch.cat(missing_mask_total, dim=1).unsqueeze(-1).to(x.device)   # BxM -> BxMx1
        if visualize:
            self.stored_features['missing_mask'].append(missing_mask_total.cpu().detach())
        ##------------------concat specific embeddings and global prompts here
        # print(torch.sum(1-missing_mask_total, dim=1))
        mean_shared = torch.sum(features, dim=1, keepdim=True) / torch.sum(1-missing_mask_total, dim=1, keepdim=True) # Bx1xH
        features = features * (1-missing_mask_total) + mean_shared * (missing_mask_total)

        
        ori_features_intra = features.permute(1,0,2).reshape(-1, self.hidden_dim)
        
        #-- specific embeddings
        specific_emb = self.embeddings(x)   # pseudo-forward to get embeddings
        specific_emb = specific_emb * torch.ones_like(features).to(x.device)
        features = torch.cat([specific_emb, features], dim=-1)  # BxMx2H
        
        #-- global prompts
        global_prompts = []
        reduced_sims = 0.
        for lead in total_lead_ind:
            query = features[:, lead:(lead+1), :]   # Bx1X2H
            reduce_sim, batched_prompts = self.pool(query.squeeze(1), cls_features=None)
            
            reduced_sims += reduce_sim
            global_prompts.append(
                torch.mean(batched_prompts, dim=1, keepdim=True))  # BxKxH
        global_prompts = torch.cat(global_prompts, dim=1)   # BxMxH
        features = torch.cat([features, global_prompts], dim=-1)  # BxMx3H
        reduced_sims = reduced_sims / self.n_leads
        
        for lead in total_lead_ind:
            dense_feature = self.sim_projectors[lead](features[:, lead:(lead+1), :])
            sim_features_intra[:, lead: (lead+1), :] = dense_feature
        sim_features_intra = sim_features_intra.permute(1,0,2).reshape(-1, self.hidden_dim)  # BxMxD
        
        #-------------------modality shared contrastive loss
        intra_loss, intra_similarity_matrix, _, _ = self.contrastive_weight(sim_features_intra)
        ori_intra_loss, ori_intra_similarity_matrx, _, _ = self.contrastive_weight(ori_features_intra)
        # contrastive_loss = (intra_loss + ori_intra_loss) * 0.5
        contrastive_loss = (intra_loss * 1.0 + ori_intra_loss * 0.5)
        
        ##------------------reaggregation model to ensure consistencies
        
        _, rebuilt_features = self.rebuilder(intra_similarity_matrix[:batch_size*self.n_leads, :batch_size*self.n_leads],     # skip last 12 embeddings
                                             features.reshape(-1, self.hidden_dim*3))
        
        if visualize:
            self.stored_features['before_fuse'].append(features.cpu().detach())
            self.stored_features['after_rebuild'].append(rebuilt_features.cpu().detach().reshape(batch_size, -1, self.hidden_dim))
        
        rebuilt_features, alpha_old = self.global_fuser(
            features.reshape(batch_size, -1, self.hidden_dim), 
            rebuilt_features.reshape(batch_size, -1, self.hidden_dim))  # BxMxD
        
        if visualize:
            self.stored_features['after_fuse'].append(rebuilt_features.cpu().detach())
            self.stored_features['alpha_old'].append(alpha_old.cpu().detach())
        
        if visualize:   # store feature to visualize later
            self.stored_features['final_feature'].append(rebuilt_features.detach().cpu().reshape(batch_size, -1))
            self.stored_features['label'].append(y.detach().cpu())
        
        
        ##------------- classifier head
        outputs = self.classifier(rebuilt_features.reshape(batch_size, -1))
        loss = self.criterion(outputs, y.type(torch.int64))
        
        loss = loss + contrastive_weight*contrastive_loss + 0.1*reduced_sims

        loss_leads = 0
        
        self.checking_trained_prompt()
        
        return features, loss, outputs
    
    

if __name__ == '__main__':
    model = Model()
    import pdb; pdb.set_trace()