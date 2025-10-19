from typing import Any
import torch
from torch import nn
import torch.nn.functional as F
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
        # import pdb; pdb.set_trace()
        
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
    
class Classifier(FModule):
    def __init__(self):
        super(Classifier, self).__init__()
        self.n_leads = 5
        self.ln1 = nn.Linear(128*self.n_leads, 128, True)
        self.ln2 = nn.Linear(128, 5, True)
    
    def forward(self, x):
        return self.ln2(F.relu(self.ln1(x)))
    
class Model(FModule):
    def __init__(self):
        super(Model, self).__init__()
        self.n_leads = 5
        self.feature_extractors = nn.ModuleList()
        for i in range(self.n_leads):
            self.feature_extractors.append(Inception1DBase(input_channels=1))
        self.classifier = Classifier()
        self.criterion = nn.CrossEntropyLoss(
            weight = torch.tensor([1.0, 1.0, 0.5, 1.5, 1.0])
        )
        self.stored_features = {
            'final_feature': [],
            'before_fuse': [],
            'after_rebuild': [],
            'after_fuse': [],
            'label': [],
            'missing_mask': [],
            'alpha_old': []
        }

    def forward(self, x, y, leads, quantile=0.75, visualize=False, matrix=None, contrastive_weight=None): # x: B x 12 x C
        batch_size = y.shape[0]
        # print(batch_size)
        
        missing_mask_total = list()
        total_lead_ind = range(self.n_leads)
                
        # read missing mask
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
        missing_mask_total = torch.cat(missing_mask_total, dim=1)   # BxM
        if visualize:
            self.stored_features['missing_mask'].append(missing_mask_total.cpu().detach())
        
        features = torch.zeros(size=(batch_size, self.n_leads, 128), dtype=torch.float32, device=y.device)
        
        for lead in leads:
            feature = self.feature_extractors[lead](x[:, lead, :].view(batch_size, 1, -1))
            features[:, lead: (lead+1), :] = feature.unsqueeze(1)
            
        if visualize:
            self.stored_features['final_feature'].append(features.detach().cpu())
        outputs = self.classifier(features.reshape(batch_size, -1))
        # import pdb; pdb.set_trace()
        
        loss = self.criterion(outputs, y.type(torch.int64))
        loss_leads = 0
        # return loss_leads, loss, outputs
        return loss_leads, loss, outputs

if __name__ == '__main__':
    model = Model()
    import pdb; pdb.set_trace()