import torch
import torch.nn as nn
import torch.nn.functional as F
import config

def normalization(width, params):
    return nn.LayerNorm(width) if params.get("layer_norm") else nn.BatchNorm1d(width)


class DNN(nn.Module):
    def __init__(self, input_dim, params=None):
        super(DNN, self).__init__()
        p = params or config.CURVE_MODELS["DNN"]
        activation = nn.ReLU
        self.net = nn.Sequential(
            nn.Linear(input_dim, p["hidden"][0]), normalization(p["hidden"][0], p), activation(), nn.Dropout(p["dropout"]),
            nn.Linear(p["hidden"][0], p["hidden"][1]), normalization(p["hidden"][1], p), activation(), nn.Dropout(p["dropout"]),
            nn.Linear(p["hidden"][1], 2)
        )
    def forward(self, x): return self.net(x)

class CNN1D(nn.Module):
    def __init__(self, input_dim, params=None):
        super(CNN1D, self).__init__()
        p = params or config.CURVE_MODELS["CNN1D"]
        self.conv = nn.Conv1d(1, p["out_channels"], p["kernel_size"], padding=p["kernel_size"]//2)
        self.bn = nn.BatchNorm1d(p["out_channels"])
        self.pool = nn.AdaptiveAvgPool1d(16)
        self.fc = nn.Linear(p["out_channels"] * 16, 2)
        self.drop = nn.Dropout(p["dropout"])
    def forward(self, x):
        x = F.relu(self.bn(self.conv(x.unsqueeze(1))))
        x = self.pool(x).view(x.size(0), -1)
        return self.fc(self.drop(x))

class TabResNet(nn.Module):
    def __init__(self, input_dim, params=None):
        super(TabResNet, self).__init__()
        p = params or config.CURVE_MODELS["TabResNet"]
        self.lin1 = nn.Linear(input_dim, p["hidden_dim"])
        self.res = nn.Sequential(
            nn.Linear(p["hidden_dim"], p["hidden_dim"]), normalization(p["hidden_dim"], p), nn.ReLU(),
            nn.Linear(p["hidden_dim"], p["hidden_dim"]), normalization(p["hidden_dim"], p)
        )
        self.out = nn.Linear(p["hidden_dim"], 2)
        self.drop = nn.Dropout(p["dropout"])
    def forward(self, x):
        x = F.relu(self.lin1(x))
        identity = x
        out = self.res(x)
        return self.out(self.drop(F.relu(out + identity)))
