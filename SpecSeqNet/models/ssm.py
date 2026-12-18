
import torch
import torch.nn as nn
import torch.nn.functional as F


def parallel_scan(u, dt, log_decay, b_gate, c_gate, skip, chunk=64):
   
    batch, length, dim = u.shape
    decay = torch.exp(-dt * torch.exp(log_decay))     # (B, L, D)，随时间衰减
    drive = (dt * b_gate.unsqueeze(-1)) * u           # (B, L, D)

    n_chunk = (length + chunk - 1) // chunk
    pad = n_chunk * chunk - length
    if pad:
        decay = F.pad(decay, (0, 0, 0, pad), value=1.0)
        drive = F.pad(drive, (0, 0, 0, pad), value=0.0)
    decay = decay.view(batch, n_chunk, chunk, dim)
    drive = drive.view(batch, n_chunk, chunk, dim)

    state = u.new_zeros(batch, dim)
    outputs = []
    for i in range(n_chunk):
        local_decay = torch.cumprod(decay[:, i], dim=1)
        local_drive = torch.cumsum(drive[:, i] / local_decay.clamp_min(1e-8), dim=1)
        local_state = local_decay * (state.unsqueeze(1) + local_drive)
        state = local_state[:, -1]
        outputs.append(local_state)

    y = torch.cat(outputs, dim=1)[:, :length]
    return y * c_gate.unsqueeze(-1) + skip * u


class SelectiveSSM(nn.Module):
 

    def __init__(self, dim, chunk=64):
        super().__init__()
        self.chunk = chunk
        self.in_proj = nn.Linear(dim, 2 * dim)
        self.conv = nn.Conv1d(dim, dim, 3, padding=1, groups=dim)
        self.param_proj = nn.Linear(dim, 2)
        self.out_gate = nn.Linear(dim, 1)
        self.dt_proj = nn.Linear(dim, dim)
        self.log_decay = nn.Parameter(torch.log(torch.rand(dim) * 8.0 + 1.0))
        self.skip = nn.Parameter(torch.ones(dim))
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x):

        with torch.autocast("cuda", enabled=False):
            out = self._forward(x.float())
        return out.to(x.dtype)

    def _forward(self, x):
        batch, length, dim = x.shape
        xz = self.in_proj(x)
        signal, gate = xz.chunk(2, dim=-1)
        signal = F.silu(self.conv(signal.transpose(1, 2)).transpose(1, 2))

        params = self.param_proj(signal)
        step = F.softplus(self.dt_proj(signal) + params[..., :1]).clamp(1e-4, 0.05)
        b_gate = torch.sigmoid(params[..., 1])
        c_gate = torch.sigmoid(self.out_gate(signal)[..., 0])

        y = parallel_scan(signal, step, self.log_decay, b_gate, c_gate,
                          self.skip, self.chunk)
        return self.out_proj(y * F.silu(gate))


class BidirectionalSSM(nn.Module):


    def __init__(self, channels, inner_dim=128, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.proj_in = nn.Linear(channels, inner_dim)
        self.ssm = SelectiveSSM(inner_dim)
        self.proj_out = nn.Linear(inner_dim, channels)
        self.context = nn.Sequential(
            nn.Linear(channels, channels // 4),
            nn.GELU(),
            nn.Linear(channels // 4, channels),
            nn.Sigmoid(),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            h = self.norm(x.float().transpose(1, 2))
            z = self.proj_in(h)
            forward = self.ssm(z)
            backward = torch.flip(self.ssm(torch.flip(z, dims=[1])), dims=[1])
            y = self.proj_out(forward + backward)
            y = y * self.context(h.mean(dim=1)).unsqueeze(1)
        return x + self.dropout(y).to(x.dtype).transpose(1, 2)