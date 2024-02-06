import torch
from torch import nn
import torch.nn.functional as F


# https://github.com/DilshanSenarath/BehaveFormer/blob/319bba27196f18c089841491dc4bf57a1fe90453/experiments/keystroke/AaltoDB/model.py#L4
class GaussianPositionalEncoding(nn.Module):
    def __init__(self, k, d_model, seq_len):
        """
        Use Gaussian distribution to generate positional encoding
        :param k: number of Gaussian distributions
        :param d_model: dimension of the model
        :param seq_len: length of the sequence
        """
        super().__init__()

        self.embedding = nn.Parameter(torch.zeros([k, d_model], dtype=torch.float), requires_grad=True).to("cuda")
        nn.init.xavier_uniform_(self.embedding, gain=1)
        self.positions = torch.tensor([i for i in range(seq_len)], requires_grad=False).unsqueeze(1).repeat(1, k).to("cuda")
        s = 0.0
        interval = seq_len / k
        mu = []
        for _ in range(k):
            mu.append(nn.Parameter(torch.tensor(s, dtype=torch.float), requires_grad=True))
            s = s + interval
        self.mu = nn.Parameter(torch.tensor(mu, dtype=torch.float).unsqueeze(0), requires_grad=True).to("cuda")
        self.sigma = nn.Parameter(
            torch.tensor([torch.tensor([50.0], dtype=torch.float, requires_grad=True) for _ in range(k)])
            .unsqueeze(0)).to("cuda")

    @property
    def normal_pdf(self):
        a = self.positions - self.mu
        log_p = -1 * torch.mul(a, a) / (2 * (self.sigma ** 2)) - torch.log(self.sigma)
        return F.softmax(log_p, dim=1)

    def forward(self, inputs):
        """
        :param inputs: Tensor of shape ``[batch_size, seq_len, d_model]``
        :return: Tensor of shape ``[batch_size, seq_len, d_model]``
        """
        pos_enc = torch.matmul(self.normal_pdf, self.embedding)
        return inputs + pos_enc.unsqueeze(0).repeat(inputs.size(0), 1, 1)


if __name__ == '__main__':
    model = GaussianPositionalEncoding(5, 128, 30)
    r = torch.rand(3, 30, 128).to("cuda")
    print(model(r).shape)





