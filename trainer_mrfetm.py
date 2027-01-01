import torch
import torch.nn.functional as F


class Trainer_MRF_ETM:
    def __init__(self, encoder, decoder, optimizer):
        self.encoder = encoder
        self.decoder = decoder
        self.optimizer = optimizer
        self.best_encoder = None

    def posterior(self, x_mod, encoder=None):
        mu, log_sigma = (self.encoder if encoder is None else encoder)(x_mod)
        # Unit Gaussian prior on the same device and dtype as the encoder.
        return self.experts(torch.stack((torch.zeros_like(mu), mu)),
                            torch.stack((torch.zeros_like(log_sigma), log_sigma)))

    def _loss(self, x_mod, batch_indices, KL_weight, edge_links):
        mu, log_sigma = self.posterior(x_mod)
        latent = self.reparameterize(mu, log_sigma) if self.encoder.training else mu
        recon = self.decoder(F.softmax(latent, dim=-1), batch_indices)
        nll = (-recon * x_mod).sum(-1).mean()
        kl = self.get_kl(mu, log_sigma).mean()
        sim = self.topic_similarity_loss(edge_links) if edge_links else nll.new_zeros(())
        return nll + KL_weight * kl + sim, nll, kl, sim

    def train(self, x_mod, batch_indices, KL_weight, edge_links=None):
        self.encoder.train()
        self.decoder.train()
        self.optimizer.zero_grad()
        values = self._loss(x_mod, batch_indices, KL_weight, edge_links)
        values[0].backward()
        torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), 50)
        torch.nn.utils.clip_grad_norm_(self.decoder.parameters(), 50)
        self.optimizer.step()
        return tuple(value.item() for value in values)

    @torch.no_grad()
    def validate(self, x_mod, batch_indices, KL_weight, edge_links=None):
        self.encoder.eval()
        self.decoder.eval()
        return tuple(v.item() for v in self._loss(x_mod, batch_indices, KL_weight, edge_links))

    @staticmethod
    def reparameterize(mu, log_sigma):
        return torch.randn_like(mu) * torch.exp(log_sigma) + mu

    @staticmethod
    def get_kl(mu, logsigma):
        logvar = 2 * logsigma
        return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1)

    @torch.no_grad()
    def get_embed(self, x_mod):
        self.encoder.eval()
        return {"delta": self.posterior(x_mod)[0].cpu().numpy()}

    @torch.no_grad()
    def get_embed_best(self, x_mod):
        if self.best_encoder is None:
            raise ValueError("No validation checkpoint yet")
        return {"delta": self.posterior(x_mod, self.best_encoder)[0].cpu().numpy()}

    def get_NLL(self, x_mod, batch_indices):
        return self.validate(x_mod, batch_indices, 0.0)[1]

    @staticmethod
    def experts(mu, logsigma, eps=1e-8):
        precision = 1.0 / (torch.exp(2 * logsigma) + 2 * eps)
        var = 1.0 / precision.sum(dim=0)
        return (mu * precision).sum(dim=0) * var, 0.5 * torch.log(var + eps)

    def topic_similarity_loss(self, edge_links):
        topic = self.decoder.Topic_mod
        if not edge_links:
            return topic.new_zeros(())
        i, j = torch.as_tensor(edge_links, device=topic.device, dtype=torch.long).T
        similarity = F.cosine_similarity(topic[:, i], topic[:, j], dim=0)
        return (similarity - 1).square().mean()
