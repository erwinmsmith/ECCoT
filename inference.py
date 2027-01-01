import torch
import torch.nn.functional as F


@torch.no_grad()
def inference(trainer, new_data, batch_indices, return_embeddings=True):
    """Use the posterior mean in eval mode, retaining the legacy return tuple."""
    trainer.encoder.eval()
    trainer.decoder.eval()
    device = next(trainer.encoder.parameters()).device
    mu, _ = trainer.posterior(new_data.to(device))
    theta = F.softmax(mu, dim=-1)
    if not return_embeddings:
        return theta.cpu().numpy(), None, None, None, None
    recon = trainer.decoder(theta, batch_indices.to(device))
    return (theta.cpu().numpy(), recon.cpu().numpy(),
            trainer.decoder.beta.detach().cpu().numpy(),
            trainer.decoder.alpha_mod.detach().cpu().numpy(),
            F.softmax(trainer.decoder.Topic_mod, dim=-1).cpu().numpy())
