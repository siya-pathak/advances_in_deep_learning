import abc

import torch


def load() -> torch.nn.Module:
    from pathlib import Path

    model_name = "AutoregressiveModel"
    model_path = Path(__file__).parent / f"{model_name}.pth"
    print(f"Loading {model_name} from {model_path}")
    return torch.load(model_path, weights_only=False)


class Autoregressive(abc.ABC):
    """
    Base class for all autoregressive models.
    Implement a specific model below.
    """

    @abc.abstractmethod
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Take a tensor x (B, h, w) if integers as input.
        Produce a probability over the next token as an output (B, h, w, n_token).
        Make sure the model is auto-regressive:
          - The first output result[:, 0, 0] does not depend on any input
          - The second output result[:, 0, 1] depends only on x[:, 0, 0]
          - etc.

        Hint 1: Flatten the tensor into a sequence.
        Hint 2: A positional embedding can help, but is not required.
        Hint 3: You need to shift the input sequence by 1 position. Do this after embedding the
                values, and before passing them through your model. (torch.concat or
                torch.nn.ConstantPad1d both work)
        """

    def generate(self, B: int = 1, h: int = 20, w: int = 30, device=None) -> torch.Tensor:  # noqa
        """
        Use your generative model to produce B new token images of size (B, h, w) and type (int/long).
        """


class AutoregressiveModel(torch.nn.Module, Autoregressive):
    """
    Implement an auto-regressive model.
    The input is a set of patch tokens (integers), the output is an image of probability.
    You need to implicitly shift your inputs by one position in the forward pass.
    Make sure n_tokens matches your BSQ dimension (2**codebook_bits_).

    Hint: You will need the torch.nn.Embedding function
    Hint: You can use torch.nn.TransformerEncoderLayer if you'd like
    Hint: You can complete this homework without using positional embeddings
    """

    def __init__(self, d_latent: int = 128, n_tokens: int = 2**10):
        super().__init__()
        self.transformer = torch.nn.TransformerEncoderLayer(d_latent, nhead=8, batch_first=True) #dhead = dmodel(embedding size = 128)/desired size of head
        self.token_embd = torch.nn.Embedding(n_tokens, d_latent)
        self.linear = torch.nn.Linear(d_latent, n_tokens)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # input x is (B, h, w)
        B, H, W = x.shape
        targets = x.flatten()
        x = torch.flatten(x, start_dim=1, end_dim=2) #flatten each image into h*w values
        x = self.token_embd(x) # input x is (B, h* w)
        #we get embeddings for each of the x which makes it, (B, h* w, d_latent)
        
        #shift by 1, x cant look at itself and future [START, EMB1, EMB2 and so on needs to be the generation]
        start = torch.zeros(B, 1, self.token_embd.embedding_dim, device=x.device, dtype = x.dtype)
        x = torch.cat([start, x[:, :-1, :]], dim=1)
        mask = torch.nn.Transformer.generate_square_subsequent_mask(H*W).to(x.device)

        x = self.transformer(x, src_mask = mask, is_causal=True)
        #x is now B, h*w, d_latent they have all worked on the attention part, 
        #have understood affinities, now for the actual computations

        #we now send each of these tokens(B, H*W) of size d_latent and get the probability for the next possible token
        logits = self.linear(x)
        loss = torch.nn.functional.cross_entropy(
          logits.flatten(0, 1), #(b*h*w, n_tokens)
          targets
        )
        logits = logits.reshape(B, H,  W, -1)
        #output is (B, H, W, n_tokens)
        return logits, {"loss": loss}

    def generate(self, B: int = 1, h: int = 20, w: int = 30, device=None) -> torch.Tensor:  # noqa
        x = torch.zeros((B, h, w), dtype = torch.long, device=device)
        #return multinomial sampling 
        was_training = self.training #true or false
        self.eval()
        with torch.no_grad():
          for i in range (h*w):
            logits, output = self(x)
            loss = output["loss"]
            logits = logits.flatten(1, 2)   # (B, H*W, n_tokens)
            logits = logits[:, i, :]
            probability = torch.nn.functional.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probability, num_samples=1)
            x.flatten(1,2)[:, i] = idx_next.squeeze(-1) #idx_next.shape = (B, 1)
        self.train(was_training) #switch back to training/no training
        return x