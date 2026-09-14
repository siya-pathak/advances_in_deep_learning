from pathlib import Path

import torch

from .bignet import BIGNET_DIM, LayerNorm  # noqa: F401


def block_quantize_2bit(x: torch.Tensor, group_size: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize the input tensor to 2-bit precision along the last dimension.
    Always quantize group_size value together and store their absolute value first.
    To keep things simple, we require x to be a 1D tensor, and the size divisible by group_size.
    Return the quantized tensor and scaling factor.
    """
    assert x.dim() == 1
    assert x.size(0) % group_size == 0


    #basically we quantize on groups so this wil always help us do that, make groups on the single 1d tensor
    x = x.view(-1, group_size)
    normalization = x.abs().max(dim=-1, keepdim=True).values
    x_norm = (x + normalization) / (2 * normalization)#x_norm is in [0,+1]
    #multiplying by 3 -> [0, 3], 2 bits can max represent 4 numbers [0,3] hence multiply by 3
    #Example 0.6*3 = 1.8 => stores 2 instead of 0.6
    x_quant_8 = (x_norm * 3).round().to(torch.int8)
    
    x_quant_2 = (x_quant_8[:, ::4] & 0x3) + ((x_quant_8[:, 1::4] & 0x3) << 2) + ((x_quant_8[:, 2::4] & 0x3) << 4) + ((x_quant_8[:, 3::4] & 0x3) << 6)
    #we keep the normalization so that we are able to reconstruct
    return x_quant_2, normalization.to(torch.float16)


def block_dequantize_2bit(x_quant_2: torch.Tensor, normalization: torch.Tensor) -> torch.Tensor:
    """
    The reverse operation of block_quantize_2bit.
    """
    #because of the x = x.view(-1, group_size) -> we had 32 inputs
    assert x_quant_2.dim() == 2
    normalization = normalization.to(torch.float32)
    
    
    x_quant_8 = x_quant_2.new_empty(x_quant_2.size(0), x_quant_2.shape[1] * 4)
    x_quant_8[:, ::4] = x_quant_2 & 0x3
    x_quant_8[:, 1::4] = (x_quant_2 >> 2) & 0x3
    x_quant_8[:, 2::4] = (x_quant_2 >> 4) & 0x3
    x_quant_8[:, 3::4] = (x_quant_2 >> 6) & 0x3
    x_norm = x_quant_8.to(torch.float32) / 3
    x = (x_norm * 2 * normalization) - normalization
    return x.view(-1)


class Linear2Bit(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, group_size: int = 16) -> None:
        super().__init__()
        # Let's store all the required information to load the weights from a checkpoint
        #Pytorch Linear stores weights in this format only
        self._shape = (out_features, in_features)
        self._group_size = group_size

        # self.register_buffer is used to store the weights in the model, but not as parameters
        # This makes sure weights are put on the correct device when calling `model.to(device)`.
        # persistent=False makes sure the buffer is not saved or loaded. The bignet has a parameters
        # called "weight" that we need to quantize when the model is loaded.
        self.register_buffer(
            "weight_q2",
            # Each group contains `group_size` weights.
            # At 2 bits per weight, 4 weights fit in 1 byte,
            # so each group needs `group_size // 4` bytes.
            torch.zeros(out_features * in_features // group_size, group_size // 4, dtype=torch.int8),
            persistent=False,
        )
        self.register_buffer(
            "weight_norm",
            #number of groups, 1 norm for each of these groups
            torch.zeros(out_features * in_features // group_size, 1, dtype=torch.float16),
            persistent=False,
        )
        # Register a hook to load the weights from a checkpoint. This function reaches deep into
        # PyTorch internals. It makes sure that Linear4Bit._load_state_dict_pre_hook is called
        # every time the model is loaded from a checkpoint. We will quantize the weights in that function.
        self._register_load_state_dict_pre_hook(Linear2Bit._load_state_dict_pre_hook, with_module=True)
        # Add in an optional bias
        self.bias = None
        if bias:
            self.bias = torch.nn.Parameter(torch.zeros(out_features, dtype=torch.float32))

    def _load_state_dict_pre_hook(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        if f"{prefix}weight" in state_dict:
            # Load the original weights and remove them from the state_dict (mark them as loaded)
            weight = state_dict[f"{prefix}weight"]  # noqa: F841
            del state_dict[f"{prefix}weight"]
            # TODO: Quantize the weights and store them in self.weight_q2 and self.weight_norm
            weight = weight.flatten()
            quantized, normalized = block_quantize_2bit(weight)
            #Keep my existing registered buffer, but copy these new values into it.
            self.weight_q2.copy_(quantized)
            self.weight_norm.copy_(normalized)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            # TODO: Dequantize and call the layer
            # Hint: You can use torch.nn.functional.linear
            #we never created self.weight hence we can let it be just a local variable
            weight = block_dequantize_2bit(self.weight_q2, self.weight_norm)
            weight = weight.reshape(self._shape)
            return torch.nn.functional.linear(x, weight, self.bias)
            


class BigNet2Bit(torch.nn.Module):
    """
    A BigNet where all weights are in 2bit precision. Use the Linear4Bit module for this.
    It is fine to keep all computation in float32.
    """

    class Block(torch.nn.Module):
        def __init__(self, channels):
            super().__init__()
            # TODO: Implement me (feel free to copy and reuse code from bignet.py)
            self.model = torch.nn.Sequential(
                Linear2Bit(channels, channels),
                torch.nn.ReLU(),
                Linear2Bit(channels, channels),
                torch.nn.ReLU(),
                Linear2Bit(channels, channels),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.model(x) + x

    def __init__(self):
        super().__init__()
        # TODO: Implement me (feel free to copy and reuse code from bignet.py)
        self.model = torch.nn.Sequential(
            self.Block(BIGNET_DIM),
            LayerNorm(BIGNET_DIM),
            self.Block(BIGNET_DIM),
            LayerNorm(BIGNET_DIM),
            self.Block(BIGNET_DIM),
            LayerNorm(BIGNET_DIM),
            self.Block(BIGNET_DIM),
            LayerNorm(BIGNET_DIM),
            self.Block(BIGNET_DIM),
            LayerNorm(BIGNET_DIM),
            self.Block(BIGNET_DIM),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def load(path: Path | None) -> BigNet2Bit:
    net = BigNet2Bit()
    if path is not None:
        net.load_state_dict(torch.load(path, weights_only=True))
    return net

