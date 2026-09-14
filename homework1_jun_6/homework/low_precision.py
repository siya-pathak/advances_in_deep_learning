from pathlib import Path

import torch

from .bignet import BIGNET_DIM, LayerNorm  # noqa: F401


def block_quantize_4bit(x: torch.Tensor, group_size: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize the input tensor to 4-bit precision along the last dimension.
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
    #multiplying by 15 -> [0, 15], 4 bits can max represent 16 numberw [0,15] hence multiply by 15
    #Example 0.6*15 = 9 => stores 9 instead of 0.6
    x_quant_8 = (x_norm * 15).round().to(torch.int8)
    #now we pack two 4 bit values into one 8 bit value to save memory
    #take even and odd elements as pairs [3,10,7,12,1,10] -> [3,10], [7,12], [1,10]
    #Example = 3 -> 0011
    #10 -> 1010
    #we want 1010 0011 (10, 3) can do opposite also
    #& 0xF makes sure each value uses only 4 bits
    #<<4 moves the second value 4 positions left so it occupies the upper 4 bits
    #leaving the lower 4 bits for the first value
    #without <<4, both values would occupy the same 4 bits and overlap.
    x_quant_4 = (x_quant_8[:, ::2] & 0xF) + ((x_quant_8[:, 1::2] & 0xF) << 4)
    #we keep the normalization so that we are able to reconstruct
    return x_quant_4, normalization.to(torch.float16)


def block_dequantize_4bit(x_quant_4: torch.Tensor, normalization: torch.Tensor) -> torch.Tensor:
    """
    The reverse operation of block_quantize_4bit.
    """
    #because of the x = x.view(-1, group_size) -> we had 32 inputs
    assert x_quant_4.dim() == 2
    normalization = normalization.to(torch.float32)
    # Each value in x_quant_4 contains TWO 4-bit values packed into one byte.
    # So we need to unpack them back into separate values.
    #
    # Example: 1010 0011
    #          ↑↑↑↑ ↑↑↑↑
    #          second first
    #
    # We originally had: [3, 10]
    #                      0011 1010
    # After packing:      1010 0011
    #
    # Create space for twice as many values because each packed byte
    # will become two separate values.
    # Example: [3, 8] -> [3, 16]
    
    x_quant_8 = x_quant_4.new_empty(x_quant_4.size(0), x_quant_4.shape[1] * 2)
    # Get the LOWER 4 bits, which contain the first value.
    # Example: 1010 0011 & 0000 1111 = 0000 0011 -> 3
    # Put these values in positions 0, 2, 4, ...
    x_quant_8[:, ::2] = x_quant_4 & 0xF
    # Get the UPPER 4 bits, which contain the second value.
    # >> 4 moves the upper 4 bits down to the lower 4 bits.
    # & 0xF keeps only those 4 bits.
    # Example: 1010 0011 >> 4 -> 0000 1010 -> 10
    # Put these values in positions 1, 3, 5, ...
    x_quant_8[:, 1::2] = (x_quant_4 >> 4) & 0xF
    x_norm = x_quant_8.to(torch.float32) / 15
    x = (x_norm * 2 * normalization) - normalization
    return x.view(-1)


class Linear4Bit(torch.nn.Module):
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
            "weight_q4", 
            #out_features * in_features // group_size = number of groups
            # Each group contains `group_size` weights.
            # At 4 bits per weight, 2 weights fit in 1 byte,
            # so each group needs `group_size // 2` bytes.
            torch.zeros(out_features * in_features // group_size, group_size // 2, dtype=torch.int8),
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
        self._register_load_state_dict_pre_hook(Linear4Bit._load_state_dict_pre_hook, with_module=True)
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
            # TODO: Quantize the weights and store them in self.weight_q4 and self.weight_norm
            weight = weight.flatten()
            quantized, normalized = block_quantize_4bit(weight)
            #Keep my existing registered buffer, but copy these new values into it.
            self.weight_q4.copy_(quantized)
            self.weight_norm.copy_(normalized)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            # TODO: Dequantize and call the layer
            # Hint: You can use torch.nn.functional.linear
            #we never created self.weight hence we can let it be just a local variable
            weight = block_dequantize_4bit(self.weight_q4, self.weight_norm)
            # print("x:", x.shape)
            # print("weight:", weight.shape)
            # print("expected weight:", self._shape)
            # We also store one float16 normalization value (16 bits = 2 bytes)
            # for every group of 16 weights.
            # 16 weights at 4 bits each = 8 bytes, plus 2 bytes for normalization
            # = 10 bytes per group instead of the ideal 8 bytes.   
            #16 weights × 32 bits = 512 bits
            #512 bits ÷ 8 = 64 bytes (original 64 bytes -> 8 bytes) instead (64 bytes -> 10 bytes) 
            weight = weight.reshape(self._shape)
            return torch.nn.functional.linear(x, weight, self.bias)
            


class BigNet4Bit(torch.nn.Module):
    """
    A BigNet where all weights are in 4bit precision. Use the Linear4Bit module for this.
    It is fine to keep all computation in float32.
    """

    class Block(torch.nn.Module):
        def __init__(self, channels):
            super().__init__()
            # TODO: Implement me (feel free to copy and reuse code from bignet.py)
            self.model = torch.nn.Sequential(
                Linear4Bit(channels, channels),
                torch.nn.ReLU(),
                Linear4Bit(channels, channels),
                torch.nn.ReLU(),
                Linear4Bit(channels, channels),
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


def load(path: Path | None) -> BigNet4Bit:
    net = BigNet4Bit()
    if path is not None:
        net.load_state_dict(torch.load(path, weights_only=True))
    return net
