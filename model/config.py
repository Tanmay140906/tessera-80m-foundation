from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:

    # Core architecture
    vocab_size: int = 32_000
    max_seq_len: int = 2_048
    d_model: int = 768
    n_layers: int = 10

    # Grouped Query Attention
    n_heads: int = 12
    n_kv_heads: int = 4

    # SwiGLU feed-forward network
    d_ff: int = 2_048

    # Positional encoding and normalization
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-5

    # Initialization and regularization
    dropout: float = 0.0
    init_std: float = 0.02
    bias: bool = False

    # Weight tying -> using the same set of weights for input embedding layer and head output layer
    tie_embeddings: bool = True

    # Tokenizer special tokens
    pad_token_id: int = 31_997
    bos_token_id: int = 31_998
    eos_token_id: int = 31_999

    #@property allows us to call functions using .function and no need of using parenthesis.

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property #here we are multiplying them coz we are using GQA and since there are less no of kv heads, we concatenate the embeddings horizonatally, so width increases and dim increases.
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def n_rep(self) -> int:
        return self.n_heads // self.n_kv_heads
    
    @property
    def num_parameters(self) -> int:

        d = self.d_model
        kv = self.kv_dim
        ff = self.d_ff

        embeddings = self.vocab_size * d # since we are weight tying, we don't have to do into 2


        attention = 2 * d * d + 2 * d * kv
        feed_forward = 3 * d * ff
        normalization = 2 * d

        if self.bias:
            attention += 2 * d + 2 * kv
            feed_forward += 2 * ff + d

        blocks = self.n_layers * (
            attention + feed_forward + normalization
        )

        final_norm = d

        lm_head = (
            0 if self.tie_embeddings
            else self.vocab_size * d
        )

        return (
            embeddings
            + blocks
            + final_norm
            + lm_head
        )

    #this is simple error handling and checking for anomalies in our initialized and designed architecture
    def __post_init__(self):

        dimensions = (
            self.vocab_size,
            self.max_seq_len,
            self.d_model,
            self.n_layers,
            self.n_heads,
            self.n_kv_heads,
            self.d_ff
        )

        if any(x <= 0 for x in dimensions):
            raise ValueError(
                "Model dimensions must be positive"
            )

        if self.d_model % self.n_heads:
            raise ValueError(
                "d_model must be divisible by n_heads"
            )

        if self.n_heads % self.n_kv_heads:
            raise ValueError(
                "n_heads must be divisible by n_kv_heads"
            )

        if self.head_dim % 2:
            raise ValueError(
                "RoPE requires an even head dimension"
            )

        special_ids = (
            self.pad_token_id,
            self.bos_token_id,
            self.eos_token_id
        )

        if (
            len(set(special_ids)) != 3
            or not all(
                0 <= i < self.vocab_size
                for i in special_ids
            )
        ):
            raise ValueError("Invalid special token IDs")

        if (
            not 0 <= self.dropout < 1
            or min(
                self.rope_theta,
                self.rms_norm_eps,
                self.init_std
            ) <= 0
        ):
            raise ValueError(
                "Invalid numerical configuration"
            )


if __name__ == "__main__":

    config = ModelConfig()

    print(f"Parameters: {config.num_parameters:,}")
    print(f"Head dimension: {config.head_dim}")
    print(f"KV dimension: {config.kv_dim}")
    print(f"Query heads per KV head: {config.n_rep}")