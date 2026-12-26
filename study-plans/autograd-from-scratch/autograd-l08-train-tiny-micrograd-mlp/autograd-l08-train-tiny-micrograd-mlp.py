import torch


def train_tiny_micrograd_mlp(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    learning_rate: float,
    steps: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
]:
    # Clone parameters so the caller's tensors remain untouched and free of autograd state
    trained_weights = [w.detach().clone() for w in weights]
    trained_biases = [b.detach().clone() for b in biases]
    num_layers = len(trained_weights)

    def forward(
        w_list: list[torch.Tensor], b_list: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        activations = [inputs]
        h = inputs
        for w, b in zip(w_list, b_list):
            h = torch.tanh(h @ w.T + b)
            activations.append(h)

        preds = h.squeeze(-1)  # Shape: (B,), including (0,) when B == 0
        loss = ((preds - targets) ** 2).sum()  # 0-D tensor preserving dtype & device
        return preds, loss, activations

    loss_history: list[torch.Tensor] = []

    for _ in range(steps):
        preds, loss, activations = forward(trained_weights, trained_biases)
        loss_history.append(loss)

        # Backpropagate from the output layer down to the first layer
        grad_w: list[torch.Tensor | None] = [None] * num_layers
        grad_b: list[torch.Tensor | None] = [None] * num_layers

        dh = (2.0 * (preds - targets)).unsqueeze(-1)  # Shape: (B, 1)

        for layer_idx in range(num_layers - 1, -1, -1):
            h_curr = activations[layer_idx + 1]
            h_prev = activations[layer_idx]
            w_curr = trained_weights[layer_idx]

            # Local derivative of tanh(z) is 1 - tanh(z)^2
            dz = dh * (1.0 - h_curr * h_curr)

            grad_w[layer_idx] = dz.T @ h_prev
            grad_b[layer_idx] = dz.sum(dim=0)

            if layer_idx > 0:
                dh = dz @ w_curr

        # Apply full-batch gradient descent updates using the current step's gradients
        for layer_idx in range(num_layers):
            trained_weights[layer_idx] = (
                trained_weights[layer_idx] - learning_rate * grad_w[layer_idx]
            )
            trained_biases[layer_idx] = (
                trained_biases[layer_idx] - learning_rate * grad_b[layer_idx]
            )

    final_preds, final_loss, _ = forward(trained_weights, trained_biases)
    return final_preds, final_loss, trained_weights, trained_biases, loss_history
