import torch
import torch.nn as nn
import torch.nn.functional as F

from src.extract_targets import CONTENT_CLASS_ID, SYN_TAG_VOCAB


class OrthogonalSubspaceModule(nn.Module):
    """
    Training-time auxiliary bottleneck heads at decoder layer l* = 6:
      - Token-level low-rank projections:
          z_{lex, t} = B_lex A_lex h_t
          z_{syn, t} = B_syn A_syn h_t
      - Bilateral Frobenius orthogonality penalty on both A and B matrices
      - Asymmetric subspace alignment:
          * Pooled z_{lex} <-> frozen NLLB fra_Latn encoder e_{lex} (symmetric InfoNCE)
          * Token-level z_{syn, t} <-> learned slot prototypes W_syn (weighted CE)
      - Thin-QR orthoprojector intervention hook for Section 5.3 causal probing
    """

    def __init__(
        self,
        d_model: int = 1024,
        rank: int = 128,
        num_syn_classes: int = len(SYN_TAG_VOCAB),
        temperature: float = 0.07,
        content_weight: float = 0.2,
    ):
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.num_syn_classes = num_syn_classes
        self.temperature = temperature

        # Low-rank projections (stored as Parameter tensors for explicit A, B geometry)
        self.A_lex = nn.Parameter(torch.empty(rank, d_model))
        self.B_lex = nn.Parameter(torch.empty(d_model, rank))
        self.A_syn = nn.Parameter(torch.empty(rank, d_model))
        self.B_syn = nn.Parameter(torch.empty(d_model, rank))

        nn.init.orthogonal_(self.A_lex)
        nn.init.orthogonal_(self.A_syn)
        nn.init.normal_(self.B_lex, std=0.02)
        nn.init.normal_(self.B_syn, std=0.02)

        # Learned closed-class grammatical slot prototype table W_syn in R^{|V_syn+| x d}
        self.W_syn = nn.Parameter(torch.randn(num_syn_classes, d_model) * 0.02)

        class_weights = torch.ones(num_syn_classes, dtype=torch.float32)
        class_weights[CONTENT_CLASS_ID] = content_weight
        self.register_buffer("syn_class_weights", class_weights)

    def project_tokens(self, H: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        H: (B, T, d) decoder layer l* hidden states.
        Returns z_lex, z_syn each of shape (B, T, d).
        """
        z_lex = F.linear(F.linear(H, self.A_lex), self.B_lex)
        z_syn = F.linear(F.linear(H, self.A_syn), self.B_syn)
        return z_lex, z_syn

    def bilateral_orthogonality_loss(self) -> torch.Tensor:
        """
        Enforces mutual orthogonality on both readout matrices (A_lex, A_syn) and
        synthesis matrices (B_lex, B_syn) so Pi_syn = U_syn U_syn^T cannot leak
        into or corrupt lexical subspace coordinates.
        """
        A_lex_hat = F.normalize(self.A_lex, p=2, dim=1)
        A_syn_hat = F.normalize(self.A_syn, p=2, dim=1)
        loss_A = torch.sum((A_lex_hat @ A_syn_hat.transpose(0, 1)) ** 2)

        B_lex_hat = F.normalize(self.B_lex, p=2, dim=0)
        B_syn_hat = F.normalize(self.B_syn, p=2, dim=0)
        loss_B = torch.sum((B_lex_hat.transpose(0, 1) @ B_syn_hat) ** 2)

        return loss_A + loss_B

    def symmetric_infonce_loss(
        self, z_bar: torch.Tensor, e_target: torch.Tensor
    ) -> torch.Tensor:
        """
        z_bar: (N, d) masked mean-pooled lexical projections
        e_target: (N, d) frozen NLLB-200 fra_Latn encoder representations
        """
        z_norm = F.normalize(z_bar, p=2, dim=-1)
        e_norm = F.normalize(e_target, p=2, dim=-1)
        logits = (z_norm @ e_norm.transpose(0, 1)) / self.temperature
        labels = torch.arange(z_norm.size(0), device=z_norm.device)
        loss_z2e = F.cross_entropy(logits, labels)
        loss_e2z = F.cross_entropy(logits.transpose(0, 1), labels)
        return 0.5 * (loss_z2e + loss_e2z)

    def token_syntactic_loss(
        self, z_syn: torch.Tensor, syn_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        z_syn: (B, T, d) token-level syntactic projections
        syn_labels: (B, T) deterministic slot IDs in 0..31 (-100 ignored)
        """
        z_norm = F.normalize(z_syn, p=2, dim=-1)
        w_norm = F.normalize(self.W_syn, p=2, dim=-1)
        logits = torch.matmul(z_norm, w_norm.transpose(0, 1)) / self.temperature
        return F.cross_entropy(
            logits.reshape(-1, self.num_syn_classes),
            syn_labels.reshape(-1),
            weight=self.syn_class_weights,
            ignore_index=-100,
        )

    def forward(
        self,
        H: torch.Tensor,
        attention_mask: torch.Tensor,
        e_lex: torch.Tensor,
        syn_labels: torch.Tensor,
        has_fr: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z_lex, z_syn = self.project_tokens(H)

        # Attention-masked mean pooling for unordered French content lemmas
        mask_f = attention_mask.unsqueeze(-1).to(z_lex.dtype)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        z_lex_bar = (z_lex * mask_f).sum(dim=1) / denom

        if has_fr is not None:
            valid_fr = has_fr > 0
            if int(valid_fr.sum().item()) >= 2:
                loss_lex = self.symmetric_infonce_loss(z_lex_bar[valid_fr], e_lex[valid_fr])
            else:
                loss_lex = z_lex_bar.sum() * 0.0
        else:
            loss_lex = self.symmetric_infonce_loss(z_lex_bar, e_lex)

        loss_syn = self.token_syntactic_loss(z_syn, syn_labels)
        loss_orth = self.bilateral_orthogonality_loss()

        return {
            "loss_lex": loss_lex,
            "loss_syn": loss_syn,
            "loss_orth": loss_orth,
        }

    @torch.no_grad()
    def compute_syntactic_basis(self) -> torch.Tensor:
        """
        Computes thin QR decomposition B_syn = U_syn R_syn, returning orthonormal
        basis U_syn in R^{d x k} spanning S_syn = col(B_syn), where Pi_syn = U_syn U_syn^T.
        """
        U_syn, _ = torch.linalg.qr(self.B_syn.detach(), mode="reduced")
        return U_syn


class OrthoprojectorSwapHook:
    """
    Section 5.3 Causal Subspace Intervention:
    Replaces sentence A's syntactic subspace projection at decoder layer l* with
    donor sentence B's syntactic state at aligned relative position t':
        h_tilde_t^{(A <- B)} = (I_d - Pi_syn) h_t^{(A)} + alpha * Pi_syn h_{t'}^{(B)}
    """

    def __init__(
        self,
        U_syn: torch.Tensor,
        donor_H: torch.Tensor,
        expected_len_A: int,
        alpha: float = 1.0,
    ):
        self.U_syn = U_syn  # (d, k) orthonormal columns
        self.donor_H = donor_H  # (T_B, d) cached layer l* states for sentence B
        self.expected_len_A = max(expected_len_A, 1)
        self.alpha = alpha
        self.step = 0

    def __call__(self, module, inputs, output):
        # Decoder layer output in HuggingFace NLLB is a tuple whose first element is (B, T_cur, d)
        hidden = output[0] if isinstance(output, tuple) else output
        T_B = self.donor_H.size(0)
        t_prime = min(T_B - 1, int((self.step / self.expected_len_A) * T_B))

        h_A = hidden[:, -1, :]  # current autoregressive step (B, d)
        h_B = self.donor_H[t_prime].unsqueeze(0).to(h_A.device, h_A.dtype)

        # Efficient application of Pi_syn = U_syn U_syn^T in O(dk)
        proj_A = (h_A @ self.U_syn) @ self.U_syn.transpose(0, 1)
        proj_B = (h_B @ self.U_syn) @ self.U_syn.transpose(0, 1)

        hidden[:, -1, :] = (h_A - proj_A) + self.alpha * proj_B
        self.step += 1

        if isinstance(output, tuple):
            return (hidden,) + output[1:]
        return hidden