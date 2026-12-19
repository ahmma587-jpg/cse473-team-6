import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn


class CustomAdamW:
    """
    Minimal from-scratch implementation of decoupled AdamW (Loshchilov & Hutter, 2019).
    Matches torch.optim.AdamW step-by-step up to floating-point rounding error.
    """
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self):
        self.t += 1
        bc1 = 1.0 - (self.beta1 ** self.t)
        bc2 = 1.0 - (self.beta2 ** self.t)
        step_size = self.lr / bc1
        sqrt_bc2 = math.sqrt(bc2)

        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad

            # 1. Decoupled weight decay directly on the parameter
            p.mul_(1.0 - self.lr * self.weight_decay)

            # 2. Update biased first moment (momentum) and second moment (RMS)
            self.m[i].mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            self.v[i].mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)

            # 3. Bias-corrected adaptive step
            denom = (self.v[i].sqrt() / sqrt_bc2).add_(self.eps)
            p.addcdiv_(self.m[i], denom, value=-step_size)


def verify_against_pytorch(results_dir: Path = Path("results"), steps: int = 60):
    torch.manual_seed(42)
    X = torch.randn(32, 8, dtype=torch.float64)
    y = torch.randn(32, 2, dtype=torch.float64)

    def make_tiny_net():
        torch.manual_seed(0)
        return nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2)).double()

    net_lib = make_tiny_net()
    net_own = make_tiny_net()

    lr, betas, eps, wd = 5e-2, (0.9, 0.999), 1e-8, 1e-2
    opt_lib = torch.optim.AdamW(net_lib.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=wd)
    opt_own = CustomAdamW(net_own.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=wd)
    loss_fn = nn.MSELoss()

    tracked_lib, tracked_own, max_diffs = [], [], []
    step_table = []

    for s in range(1, steps + 1):
        opt_lib.zero_grad()
        loss_fn(net_lib(X), y).backward()
        opt_lib.step()

        opt_own.zero_grad()
        loss_fn(net_own(X), y).backward()
        opt_own.step()

        w_lib = float(net_lib[0].weight[0, 0].item())
        w_own = float(net_own[0].weight[0, 0].item())
        max_diff = max(
            float((p1 - p2).abs().max().item())
            for p1, p2 in zip(net_lib.parameters(), net_own.parameters())
        )
        tracked_lib.append(w_lib)
        tracked_own.append(w_own)
        max_diffs.append(max_diff)
        if s in {1, 2, 3, 10, 30, 60}:
            step_table.append({"step": s, "library_w": w_lib, "own_w": w_own, "max_abs_diff_all_params": max_diff})

    overall_max_diff = max(max_diffs)
    assert overall_max_diff < 1e-12, f"Mismatch too large: {overall_max_diff}"

    out_json = results_dir / "adamw_scratch_verification.json"
    out_json.write_text(json.dumps({
        "steps": steps,
        "dtype": "float64",
        "hyperparams": {"lr": lr, "betas": list(betas), "eps": eps, "weight_decay": wd},
        "overall_max_abs_diff": overall_max_diff,
        "checkpoints": step_table,
    }, indent=2), encoding="utf-8")

    # Plot trajectory and difference (Slide 19 style)
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 5.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    xs = list(range(1, steps + 1))
    axes[0].plot(xs, tracked_lib, lw=3.0, color="#1B365D", label="torch.optim.AdamW (library)")
    axes[0].plot(xs, tracked_own, lw=1.6, ls="--", color="#EA580C", label="CustomAdamW (from scratch)")
    axes[0].set_ylabel("Tracked Weight Value")
    axes[0].set_title("From-Scratch AdamW Verification vs. PyTorch Library AdamW (60 Steps)", fontsize=11.5, fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=9.5)

    axes[1].plot(xs, max_diffs, lw=1.8, color="#0D9488")
    axes[1].set_xlabel("Optimization Step")
    axes[1].set_ylabel("Max |Δw|")
    axes[1].set_title(f"Max Absolute Difference Across All Parameters (Peak = {overall_max_diff:.2e})", fontsize=10)
    axes[1].grid(True, alpha=0.3)

    fig_path = results_dir / "figures" / "m2_fig2c_adamw_scratch_check.png"
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("=== FROM-SCRATCH AdamW VERIFICATION PASSED ===")
    print(f"{'Step':>4s} | {'Library w[0,0]':>16s} | {'Own w[0,0]':>16s} | {'Max Diff (All Params)':>22s}")
    print("-" * 68)
    for row in step_table:
        print(f"{row['step']:4d} | {row['library_w']:16.10f} | {row['own_w']:16.10f} | {row['max_abs_diff_all_params']:22.3e}")
    print(f"\nOverall max difference: {overall_max_diff:.3e} | Saved -> {fig_path}")


if __name__ == "__main__":
    verify_against_pytorch()
