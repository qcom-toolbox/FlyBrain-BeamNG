"""
Whole-brain leaky integrate-and-fire model of the adult Drosophila brain (FlyWire v783),
run on the GPU with PyTorch.

Neuron/synapse model follows Shiu et al. 2024 (Nature, "A Drosophila computational brain
model reveals sensorimotor processing"), data from github.com/philshiu/Drosophila_brain_model.

On top of the static connectome we add dopamine-gated plasticity (three-factor rule) on the
synapses that feed the motor (descending) neurons:
    eligibility  e_ij  <- decays with tau_e, += pre_spike_i * post_activity_j
    weight      dw_ij  =  lr * dopamine * e_ij
Dopamine is positive (reward, PAM neurons) or negative (punishment, PPL1 neurons), and the
same signal is injected into those dopaminergic neurons in the simulation.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import torch

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# --- Shiu et al. 2024 parameters (mV, ms) ---
V0, V_RST, V_TH = -52.0, -52.0, -45.0
T_MBR = 20.0        # membrane time constant
TAU_SYN = 5.0       # synaptic conductance decay
T_RFC = 2.2         # refractory period
T_DLY = 1.8         # synaptic delay
W_SYN = 0.275       # mV per synapse
F_POI = 250         # Poisson input strength (x W_SYN)


class FlyBrain:
    GRAPH_STEPS = 10   # steps per captured CUDA graph (= 10 ms at dt 1.0)

    def __init__(self, dt: float = 1.0, device: str | None = None, seed: int = 0):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dt = dt
        torch.manual_seed(seed)

        comp = pd.read_csv(os.path.join(DATA, "Completeness_783.csv"), index_col=0)
        con = pd.read_parquet(os.path.join(DATA, "Connectivity_783.parquet"))
        self.ids = comp.index.to_numpy()
        self.n = len(self.ids)
        self.idx_of = {int(r): i for i, r in enumerate(self.ids)}

        ann = pd.read_csv(os.path.join(DATA, "annotations.tsv"), sep="\t", low_memory=False,
                          usecols=["root_id", "super_class", "cell_class", "cell_type", "side", "pos_x", "pos_y"])
        ann = ann[ann.root_id.isin(self.idx_of)]
        ann["idx"] = ann.root_id.map(self.idx_of)
        self.ann = ann.set_index("idx")

        pre = torch.as_tensor(con.Presynaptic_Index.to_numpy().copy(), dtype=torch.long)
        post = torch.as_tensor(con.Postsynaptic_Index.to_numpy().copy(), dtype=torch.long)
        w = torch.as_tensor(con["Excitatory x Connectivity"].to_numpy().copy(), dtype=torch.float32)
        self.pre, self.post, self.w0 = pre, post, w

        # Static connectome as a CSR matrix: g_post += W @ spikes_pre
        W = torch.sparse_coo_tensor(torch.stack([post, pre]), w * W_SYN, (self.n, self.n))
        self.W = W.coalesce().to_sparse_csr().to(self.dev)

        self.delay_steps = max(1, round(T_DLY / dt))
        self.rfc_steps = max(1, round(T_RFC / dt))
        self.plastic = None
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        if getattr(self, "_graph", None) is not None:
            # keep tensor storage (the captured graph points at it), just zero the state
            self.v.fill_(V0); self.g.zero_(); self.rfc.zero_(); self.spk_buf.zero_()
            self.buf_ptr.zero_(); self.rate_hz.zero_(); self.counts.zero_()
            if self.plastic is not None:
                self.plastic["elig"].zero_(); self.plastic["post_trace"].zero_()
            return
        n, d = self.n, self.dev
        self.v = torch.full((n,), V0, device=d)
        self.g = torch.zeros(n, device=d)
        self.rfc = torch.zeros(n, dtype=torch.int32, device=d)
        self.spk_buf = torch.zeros((self.delay_steps, n), device=d)
        self.buf_ptr = torch.zeros(1, dtype=torch.long, device=d)
        self.p_poi = torch.zeros(n, device=d)
        self.decay_g = float(np.exp(-self.dt / TAU_SYN))
        self.rate_hz = torch.zeros(n, device=d)          # Poisson input rate per neuron
        self.counts = torch.zeros(n, device=d)           # spikes since last read
        if self.plastic is not None:
            self.plastic["elig"].zero_()
        self._graph = None

    def neurons(self, cell_type=None, side=None, cell_class=None, super_class=None, prefix=None):
        a = self.ann
        m = pd.Series(True, index=a.index)
        if cell_type is not None:
            m &= a.cell_type.isin([cell_type] if isinstance(cell_type, str) else cell_type)
        if prefix is not None:
            m &= a.cell_type.fillna("").str.startswith(prefix)
        if side is not None:
            m &= a.side == side
        if cell_class is not None:
            m &= a.cell_class == cell_class
        if super_class is not None:
            m &= a.super_class == super_class
        return torch.as_tensor(a.index[m].to_numpy(), dtype=torch.long, device=self.dev)

    # ------------------------------------------------------------ plasticity
    def enable_plasticity(self, post_idx: torch.Tensor, tau_elig_ms: float = 1000.0,
                          w_min: float = 0.5, w_max: float = 2.0):
        """Make every incoming synapse of `post_idx` neurons dopamine-plastic."""
        mask = torch.isin(self.post, post_idx.cpu())
        pre, post, w = self.pre[mask], self.post[mask], self.w0[mask]
        # remove them from the static matrix; they are handled separately
        self.W = self._without(mask)
        self._graph = None
        self.plastic = dict(
            pre=pre.to(self.dev), post=post.to(self.dev),
            w=(w * W_SYN).to(self.dev), w_init=(w * W_SYN).to(self.dev),
            sign=torch.sign(w).to(self.dev),
            elig=torch.zeros(len(pre), device=self.dev),
            post_trace=torch.zeros(self.n, device=self.dev),
            decay=float(np.exp(-self.dt / tau_elig_ms)),
            w_min=w_min, w_max=w_max,
        )
        return int(mask.sum())

    def _without(self, mask):
        keep = ~mask
        W = torch.sparse_coo_tensor(torch.stack([self.post[keep], self.pre[keep]]),
                                    self.w0[keep] * W_SYN, (self.n, self.n))
        return W.coalesce().to_sparse_csr().to(self.dev)

    def apply_dopamine(self, da: float, lr: float = 0.004):
        """Three-factor update: dw = lr * dopamine * normalised eligibility * w_init.
        Only the magnitude changes (excitatory stays excitatory), and every synapse stays within
        [w_min, w_max] x its connectome strength, so no circuit can be silenced or run away."""
        p = self.plastic
        if p is None or da == 0:
            return
        e = p["elig"] / (p["elig"].max() + 1e-6)
        w0 = p["w_init"].abs()
        mag = p["w"].abs() + lr * da * e * w0
        p["w"].copy_(p["sign"] * torch.maximum(torch.minimum(mag, w0 * p["w_max"]), w0 * p["w_min"]))

    def plastic_state(self):
        return None if self.plastic is None else self.plastic["w"].cpu()

    def load_plastic_state(self, w):
        if self.plastic is not None and w is not None and len(w) == len(self.plastic["w"]):
            self.plastic["w"].copy_(w.to(self.dev))

    # -------------------------------------------------------------- dynamics
    @torch.no_grad()
    def _step(self):
        """One Euler step; all tensors updated in place so it can be CUDA-graph captured."""
        arriving = self.spk_buf.index_select(0, self.buf_ptr)[0]                       # (n,) spikes arriving now
        inp = torch.mv(self.W, arriving)
        if self.plastic is not None:
            p = self.plastic
            inp.index_add_(0, p["post"], p["w"] * arriving[p["pre"]])
        inp += (torch.rand_like(self.p_poi) < self.p_poi).float() * (F_POI * W_SYN)
        self.g.mul_(self.decay_g).add_(inp)
        active = self.rfc <= 0
        self.v.add_((V0 - self.v + self.g) * (self.dt / T_MBR) * active)
        spk = (self.v > V_TH) & active
        spf = spk.float()
        self.v.copy_(torch.where(spk, V_RST, self.v))
        self.g.mul_(1.0 - spf)
        self.rfc.copy_(torch.where(spk, self.rfc_steps, self.rfc - 1))
        self.counts.add_(spf)
        if self.plastic is not None:
            p = self.plastic
            p["post_trace"].mul_(0.95).add_(spf)
            p["elig"].mul_(p["decay"]).add_(arriving[p["pre"]] * p["post_trace"][p["post"]])
        # ring buffer: write this step's spikes into the slot we just consumed
        self.spk_buf.index_copy_(0, self.buf_ptr, spf.unsqueeze(0))
        self.buf_ptr.add_(1).remainder_(self.delay_steps)

    @torch.no_grad()
    def run(self, ms: float):
        steps = int(round(ms / self.dt))
        self.p_poi.copy_((self.rate_hz * self.dt * 1e-3).clamp(max=1.0))
        if self.dev.type != "cuda":
            for _ in range(steps):
                self._step()
            return
        if self._graph is None:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._step()
            torch.cuda.current_stream().wait_stream(s)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                for _ in range(self.GRAPH_STEPS):
                    self._step()
        for _ in range(max(1, steps // self.GRAPH_STEPS)):
            self._graph.replay()

    def read_rates(self, idx: torch.Tensor, window_ms: float) -> float:
        """Mean firing rate (Hz) of a group over the last window; does not clear counts."""
        return float(self.counts[idx].mean()) * 1000.0 / window_ms

    def clear_counts(self):
        self.counts.zero_()

    def set_input(self, idx: torch.Tensor, hz: float):
        self.rate_hz[idx] = hz

    def clear_inputs(self):
        self.rate_hz.zero_()


if __name__ == "__main__":
    import time
    b = FlyBrain()
    print("neurons", b.n, "device", b.dev)
    sug = b.neurons(cell_class="gustatory")
    b.set_input(sug[:20], 150)
    t = time.time(); b.run(100); torch.cuda.synchronize()
    print(f"100 ms brain time took {time.time()-t:.3f}s wall")
    t = time.time(); b.run(100); torch.cuda.synchronize()
    print(f"100 ms brain time took {time.time()-t:.3f}s wall, spikes {int(b.counts.sum())}")
