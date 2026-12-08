"""
FastTrainer: the PAC-Bayes (MSTOU) training loop with the embedding extraction

PARAMETER LAYOUT
----------------
One (n, 2, dim) array:
  axis 0: flattened spatial points, row-major;
  axis 1: [mean, log_var] of the per-point Gaussian posterior;
  axis 2: flattened network weights.

USAGE
-----
    F   = load_field(grib_path, x1_lim, x2_lim)            # resident field
    emb = FastEmbedding(a, p, c, dropout, X1, X2, m_batch, val, horizon, t_size=F.shape[0])
    tr  = FastTrainer(emb, width, depth, ..., dropout_q=0.7)   # zero-masking
    out = tr.fit(F, epochs)          # out['best_params']: (n, 2, dim)
    out = tr.fit(F_host, epochs, stream=True)   # T >> 1
"""

from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
import optax

from fastembedding_MG import FastEmbedding, dropout_mask


class FastTrainer:
    def __init__(self, emb, width, depth, *, lr=5e-3, eps=3.0, delta=0.025,
                 init_mean=0.0, init_var=0.25, prior_mean=0.0, prior_var=0.1,
                 max_norm=1e5, num_prior_draws=1000, lip_seed=0, num_draws=1,
                 checkpoint=False, sample_k=None, dropout_q=None,
                 dropout_frames=True, dropout_bits=8):
        self.emb = emb
        self.sample_k = None if sample_k is None else int(sample_k)
        if self.sample_k is not None:
            assert hasattr(emb, "full_offsets"), \
                "sample_k needs the updated fast_embedding (full_offsets)"
            assert 1 <= self.sample_k <= emb.K_full, \
                f"sample_k must be in [1, emb.K_full={emb.K_full}]"
            assert dropout_q is None, \
                "sample_k (selection) and dropout_q (zero-masking) are exclusive"
        self.dropout_q = None if dropout_q is None else float(dropout_q)
        self.dropout_frames = bool(dropout_frames)   # (K, m) vs (K,) masks
        self.dropout_bits = int(dropout_bits)        # PRNG lane width (1..32)
        if self.dropout_q is not None:
            assert 0.0 < self.dropout_q <= 1.0, \
                "dropout_q (keep rate) must be in (0, 1]"
            assert 1 <= self.dropout_bits <= 32, "dropout_bits must be in [1, 32]"
        self.K = self.sample_k if self.sample_k is not None else emb.K
        self.arch = [self.K] + [width] * depth + [1]
        self.dim = 0
        self.mask = [0]
        for i in range(len(self.arch) - 1):
            self.dim += (self.arch[i] + 1) * self.arch[i + 1]
            self.mask.append(self.dim)
        self.eps = float(eps)
        self.delta_inv = 1.0 / float(delta)
        self.max_norm = float(max_norm)

        self.pi_mean = jnp.full((self.dim,), prior_mean, jnp.float32)
        self.pi_logvar = jnp.full((self.dim,), -np.log(prior_var), jnp.float32)  # verbatim: -log(prior_var)

        self.Lip = self._lip(num_prior_draws, lip_seed)
        self.num_draws = int(num_draws)                 # pathwise MC draws per point/batch
        self.checkpoint = bool(checkpoint)              # remat the risk in backward
        # gradient checkpointing for wide nets: IDENTICAL math, ~30% more
        # compute, but ~O(1) vmapped activation buffers instead of ~O(depth)
        self._risk_fn = jax.checkpoint(self._risk) if self.checkpoint else self._risk
        self.optimizer = optax.adam(lr)

        p0 = jnp.stack([jnp.full((self.dim,), init_mean, jnp.float32),
                        jnp.full((self.dim,), np.log(init_var), jnp.float32)])
        self.params0 = jnp.tile(p0, (emb.n, 1, 1))      # (n, 2, dim)

    # ------------------------------------------------------------------ net

    def _pozzo(self, w):
        return [w[self.mask[i]:self.mask[i + 1]].reshape((self.arch[i] + 1, self.arch[i + 1]))
                for i in range(len(self.arch) - 1)]

    def _forward(self, X, w):
        """
        Per-point forward pass, batched over the m cones.
        X: (K, m) -> (m,).
        """
        weights = self._pozzo(w)
        x = X                                               # (K, m)
        for el in weights[:-1]:
            x = el[:-1, :].T @ x + el[-1, :][:, None]       # (out, m) + bias
            x = jnp.maximum(x, 0.0)                         
        out = weights[-1][:-1, :].T @ x                     
        return out.reshape(-1)                              # (m,)

    def _risk(self, X, Y, w):
        """Truncated-abs empirical risk."""
        l = jnp.abs(self._forward(X, w) - Y)
        l = jnp.where(l <= self.eps, l, self.eps)
        return jnp.mean(l)

    # ------------------------------------------------------- PAC-Bayes terms

    def _kl(self, p):
        """KL(rho || pi) for diagonal Gaussians."""
        diff = self.pi_mean - p[0]
        kl = jnp.sum(jnp.exp(p[1] - self.pi_logvar) - 1.0)
        kl = kl + jnp.dot(diff, jnp.exp(-self.pi_logvar) * diff)
        kl = kl + jnp.sum(self.pi_logvar) - jnp.sum(p[1])
        return kl / 2.0

    def _pac(self, p, m):
        """Linearised PAC objective."""
        kl = self._kl(p)
        return kl / jnp.sqrt(m) + jnp.sqrt(
            self.eps * self.delta_inv * (self.Lip * self.K + 1.0) * 2.0 * kl / m)

    def _pac_bound(self, p, m):
        """Monitoring bound."""
        kl = self._kl(p)
        theta = self.Lip * self.K + 1.0
        bb = 2.0 * jnp.log(self.delta_inv) / jnp.sqrt(m) 
            #+ 0.5 * self.eps ** 2 / jnp.sqrt(m)
        bb += kl / jnp.sqrt(m) + jnp.sqrt((theta / m) * kl * 2.0)
        return bb

    def pac_bound(self, params, m):
        """Per-point pacBound over all points: (n, 2, dim) -> (n,)."""
        return jax.vmap(lambda p: self._pac_bound(p, m))(params)

    def _lip(self, n_draws, seed):
        """Lipschitz estimate."""
        def naive(w):
            prod = 1.0
            for el in self._pozzo(w):
                prod = prod * jnp.linalg.norm(el[:-1, :], ord=1)
            return prod
        key = jax.random.PRNGKey(seed)
        draws = jax.random.normal(key, (n_draws, self.dim)) \
            * jnp.exp(self.pi_logvar / 2.0) + self.pi_mean
        return jnp.mean(jax.vmap(naive)(draws))

    # ------------------------------------------------------------ one step

    def _point_grads(self, p, X, Y, key, m):
        """
        Per-point gradients + diagnostics.  p: (2, dim), X: (K, m), Y: (m,).
        Returns (updates, flag, risk_value, pac_value).  Pathwise gradient of
        E[risk] estimated with self.num_draws reparameterized posterior draw.
        """
        pac_val = self._pac(p, m)
        g_pac = jax.grad(lambda q: self._pac(q, m))(p)          # (2, dim)
        nrm = jnp.linalg.norm(g_pac)                            # Frobenius
        scale = jnp.where(nrm < self.max_norm, 1.0, self.max_norm / nrm)
        g_pac = g_pac * scale

        # pathwise (reparameterized) gradient of the risk, R draws via scan
        R = self.num_draws
        half = jnp.exp(p[1] / 2.0)                              # posterior std
        def draw(carry, k):
            eps = jax.random.normal(k, (self.dim,))
            w = p[0] + half * eps
            r, dw = jax.value_and_grad(lambda wt: self._risk_fn(X, Y, wt))(w)
            return (carry[0] + dw,
                    carry[1] + dw * eps * half / 2.0,           # d/d log_var chain rule
                    carry[2] + r), None
        zeros = jnp.zeros((self.dim,), dtype=p.dtype)
        (sum_dw, sum_glog, sum_r), _ = jax.lax.scan(
            draw, (zeros, zeros, jnp.zeros((), dtype=p.dtype)),
            jax.random.split(key, R))
        risk_val = sum_r / R                                    # posterior-predictive MC risk
        g_jest = jnp.stack([sum_dw, sum_glog]) * (scale / R)

        u = g_pac + g_jest
        flag = (jnp.sum(jnp.isnan(u)) < 1).astype(jnp.int8)     # NaN in ANY draw flags the point
        u = jnp.nan_to_num(u, nan=0.0)
        return u, flag, risk_val, pac_val

    def _point_grads_masked(self, p, F, t_ends, t_lo, cx1, cx2, Y, key, m, masks):
        pac_val = self._pac(p, m)
        g_pac = jax.grad(lambda q: self._pac(q, m))(p)          # (2, dim)
        nrm = jnp.linalg.norm(g_pac)                            # Frobenius, as the original
        scale = jnp.where(nrm < self.max_norm, 1.0, self.max_norm / nrm)
        g_pac = g_pac * scale

        R = masks.shape[0]
        half = jnp.exp(p[1] / 2.0)                              # posterior std (hoisted)
        def draw(carry, xz):
            k_i, mask = xz                           
            dts, dvs, dus = mask[:, 0], mask[:, 1], mask[:, 2]
            idt = t_ends[None, :] - t_lo + dts[:, None]          # (k, m)
            id1 = jnp.broadcast_to((cx1 + dvs)[:, None], idt.shape)  # (k, m)
            id2 = jnp.broadcast_to((cx2 + dus)[:, None], idt.shape)  # (k, m)
            X = F[idt, id1, id2]                                # (k, m)
            eps = jax.random.normal(k_i, (self.dim,))
            w = p[0] + half * eps
            r, dw = jax.value_and_grad(lambda wt: self._risk_fn(X, Y, wt))(w)
            return (carry[0] + dw,
                    carry[1] + dw * eps * half / 2.0,           # d/d log_var chain rule
                    carry[2] + r), None
        zeros = jnp.zeros((self.dim,), dtype=p.dtype)
        (sum_dw, sum_glog, sum_r), _ = jax.lax.scan(
            draw, (zeros, zeros, jnp.zeros((), dtype=p.dtype)),
            (jax.random.split(key, R), masks))
        risk_val = sum_r / R                                    # mask-marginal MC risk
        g_jest = jnp.stack([sum_dw, sum_glog]) * (scale / R)

        u = g_pac + g_jest
        flag = (jnp.sum(jnp.isnan(u)) < 1).astype(jnp.int8)     # NaN in ANY draw flags the point
        u = jnp.nan_to_num(u, nan=0.0)
        return u, flag, risk_val, pac_val

    def _point_grads_dropout(self, p, X, Y, key, m):
        pac_val = self._pac(p, m)
        g_pac = jax.grad(lambda q: self._pac(q, m))(p)          # (2, dim)
        nrm = jnp.linalg.norm(g_pac)                            # Frobenius, as the original
        scale = jnp.where(nrm < self.max_norm, 1.0, self.max_norm / nrm)
        g_pac = g_pac * scale

        R = self.num_draws
        half = jnp.exp(p[1] / 2.0)                              # posterior std (hoisted)
        def draw(carry, k):
            eps = jax.random.normal(k, (self.dim,))
            mask = dropout_mask(k, self.dropout_q, self.K, m,
                                self.dropout_frames, self.dropout_bits)
            Xr = X * mask if self.dropout_frames else X * mask[:, None]
            w = p[0] + half * eps
            r, dw = jax.value_and_grad(lambda wt: self._risk_fn(Xr, Y, wt))(w)
            return (carry[0] + dw,
                    carry[1] + dw * eps * half / 2.0,           # d/d log_var chain rule
                    carry[2] + r), None
        zeros = jnp.zeros((self.dim,), dtype=p.dtype)
        (sum_dw, sum_glog, sum_r), _ = jax.lax.scan(
            draw, (zeros, zeros, jnp.zeros((), dtype=p.dtype)),
            jax.random.split(key, R))
        risk_val = sum_r / R                                    # mask-marginal MC risk
        g_jest = jnp.stack([sum_dw, sum_glog]) * (scale / R)

        u = g_pac + g_jest
        flag = (jnp.sum(jnp.isnan(u)) < 1).astype(jnp.int8)     # NaN in ANY draw flags the point
        u = jnp.nan_to_num(u, nan=0.0)
        return u, flag, risk_val, pac_val

    @partial(jax.jit, static_argnums=(0,))
    def train_step(self, params, opt_state, F, t_ends, key, t_lo=0):
        m = t_ends.shape[0]
        if self.sample_k is not None:
            key_mask, key_pt = jax.random.split(key)           # independent streams
            mask_keys = jax.random.split(key_mask, self.num_draws)
            masks = jax.vmap(lambda k: self.emb.sample_offsets(k, self.sample_k))(mask_keys)
            Y = F[t_ends - t_lo,                              # targets: mask-independent
                  self.emb.r1 + self.emb.cs1:self.emb.r1 + self.emb.cs1 + self.emb.n1,
                  self.emb.r2 + self.emb.cs2:self.emb.r2 + self.emb.cs2 + self.emb.n2]
            Y = jnp.transpose(Y, (1, 2, 0)).reshape(self.emb.n, m)
            pt = jnp.arange(self.emb.n)
            c1 = self.emb.r1 + self.emb.cs1 + pt // self.emb.n2  # cone centres per point
            c2 = self.emb.r2 + self.emb.cs2 + pt % self.emb.n2
            keys = jax.random.split(key_pt, self.emb.n)
            ups, flags, risks, pacs = jax.vmap(
                lambda p, a1, a2, y, k: self._point_grads_masked(
                    p, F, t_ends, t_lo, a1, a2, y, k, m, masks))(
                    params, c1, c2, Y, keys)
        elif self.dropout_q is not None:
            batch = self.emb.batch(F, t_ends, t_lo)            # FULL-lattice batch
            X, Y = batch[:, :-1, :], batch[:, -1, :]
            keys = jax.random.split(key, self.emb.n)
            ups, flags, risks, pacs = jax.vmap(
                lambda p, x, y, k: self._point_grads_dropout(p, x, y, k, m))(
                    params, X, Y, keys)
        else:
            batch = self.emb.batch(F, t_ends, t_lo)            # (n, K+1, m)
            X, Y = batch[:, :-1, :], batch[:, -1, :]
            keys = jax.random.split(key, self.emb.n)
            ups, flags, risks, pacs = jax.vmap(
                lambda p, x, y, k: self._point_grads(p, x, y, k, m))(params, X, Y, keys)
        ups, opt_state = self.optimizer.update(ups, opt_state, params)
        params = optax.apply_updates(params, ups)
        return params, opt_state, risks, pacs, flags

    # ------------------------------------------------------------ the loop

    def fit(self, F, epochs, *, seed=0, verbose=True, stream=False):
        params = self.params0
        opt_state = self.optimizer.init(params)
        key0 = jax.random.PRNGKey(seed)
        m = int(self.emb.train_ends.shape[1])
        if stream:
            Fs = np.asarray(F)                             # host view, no GPU residency#
            bounds = [self.emb.window_bounds(self.emb.train_ends[b])
                      for b in range(self.emb.nb)]
            W = max(hi - lo + 1 for lo, hi in bounds)     # uniform -> one compile
            buf = np.zeros((W,) + Fs.shape[1:], dtype=np.float32)
        history = {"risk": [], "pac": [], "bound": [], "err": [], "nan_points": []}
        best_err, best_params, best_epoch = np.inf, params, 0
        step = 0
        for epoch in range(1, epochs + 1):
            risks, pacs, nan_pts = [], [], 0
            for b in range(self.emb.nb):
                key = jax.random.fold_in(key0, step)
                step += 1
                if stream:
                    lo, hi = bounds[b]
                    buf[:hi - lo + 1] = Fs[lo:hi + 1]      # window; tail never read
                    F_arg, t_lo = buf, int(lo)
                else:
                    F_arg, t_lo = F, 0
                params, opt_state, r, p, flags = self.train_step(
                    params, opt_state, F_arg, self.emb.train_ends[b], key, t_lo)
                risks.append(float(np.mean(np.asarray(r))))
                pacs.append(float(np.mean(np.asarray(p))))
                nan_pts += int(np.sum(np.asarray(flags) == 0))
            bound = np.asarray(self.pac_bound(params, m))
            err = float(np.mean(risks) + np.mean(bound))
            history["risk"].append(float(np.mean(risks)))
            history["pac"].append(float(np.mean(pacs)))
            history["bound"].append(float(np.mean(bound)))
            history["err"].append(err)
            history["nan_points"].append(nan_pts)
            if err < best_err:
                best_err, best_params, best_epoch = err, params, epoch
            if verbose:
                print(f"epoch {epoch:3d}  risk {np.mean(risks):.4f}  "
                      f"pac {np.mean(pacs):.4f}  bound {np.mean(bound):.4f}  "
                      f"err {err:.4f}  nan {nan_pts}")
        return {"params": params, "best_params": best_params,
                "best_epoch": best_epoch, "Lip": float(self.Lip),
                "history": history}
