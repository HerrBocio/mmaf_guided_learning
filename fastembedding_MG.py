"""

LAYOUT (identical to post-reshard clean_data)
----------------------------------------------
batch(F, t_ends) -> (n, K+1, m):
  axis 0 : points, row-major over the n1 x n2 centres (x1-major), centre of
           point (i1, i2) is grid position (r + i1, r + i2)
  axis 1 : features - K cone cells in the original cone_shift order
           (t = p-1..0, u = x2 offset outer ascending, v = x1 offset inner
           ascending), target b LAST (as in emb = vstack([A^T, b]))
  axis 2 : cones, in the given t_ends order (descending for train/test)
model input size is K (= inp_size); dropout only sets the STRIDE of the
cone-cell lattice - the offsets step by it, in grid units.


USAGE
-----
    F   = load_field(grib_path, emb_x1_lim, emb_x2_lim)   # resident (T, X1, X2)
    emb = FastEmbedding(a, p, c, dropout, X1, X2, m_batch, val, horizon, t_size=F.shape[0])
    for b in range(emb.nb):                    # train batches
        batch = emb.batch(F, emb.train_ends[b])         # (n, K+1, m), jitted
    test = emb.batch(F, emb.test_ends)                  # (n, K+1, horizon)
    # random cell dropout 
    # any k <= K_full valid, model inp_size becomes k
    offs = emb.sample_offsets(jax.random.PRNGKey(42), 9)   # (9, 3) cells
    batch = emb.batch(F, emb.train_ends[b], 0, offs)       # (n, k+1, m)
    grid = preds_to_grid(preds, emb, X1, X2)            # heatmap, NaN border
    # streaming mode (T>>1): keep F on the HOST and copy only the per-batch
    lo, hi = emb.window_bounds(emb.train_ends[b])      
    F_win = jnp.asarray(F_host[lo:hi + 1])              # F_win[0] is time lo
    batch = emb.batch(F_win, emb.train_ends[b], int(lo))
"""

from functools import partial

import numpy as np
import jax
import jax.numpy as jnp


def cone_offsets(c, p, dropout):
    """Cone offsets, hoisted from Embedding.get_cone_shiftJ_3d.

    Row order preserved exactly: t = p-1 .. 0 (block dt = -(t+1) first for
    larger t), u = x2 offset ascending (outer), v = x1 offset ascending
    (inner, sin-shrunk range).  Returned as FULL-coordinate offsets
    (dt, dx1, dx2) = (-(t+1), v, u): the offsets are GRID-UNIT values that
    already STEP BY dropout (the resampling stride) - they must NOT be
    scaled by it.  The loop bound floor(c*(t+1)) is the grid-unit radius,
    so |v|, |u| <= r always holds and the r-border is respected for any
    dropout that divides r (the original *d-in-decimated-index path is
    NOT reproduced - see module docstring).
    """
    rows = []
    for t in range(p - 1, -1, -1):
        R = int(np.floor(c * (t + 1)))
        for u in range(-R, R + 1, dropout):
            V = int(np.floor(c * (t + 1) * np.sin(np.arccos(abs(u) / (c * (t + 1))))))
            for v in range(-V, V + 1, dropout):
                rows.append((-(t + 1), v, u))
    return rows

def cone_offsets_2D(c, p, dropout):
    """Cone offsets.
    Returns as FULL-coordinate offsets (dt, dx1, dx2) = (-(t+1), v, u).
    The loop bound floor(c*(t+1)) is the grid-unit radius,
    so |v|, |u| <= r always holds and the r-border is respected for any
    dropout that divides r.
    """
    rows = []
    for t in range(p - 1, -1, -1):
        R = int(np.floor(c * (t + 1)))
        for u in range(-R, R + 1, dropout):
           rows.append((-(t + 1), u))
    return rows



def cone_ends(size, manual_a, p):
    """Cone-end positions within a window of length `size`"""
    if size % manual_a == 0:
        return list(range(size - 1, 0, -manual_a))          # flip branch
    r0 = (size - 1) % manual_a
    start = r0 + (manual_a if r0 < p else 0)
    return list(range(start, size, manual_a))



_DROPOUT_TAG = 777      # fold-in tag: separates the mask RNG stream from the
                        # weight-noise stream derived from the same draw key


def packed_bernoulli(key, q, shape, bits=8):
    shape = tuple(int(s) for s in shape)
    b = int(bits)
    assert 1 <= b <= 32, "bits must be in [1, 32]"
    q = float(q)
    if q >= 1.0:
        return jnp.ones(shape, jnp.bool_)
    if q <= 0.0:
        return jnp.zeros(shape, jnp.bool_)
    lanes = 32 // b
    n_elem = 1
    for s in shape:
        n_elem *= s
    n_words = -(-n_elem // lanes)                      # ceil; tail lanes drop
    thr = jnp.uint32(int(q * (2 ** b)))                # static threshold
    words = jax.random.bits(key, (n_words,), dtype=jnp.uint32)
    shifts = jnp.arange(lanes, dtype=jnp.uint32) * jnp.uint32(b)
    flat = (((words[:, None] >> shifts) & jnp.uint32(2 ** b - 1)) < thr).reshape(-1)
    return flat[:n_elem].reshape(shape)


def dropout_mask(key, q, K, m, frames=True, bits=8):
    return packed_bernoulli(jax.random.fold_in(key, _DROPOUT_TAG), q,
                            (K, m) if frames else (K,), bits)



# ----------------------------------------------------------------------------
# embedding
# ----------------------------------------------------------------------------

class FastEmbedding:
    def __init__(self, a, p, c, dropout, x1_size, x2_size,
                 m_batch, val_start_idx, horizon, t_size=None, train=True):
        assert a >= p + 1, "a < p+1 changes the original windowing; not supported"
        self.a, self.p, self.c, self.dropout = a, p, c, dropout
        self.m_batch, self.val_start_idx, self.horizon = m_batch, val_start_idx, horizon

        self.r1 = int(np.floor(p * c)) if x1_size>1 else 0                    # border width
        self.r2 = int(np.floor(p * c)) if x2_size>1 else 0 
        # original cone-centre convention x = (p*c)//dropout, in full coords
        self.cs1 = (int((p * c) // dropout) * dropout - self.r1) if x1_size>1 else 0  # 0 when r % dropout == 0
        self.cs2 = (int((p * c) // dropout) * dropout - self.r2) if x2_size>1 else 0  # 0 when r % dropout == 0
        self.n1 = x1_size - 2 * self.r1
        self.n2 = x2_size - 2 * self.r2
        self.n = (self.n1*(x1_size>1) + 1*(x1_size<=1)) * (self.n2*(x2_size>1) + 1*(x2_size<=1))

        if x1_size <= 1 or x2_size <= 1:
            # degenerate spatial axis: 2D cone (t, 1, x2) or (t, x1, 1),
            # lifted to (dt, dx1, dx2) with the trivial axis pinned at 0
            if x1_size <= 1 and x2_size <= 1:      # both trivial: time axis only
                lift = lambda rows: [(dt, 0, 0) for dt, u in rows if u == 0]
            elif x1_size <= 1:                     # (t, 1, x2)
                lift = lambda rows: [(dt, 0, u) for dt, u in rows]
            else:                                  # (t, x1, 1)
                lift = lambda rows: [(dt, u, 0) for dt, u in rows]
            self.offsets = lift(cone_offsets_2D(c, p, dropout))
            
            self.full_offsets = lift(cone_offsets_2D(c, p, 1))
        else:
            self.offsets = cone_offsets(c, p, dropout)
            self.full_offsets = cone_offsets(c, p, 1)
        self.K = len(self.offsets)

        # FULL cone lattice (dropout = 1 cells): the population for RANDOM
        # cell subsampling (sample_offsets) - the original intent behind
        # `dropout`.  Constructor dropout only fixes the deterministic
        # strided subset used by batch() when offsets = None.
        self.K_full = len(self.full_offsets)
        assert all(abs(dv) <= self.r1 and abs(du) <= self.r2
                   for _, dv, du in self.full_offsets), \
            "full-lattice cells exceed the r-border; sampling unavailable"

        # slice bounds must stay inside the field for every offset
        dv_min = min(dv for _, dv, _ in self.offsets)
        dv_max = max(dv for _, dv, _ in self.offsets)
        du_min = min(du for _, _, du in self.offsets)
        du_max = max(du for _, _, du in self.offsets)
        assert self.r1 + self.cs1 + dv_min >= 0 and self.r1 + self.cs1 + dv_max + self.n1 <= x1_size, \
            "cone x1 offsets exceed the r-border; dropout must divide r (c, p too small for it)"
        assert self.r2 + self.cs2 + du_min >= 0 and self.r2 + self.cs2 + du_max + self.n2 <= x2_size, \
            "cone x2 offsets exceed the r-border; dropout must divide r (c, p too small for it)"

        # test cones: window ends, descending
        k = np.arange(horizon)
        self.test_ends = jnp.asarray((val_start_idx + a * k + (a - 1))[::-1].copy())
        if train:
            drop = a - p - 1
            base = (val_start_idx % a) + drop * a + p      # first train cone end
            self.nb = (val_start_idx // a) // m_batch      # as in the original
            i = np.arange(self.nb * m_batch)
            ends = base + (p + 1) * i                       # ascending
            assert ends.max() < val_start_idx, "train cone ends exceed the training window"
            self.train_ends = jnp.asarray(ends.reshape(self.nb, m_batch)[:, ::-1].copy())
        else:
            self.nb = 0
            self.train_ends = jnp.zeros((0, m_batch), jnp.int32)
        if t_size is not None:
            assert int(self.test_ends[0]) < t_size, "test cone ends exceed the field length"
            if train:
                assert int(self.train_ends[0, 0]) < t_size, \
                    "train cone ends exceed the field length"

    @partial(jax.jit, static_argnums=(0,))
    def batch(self, F, t_ends, t_lo=0, offsets=None):
        """
        Field (or field WINDOW) F (W, X1, X2) + cone ends
        t_ends (m,)  ->  (n, K+1, m) embedding with the original layout.
        t_lo is the ABSOLUTE time of F[0]: pass 0 (or omit) with the full
        resident field, or the window start from window_bounds with a copied
        window slice (streaming mode - the gather is re-based on t_lo).
        offsets=None uses the constructor's (strided) cone lattice via static
        slices.
        """
        m = t_ends.shape[0]
        if offsets is None:
            xs = []
            for (dt, dv, du) in self.offsets:                   
                lo1 = self.r1 + self.cs1 + dv 
                lo2 = self.r2 + self.cs2 + du
                xs.append(F[t_ends - t_lo + dt, lo1:lo1 + ((self.n1)*(self.n1>0)+1*(self.n1==0)), lo2:lo2 + ((self.n2)*(self.n2>0)+1*(self.n2==0))])  # (m, n1, n2)
            X = jnp.stack(xs)                                   # (K, m, n1, n2)
            X = jnp.transpose(X, (2, 3, 0, 1)).reshape(self.n, self.K, m)        # (n, K, m)
        else:
            dts, dvs, dus = offsets[:, 0], offsets[:, 1], offsets[:, 2]          # (k,)
            pt = jnp.arange(self.n)
            c1 = self.r1 + self.cs1 + pt // self.n2               # cone centre x1 per point
            c2 = self.r2 + self.cs2 + pt % self.n2               # cone centre x2 per point
            idt = t_ends[None, None, :] - t_lo + dts[None, :, None]  # (1, k, m)
            idt = jnp.broadcast_to(idt, (self.n, len(dts), m))         # (n, k, m)
            id1 = c1[:, None, None] + dvs[None, :, None]                 # (n, k, 1)
            id1 = jnp.broadcast_to(id1, (self.n, len(dvs), m))        # (n, k, m)
            id2 = c2[:, None, None] + dus[None, :, None]                 # (n, k, 1)
            id2 = jnp.broadcast_to(id2, (self.n, len(dus), m))        # (n, k, m)
            X = F[idt, id1, id2]                                # gather -> (n, k, m)
        Y = F[t_ends - t_lo,
              self.r1 + self.cs1:self.r1 + self.cs1 + ((self.n1)*(self.n1>0)+1*(self.n1==0)),
              self.r2 + self.cs2:self.r2 + self.cs2 + ((self.n2)*(self.n2>0)+1*(self.n2==0))]                  # (m, n1, n2)
        Y = jnp.transpose(Y, (1, 2, 0)).reshape(self.n, 1, m)                # (n, 1, m)
        return jnp.concatenate([X, Y], axis=1)                              # (n, K+1, m)

    def sample_offsets(self, key, k, keep_axis=False):
        full = self.full_offsets
        if keep_axis:
            axis = [i for i, o in enumerate(full) if o[1] == 0 and o[2] == 0]
            assert len(axis) == self.p, "axis cells not found - geometry mismatch"
            rest = [i for i in range(len(full)) if i not in set(axis)]
            assert self.p <= k <= len(full), f"k must be in [{self.p}, {len(full)}]"
            draw = jax.random.choice(key, jnp.asarray(rest), (k - self.p,),
                                     replace=False)
            idx = jnp.sort(jnp.concatenate([jnp.asarray(axis), draw]))
        else:
            assert 1 <= k <= len(full), f"k must be in [1, {len(full)}]"
            idx = jnp.sort(jax.random.choice(key, len(full), (k,), replace=False))
        return jnp.asarray(full, jnp.int32)[idx]

    def window_bounds(self, t_ends):
        t = np.asarray(t_ends)
        dts = [dt for dt, _, _ in self.offsets] + [0]      # +0: the target row
        lo, hi = int(t.min() + min(dts)), int(t.max() + max(dts))
        assert lo >= 0, "streaming window starts before the field"
        return lo, hi


# ----------------------------------------------------------------------------
# I/O helpers
# ----------------------------------------------------------------------------

def load_field(grib_path, x1_lim, x2_lim, lat0= 50, lon0=50):
    """Loads the spatial window (T, x1_lim, x2_lim)."""
    import xarray as xr
    ds = xr.open_dataset(grib_path+'_piecewise_detrended.grib')
    da = ds["t2m"].isel(latitude=slice(lat0 - ((x1_lim>0)*x1_lim + (x1_lim==0)*1)//2,lat0 + ((x1_lim>0)*x1_lim + (x1_lim==0)*1+1) // 2),
                        longitude=slice(lon0 -  ((x2_lim>0)*x2_lim + (x2_lim==0)*1) // 2, lon0 + ((x2_lim>0)*x2_lim + (x2_lim==0)*1 +1) // 2))
    print(da)
    
    F = jnp.asarray(da.values, dtype=jnp.float32)
    ds.close()
    return F


def preds_to_grid(preds, emb, x1_size, x2_size):
    preds = np.asarray(preds) 
    inner = preds.reshape(emb.n1*(emb.n1>0)+1*(emb.n1==0), emb.n2*(emb.n2>0)+1*(emb.n2==0), *preds.shape[1:])
    grid = np.full((x1_size, x2_size, *preds.shape[1:]), np.nan, dtype=inner.dtype)
    grid[emb.r1:emb.r1 + emb.n1*(emb.n1>0)+1*(emb.n1==0), emb.r2:emb.r2 + emb.n2*(emb.n2>0)+1*(emb.n2==0)] = inner
    return grid

