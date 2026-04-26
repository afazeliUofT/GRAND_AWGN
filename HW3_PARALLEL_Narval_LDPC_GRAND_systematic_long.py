### CELL number 1 ###
import os

try:
    from numba import set_num_threads, get_num_threads
    _NUMBA_THREADING_AVAILABLE = True
except ImportError:
    set_num_threads = None
    get_num_threads = None
    _NUMBA_THREADING_AVAILABLE = False


def _detect_num_threads():
    """
    Detect a reasonable number of CPU threads to use on this node.

    Priority (from most to least authoritative):

      0) LDPC_GRAND_NUM_THREADS  (explicit override for this script)
      1) SLURM_CPUS_PER_TASK     (set by Slurm when you use --cpus-per-task)
      2) NUMBA_NUM_THREADS       (Numba's own override if you set it)
      3) multiprocessing.cpu_count()  (what the OS reports as available)
      4) OMP_NUM_THREADS         (used only as a last resort)

    Rationale:
      - On Narval your job stats show ~11× wall‑clock CPU usage over 3.25 h
        (≈17% of 64 cores), which strongly suggests that OMP_NUM_THREADS is
        limiting Numba to ~11 threads even though you requested 64 cores.
      - By making OMP_NUM_THREADS the *last* fallback, and preferring Slurm /
        Numba / cpu_count, we let the job actually use the full core allocation.
    """

    # 0) Explicit override for this script
    env_val = os.environ.get("LDPC_GRAND_NUM_THREADS")
    if env_val:
        try:
            n = int(env_val)
            if n > 0:
                return n
        except ValueError:
            pass  # fall through to the other heuristics

    # 1) Slurm hint: CPUs per task
    env_val = os.environ.get("SLURM_CPUS_PER_TASK")
    if env_val:
        try:
            n = int(env_val)
            if n > 0:
                return n
        except ValueError:
            pass

    # 2) Numba-specific override
    env_val = os.environ.get("NUMBA_NUM_THREADS")
    if env_val:
        try:
            n = int(env_val)
            if n > 0:
                return n
        except ValueError:
            pass

    # 3) What the OS / cgroup says is available to this process
    try:
        import multiprocessing
        n = multiprocessing.cpu_count()
        if n > 0:
            return n
    except Exception:
        pass

    # 4) As a *last resort*, honour OMP_NUM_THREADS
    env_val = os.environ.get("OMP_NUM_THREADS")
    if env_val:
        try:
            n = int(env_val)
            if n > 0:
                return n
        except ValueError:
            pass

    # Fallback if everything else fails
    return 1


# Global thread budget seen by the rest of the script
NUMBA_THREADS = _detect_num_threads()

if _NUMBA_THREADING_AVAILABLE:
    try:
        set_num_threads(NUMBA_THREADS)
    except Exception:
        pass

    try:
        current = get_num_threads()
    except Exception:
        current = NUMBA_THREADS

    print(f"Numba threads: {current}")
else:
    print("Numba not available; using default threading.")



# %%
### CELL number 2 ###
import sys
import platform
import datetime
import os
import time  # NEW: for latency measurements

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from functools import partial

import numpy as np

# Numba for JIT acceleration
try:
    import numba as nb
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    nb = None
    njit = None
    prange = range
    NUMBA_AVAILABLE = False

# Joblib for potential multiprocessing (kept for compatibility)
try:
    from joblib import Parallel, delayed
    JOBLIB_AVAILABLE = True
except ImportError:
    Parallel = None
    delayed = None
    JOBLIB_AVAILABLE = False


# %%
### CELL number 3 ###
@dataclass
class CodeConfig:
    """Static information about the code itself."""
    code_name: str
    N: int          # codeword length
    K: int          # information length
    rate: float
    H_path: Optional[str] = None  # where parity-check matrix will live

    # Tanner-graph neighbourhoods for checks and variables
    checks_to_vars: Optional[List[np.ndarray]] = field(default=None, repr=False)
    vars_to_checks: Optional[List[np.ndarray]] = field(default=None, repr=False)

    # NEW: for each variable, position of that variable inside each neighbouring check
    # var_to_checks_edge_pos[v][k] = local edge index e such that
    #   checks_to_vars[ vars_to_checks[v][k] ][ e ] == v
    var_to_checks_edge_pos: Optional[List[np.ndarray]] = field(default=None, repr=False)


@dataclass
class InterleaverConfig:
    """Bit-level interleaver/de-interleaver description."""
    name: str                   # e.g. "identity", "random"
    pattern: np.ndarray         # permutation of [0..N-1]
    inverse_pattern: np.ndarray # inverse permutation


@dataclass
class ChannelConfig:
    """Channel model configuration."""
    name: str    # "AWGN" or "block_fading_rayleigh" later
    snr_db: float




# %%
### CELL number 4 ###
@dataclass
class SimulationConfig:
    """Global config for a simulation run."""
    code: CodeConfig
    channel: ChannelConfig
    interleaver: InterleaverConfig
    rng_seed_global: int
    # Minor suggestion applied: snapshot iterations prepared from day one
    snapshot_iters: List[int] = field(default_factory=lambda: [4, 8, 12, 40])


@dataclass
class FrameLog:
    """
    Per-frame log. 
    We define all fields we know we’ll need later so we don't have to change this structure.
    """
    frame_id: int
    rng_seed_frame: int

    # --- Encoder / input ---
    u_bits: np.ndarray                  # length K
    c_bits: np.ndarray                  # length N (pre-interleaver)
    interleaver_pattern: np.ndarray     # length N
    deinterleaver_pattern: np.ndarray   # length N

    # --- Channel ---
    s_symbols: np.ndarray               # BPSK symbols actually sent (interleaver order)
    y_channel: np.ndarray               # received samples (interleaver order)
    y_received: np.ndarray              # deinterleaved samples (decoder input)
    channel_realization: Dict[str, np.ndarray]

    # --- Decoder outputs (to be filled later) ---
    dec_success: Optional[bool] = None
    iter_used: Optional[int] = None
    hard_bits_final: Optional[np.ndarray] = None
    llr_final: Optional[np.ndarray] = None
    syndrome_final: Optional[np.ndarray] = None

    # Explicit error positions for analysis
    error_positions_final: Optional[np.ndarray] = None

    # NEW: per-iteration snapshots for GRAND experiments
    # snapshots["llr"][it]       -> LLRs at iteration it
    # snapshots["hard_bits"][it] -> hard bits at iteration it
    # snapshots["syndrome"][it]  -> syndrome at iteration it
    snapshots: Dict[str, Dict[int, np.ndarray]] = field(default_factory=dict)




# %%
### CELL number 5 ###
def create_identity_interleaver(N: int) -> InterleaverConfig:
    """Identity interleaver: useful as a default, and keeps the API general."""
    pattern = np.arange(N, dtype=np.int64)
    inverse_pattern = np.argsort(pattern)  # for identity this is the same array
    return InterleaverConfig(name="identity", pattern=pattern, inverse_pattern=inverse_pattern)


def create_interleaver_from_pattern(pattern: np.ndarray,
                                    name: str = "custom") -> InterleaverConfig:
    """
    Create a general interleaver from an arbitrary permutation of [0..N-1].

    pattern: 1D array of length N containing a permutation of 0..N-1.
    """
    pattern = np.asarray(pattern, dtype=np.int64)
    if pattern.ndim != 1:
        raise ValueError("Interleaver pattern must be a 1D array")

    N = pattern.size
    # Basic sanity: pattern must be a permutation of 0..N-1
    if np.unique(pattern).size != N or pattern.min() != 0 or pattern.max() != N - 1:
        raise ValueError("Interleaver pattern must be a permutation of 0..N-1")

    # Build inverse permutation explicitly
    inverse_pattern = np.empty_like(pattern)
    inverse_pattern[pattern] = np.arange(N, dtype=np.int64)

    return InterleaverConfig(name=name, pattern=pattern, inverse_pattern=inverse_pattern)


def interleave(bits: np.ndarray, ilv: InterleaverConfig) -> np.ndarray:
    return bits[ilv.pattern]


def deinterleave(bits: np.ndarray, ilv: InterleaverConfig) -> np.ndarray:
    return bits[ilv.inverse_pattern]


# %%
### CELL number 6 ###
code_cfg = CodeConfig(
    code_name="5G_NR_BG1_example_N8448_R05",
    N=8448,
    K=4224,
    rate=0.5,
    H_path=None  # will be filled when we load or generate H
)

# ===== Choose interleaver here =====

# --- Option A: identity (for reference, CURRENT behavior) ---
# interleaver_cfg = create_identity_interleaver(code_cfg.N)

# --- Option B: realistic random interleaver (non-identity, reproducible) ---
rng_ilv = np.random.default_rng(2025)             # fixed seed → reproducible pattern
custom_pattern = rng_ilv.permutation(code_cfg.N)  # permutation of [0..N-1]

interleaver_cfg = create_interleaver_from_pattern(
    custom_pattern,
    name=f"random_perm_seed2025_N{code_cfg.N}"
)

# You can print a quick sanity check if you like:
print("Interleaver name:", interleaver_cfg.name)
print("First 10 pattern indices:      ", interleaver_cfg.pattern[:10])
print("First 10 inverse pattern idxs: ", interleaver_cfg.inverse_pattern[:10])

# Channel config
channel_cfg = ChannelConfig(
    name="AWGN",
    snr_db=5.0   # was 4.0 dB; now 5.0 dB
)

sim_cfg = SimulationConfig(
    code=code_cfg,
    channel=channel_cfg,
    interleaver=interleaver_cfg,
    rng_seed_global=12345,     # global reproducibility
    # IMPORTANT: include 15 so we can take a snapshot at iteration 15
    # for the LDPC(15) + GRAND experiments.
    snapshot_iters=[4, 8, 12, 15, 40]
)
snr_sweep_global = [2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.75] #################################################################################
print(sim_cfg)


### CELL number 7 ###
def run_single_frame_awgn(sim_cfg: SimulationConfig,
                          frame_id: int,
                          global_rng: np.random.Generator) -> FrameLog:
    """
    Generate one random frame with:
      - information bits (random OR all-zeros, depending on encoder_mode)
      - LDPC / placeholder 'encoder' via encode_bits_simple
      - interleaver
      - BPSK mapping
      - AWGN channel
    and return a fully populated FrameLog (decoder fields still None).
    """
    N = sim_cfg.code.N
    K = sim_cfg.code.K

    # Derive a per-frame seed from the global RNG (for reproducibility)
    rng_seed_frame = int(global_rng.integers(0, 2**32 - 1))
    rng = np.random.default_rng(rng_seed_frame)

    enc_mode = str(getattr(sim_cfg.code, "encoder_mode", "systematic")).lower()

    # --- Information bits ---
    if enc_mode == "all_zero":
        u_bits = np.zeros(K, dtype=np.uint8)
    else:
        u_bits = rng.integers(low=0, high=2, size=K, dtype=np.uint8)

    # --- LDPC / placeholder encoder (unified) ---
    # This will:
    #  - use the proper systematic LDPC encoder if code_cfg.A_sys exists, OR
    #  - output all-zero codeword if encoder_mode == "all_zero", OR
    #  - fall back to the old [u | 0] behaviour otherwise.
    c_bits = encode_bits_simple(u_bits, sim_cfg.code)

    # --- Interleaving ---
    c_int = interleave(c_bits, sim_cfg.interleaver)

    # --- BPSK mapping: 0 -> +1, 1 -> -1 ---
    s_symbols = 1.0 - 2.0 * c_int.astype(np.float64)

    # --- AWGN channel ---
    snr_linear = 10 ** (sim_cfg.channel.snr_db / 10.0)
    # Es = 1 for BPSK ±1, so N0 = 1 / snr_linear, sigma^2 = N0/2
    sigma2 = 1.0 / (2.0 * snr_linear)
    noise = rng.normal(loc=0.0, scale=np.sqrt(sigma2), size=N)
    y_channel = s_symbols + noise  # still in interleaver order

    # Deinterleave back to codeword order: this is what the decoder will eventually see
    y_received = deinterleave(y_channel, sim_cfg.interleaver)

    channel_realization = {
        "sigma2": np.array([sigma2], dtype=np.float64)
        # If you ever want to store more (e.g. fading coeffs), just add new keys here.
    }

    frame_log = FrameLog(
        frame_id=frame_id,
        rng_seed_frame=rng_seed_frame,
        u_bits=u_bits,
        c_bits=c_bits,
        interleaver_pattern=sim_cfg.interleaver.pattern,
        deinterleaver_pattern=sim_cfg.interleaver.inverse_pattern,
        s_symbols=s_symbols,
        y_channel=y_channel,
        y_received=y_received,
        channel_realization=channel_realization
    )

    return frame_log



# %%
### CELL number 8 ###
def compute_llr_bpsk_awgn(y: np.ndarray, sigma2: float) -> np.ndarray:
    """
    Compute per-bit LLRs for BPSK over AWGN:
        X in {0,1}, mapped to S in {+1,-1}, Y = S + N, N~N(0,sigma2)

    LLR = log P(Y|X=0) / P(Y|X=1) = 2*y/sigma2
    """
    return 2.0 * y / sigma2




# %%
### CELL number 9 ###
def prepare_flat_adjacency(code_cfg):
    """Convert checks_to_vars to flat CSR format for Numba."""
    M = code_cfg.M
    checks_to_vars = code_cfg.checks_to_vars

    total_edges = sum(len(cv) for cv in checks_to_vars)
    check_ptrs = np.zeros(M + 1, dtype=np.int64)
    check_indices = np.zeros(total_edges, dtype=np.int64)

    ptr = 0
    for j in range(M):
        check_ptrs[j] = ptr
        cv = checks_to_vars[j]
        check_indices[ptr:ptr + len(cv)] = cv
        ptr += len(cv)
    check_ptrs[M] = ptr

    return check_ptrs, check_indices


if NUMBA_AVAILABLE:
    @njit(parallel=True, cache=True)
    def _compute_syndrome_numba(bits, check_ptrs, check_indices, M):
        """
        Numba-accelerated syndrome computation, parallel over checks.

        For each check j:
            s[j] = XOR_{v in N(j)} bits[v]
        """
        s = np.zeros(M, dtype=np.uint8)
        for j in prange(M):
            start = check_ptrs[j]
            end = check_ptrs[j + 1]
            parity = 0
            for idx in range(start, end):
                parity ^= bits[check_indices[idx]]
            s[j] = parity
        return s


# %%
### CELL number 10 ###
def compute_syndrome_from_checks(bits: np.ndarray, code_cfg) -> np.ndarray:
    """
    Compute syndrome s = H * bits (mod 2).
    Uses Numba acceleration if available.
    """
    # Use fast path if Numba structures are prepared
    if NUMBA_AVAILABLE and hasattr(code_cfg, '_check_ptrs'):
        return _compute_syndrome_numba(
            bits,
            code_cfg._check_ptrs,
            code_cfg._check_indices,
            code_cfg.M
        )
    
    # Fallback to original
    M = code_cfg.M
    s = np.zeros(M, dtype=np.uint8)
    for j, var_indices in enumerate(code_cfg.checks_to_vars):
        if var_indices.size == 0:
            s[j] = 0
        else:
            s[j] = int(bits[var_indices].sum() % 2)
    return s

# %%
### CELL number 11 ###
import numpy as np
from typing import List

def build_systematic_ldpc_H(code_cfg: CodeConfig,
                             dv_info: int = 3,
                             dv_parity_extra: int = 1,
                             rng_seed: int = 2025) -> None:
    """
    Build a 'less easy' LDPC-style parity-check matrix for the current (N, K):

      - Let M = N - K.
      - H = [A | P], where:
          * A is M x K, sparse with dv_info ones per *information* column.
          * P is M x M, upper-triangular with:
              - 1s on the diagonal (always invertible over GF(2))
              - plus dv_parity_extra extra 1s ABOVE the diagonal in each column
                (so parity bits also have degree > 1).

    Properties:
      * rank(H) = M  => code dimension = K (with very high probability).
      * Systematic encoder: c = [u | p], with P p = A u (mod 2).
      * Variable node degrees:
          - info bits: ≈ dv_info
          - parity bits: ≥ 1 + dv_parity_extra (except maybe very first few cols)
      * Check node degrees: ≈ dv_info + (# of parity bits in each row).

    Also builds Tanner graph adjacency lists:
      - checks_to_vars[j] = array of variable indices connected to check j
      - vars_to_checks[v] = array of check indices connected to variable v
      - var_to_checks_edge_pos[v][k] = local edge index inside checks_to_vars[ vars_to_checks[v][k] ]

    NEW:
      - code_cfg.P_sys: the parity submatrix P
      - code_cfg.P_row_upper_indices: for each row i, the indices of columns k>i
        where P[i, k] = 1, used for fast back-substitution in encoding.
    """
    N, K = code_cfg.N, code_cfg.K
    M = N - K
    rng = np.random.default_rng(rng_seed)

    # ---- 1) Build sparse A for info bits ----
    A = np.zeros((M, K), dtype=np.uint8)
    for col in range(K):
        # dv_info distinct rows per info column
        rows = rng.choice(M, size=dv_info, replace=False)
        A[rows, col] = 1

    # ---- 2) Build upper-triangular P for parity bits ----
    # Start with identity (guarantees invertible, diag=1).
    P = np.eye(M, dtype=np.uint8)

    # Add extra 1s above the diagonal to increase parity column degrees.
    # For column 'col', we may add up to dv_parity_extra ones in rows < col.
    if dv_parity_extra > 0:
        for col in range(1, M):
            # how many extra ones we can place in this column (bounded by 'col')
            n_extra = min(col, dv_parity_extra)
            if n_extra == 0:
                continue
            rows = rng.choice(col, size=n_extra, replace=False)
            P[rows, col] ^= 1  # toggle bits (0->1 or 1->0, though diag never touched)

    # ---- 3) Assemble H = [A | P] ----
    H = np.concatenate([A, P], axis=1)  # shape (M, N)

    # ---- 4) Build Tanner-graph adjacency lists ----
    checks_to_vars: List[np.ndarray] = []
    vars_to_checks_lists: List[list] = [[] for _ in range(N)]
    edge_pos_lists: List[list] = [[] for _ in range(N)]

    for j in range(M):
        cols = np.flatnonzero(H[j])              # variable indices for check j
        cols_int = cols.astype(np.int32)
        checks_to_vars.append(cols_int)

        for local_e, v in enumerate(cols_int):
            vars_to_checks_lists[v].append(j)    # check index
            edge_pos_lists[v].append(local_e)    # position in checks_to_vars[j]

    vars_to_checks = [np.array(lst, dtype=np.int32) for lst in vars_to_checks_lists]
    var_to_checks_edge_pos = [np.array(lst, dtype=np.int32) for lst in edge_pos_lists]

    # ---- 5) Precompute row structure of P for back-substitution ----
    # For each row i, we want the list of columns k > i where P[i, k] = 1.
    P_row_upper_indices: List[np.ndarray] = []
    for i in range(M):
        nz = np.flatnonzero(P[i])
        nz_upper = nz[nz > i]  # strictly above diagonal
        P_row_upper_indices.append(nz_upper.astype(np.int32))

    # ---- 6) Attach to code_cfg ----
    code_cfg.M = M
    code_cfg.H = H
    code_cfg.A_sys = A                  # used by encoder
    code_cfg.P_sys = P                  # new: parity submatrix for encoder
    code_cfg.dv_info = dv_info
    code_cfg.checks_to_vars = checks_to_vars
    code_cfg.vars_to_checks = vars_to_checks
    code_cfg.var_to_checks_edge_pos = var_to_checks_edge_pos
    code_cfg.P_row_upper_indices = P_row_upper_indices

    # ---- 7) Quick stats ----
    var_degrees = np.array([len(v) for v in vars_to_checks])
    check_degrees = np.array([len(c) for c in checks_to_vars])
    parity_degrees = var_degrees[K:]  # last M columns are parity bits

    print(f"Built systematic LDPC-style H = [A | P] for code '{code_cfg.code_name}':")
    print(f" - N = {N}, K = {K}, M = {M}")
    print(f" - Info column degree target dv_info      = {dv_info}")
    print(f" - Variable degrees (all bits): min={var_degrees.min()}, "
          f"max={var_degrees.max()}, mean={var_degrees.mean():.2f}")
    print(f" - Parity column degrees:      min={parity_degrees.min()}, "
          f"max={parity_degrees.max()}, mean={parity_degrees.mean():.2f}")
    print(f" - Check degrees:              min={check_degrees.min()}, "
          f"max={check_degrees.max()}, mean={check_degrees.mean():.2f}")


### CELL number 12 ###
def prepare_code_for_fast_decoding(code_cfg) -> None:
    """
    Prepare flattened adjacency structures for Numba-accelerated decoding.

    MUST be called once after building code_cfg.checks_to_vars / vars_to_checks /
    var_to_checks_edge_pos (for any Tanner graph construction).
    """
    if not NUMBA_AVAILABLE:
        print("Numba not available - skipping fast preparation")
        return
    
    M = code_cfg.M
    N = code_cfg.N
    checks_to_vars = code_cfg.checks_to_vars
    vars_to_checks = code_cfg.vars_to_checks
    var_to_checks_edge_pos = code_cfg.var_to_checks_edge_pos
    
    # Syndrome computation structures
    check_ptrs, check_indices = prepare_flat_adjacency(code_cfg)
    code_cfg._check_ptrs = check_ptrs
    code_cfg._check_indices = check_indices
    
    # Min-sum decoder structures (CSR format)
    total_c2v = sum(len(cv) for cv in checks_to_vars)
    
    c2v_ptrs = np.zeros(M + 1, dtype=np.int32)
    c2v_indices = np.zeros(total_c2v, dtype=np.int32)
    ptr = 0
    for j in range(M):
        c2v_ptrs[j] = ptr
        cv = checks_to_vars[j]
        c2v_indices[ptr:ptr + len(cv)] = cv
        ptr += len(cv)
    c2v_ptrs[M] = ptr
    
    total_v2c = sum(len(vc) for vc in vars_to_checks)
    v2c_ptrs = np.zeros(N + 1, dtype=np.int32)
    v2c_checks = np.zeros(total_v2c, dtype=np.int32)
    v2c_edge_pos = np.zeros(total_v2c, dtype=np.int32)
    ptr = 0
    for v in range(N):
        v2c_ptrs[v] = ptr
        vc = vars_to_checks[v]
        ep = var_to_checks_edge_pos[v]
        v2c_checks[ptr:ptr + len(vc)] = vc
        v2c_edge_pos[ptr:ptr + len(ep)] = ep
        ptr += len(vc)
    v2c_ptrs[N] = ptr
    
    check_degrees = np.array([len(cv) for cv in checks_to_vars], dtype=np.int32)
    
    code_cfg._c2v_ptrs = c2v_ptrs
    code_cfg._c2v_indices = c2v_indices
    code_cfg._v2c_ptrs = v2c_ptrs
    code_cfg._v2c_checks = v2c_checks
    code_cfg._v2c_edge_pos = v2c_edge_pos
    code_cfg._check_degrees = check_degrees
    code_cfg._max_check_degree = int(check_degrees.max()) if M > 0 else 0
    
    print(f"Fast decoding structures prepared: {total_c2v} edges")


# Optional: build the legacy systematic LDPC at import-time (interactive convenience).
# On SLURM, set BUILD_DEFAULT_SYSTEMATIC_LDPC=0 to skip.
_build_default = str(os.environ.get("BUILD_DEFAULT_SYSTEMATIC_LDPC", "1")).strip().lower()
if _build_default not in ("0", "false", "no", "off"):
    build_systematic_ldpc_H(code_cfg, dv_info=3, dv_parity_extra=1, rng_seed=2025)
    code_cfg.encoder_mode = "systematic"
    prepare_code_for_fast_decoding(code_cfg)
else:
    print("[Info] BUILD_DEFAULT_SYSTEMATIC_LDPC=0 -> skipping default systematic LDPC construction.")


# %%
### CELL number 13 ###
def encode_bits_ldpc_systematic(u_bits: np.ndarray, code_cfg: CodeConfig) -> np.ndarray:
    """
    Systematic LDPC encoder for H = [A | P]:

      Given info bits u (length K) in positions [0..K-1], produce codeword
          c = [u | p]
      where
          A u + P p = 0 (mod 2)   =>   P p = A u  (mod 2),

      with:
        - A = code_cfg.A_sys, shape (M, K)
        - P = code_cfg.P_sys, shape (M, M), upper triangular with 1s on the diagonal.

    We solve P p = t over GF(2) by back-substitution, where t = A u (mod 2).
    """
    A = code_cfg.A_sys          # shape (M, K)
    P = getattr(code_cfg, "P_sys", None)
    u = u_bits.astype(np.uint8)

    # Right-hand side: t = A * u (mod 2)
    # Use int32 for dot, then reduce mod 2.
    t = (A.dot(u.astype(np.int32)) & 1).astype(np.uint8)

    # If no P_sys is present (backward compatibility), treat P as identity
    if P is None:
        p = t
    else:
        M = P.shape[0]
        p = np.zeros(M, dtype=np.uint8)

        # Precomputed from build_systematic_ldpc_H: list of columns > i where P[i,k] = 1
        upper = code_cfg.P_row_upper_indices

        # Back substitution from bottom row up (since P is upper triangular with diag=1)
        for i in range(M - 1, -1, -1):
            acc = t[i]
            # subtract (XOR) contributions from already-solved p[k], k > i
            for k in upper[i]:
                acc ^= p[k]
            # P[i,i] = 1, so p[i] = acc (mod 2)
            p[i] = acc & 1

    # Assemble full codeword in [info | parity] layout
    c = np.zeros(code_cfg.N, dtype=np.uint8)
    c[:code_cfg.K] = u_bits
    c[code_cfg.K:] = p
    return c


def sanity_check_ldpc_encoder(code_cfg: CodeConfig,
                              num_tests: int = 3,
                              rng_seed: int = 999) -> None:
    """
    Verify that our encoder and H are consistent:
      For random u_bits, H @ c_bits % 2 == 0.
    """
    rng = np.random.default_rng(rng_seed)
    H = code_cfg.H
    M, N = H.shape

    print("=== LDPC encoder vs H consistency check ===")
    for t_idx in range(num_tests):
        u = rng.integers(0, 2, size=code_cfg.K, dtype=np.uint8)
        c = encode_bits_ldpc_systematic(u, code_cfg)

        if c.shape[0] != N:
            print(f"  [Test {t_idx}] ERROR: c_bits length {c.shape[0]} != N={N}")
            continue

        syn = (H.astype(np.int32) @ c.astype(np.int32)) & 1
        syn_weight = int(syn.sum())

        print(f"  Test {t_idx}: syndrome weight = {syn_weight}")
        if syn_weight == 0:
            print("    -> OK (valid codeword)")
        else:
            print("    -> ERROR (H c != 0), something is inconsistent!")

    print("Encoder/H consistency check done.")


### CELL number 14 ###
def encode_bits_simple(u_bits: np.ndarray, code_cfg: CodeConfig) -> np.ndarray:
    """
    Unified encoder used by the simulation pipeline.

    Supported modes:
      - encoder_mode == "all_zero": always return the all-zero codeword (valid for any linear code).
      - If code_cfg.A_sys exists (LDPC-style H = [A | I]), use systematic encoding: c=[u | A u].
      - Otherwise: fall back to the old placeholder encoder that appends zeros as parity bits.

    NOTE:
      For non-systematic codes (e.g., Gallager/5G Tanner graphs), use encoder_mode="all_zero"
      to avoid building a generator matrix.
    """
    enc_mode = str(getattr(code_cfg, "encoder_mode", "systematic")).lower()
    if enc_mode == "all_zero":
        return np.zeros(code_cfg.N, dtype=np.uint8)

    if hasattr(code_cfg, "A_sys"):
        # Use our proper LDPC-style encoder
        return encode_bits_ldpc_systematic(u_bits, code_cfg)

    # Fallback: old behaviour (u | zeros)
    N, K = code_cfg.N, code_cfg.K
    c_bits = np.zeros(N, dtype=np.uint8)
    c_bits[:K] = u_bits
    return c_bits




# %%
### CELL number 15 ###
@dataclass
class DecoderConfig:
    """Config for LDPC min-sum / normalized min-sum decoder."""
    max_iters: int = 40      # maximum number of iterations
    alpha: float = 0.8       # normalization factor (1.0 = pure min-sum)
    early_stop: bool = True  # stop when syndrome is 0




# %%
### CELL number 16 ###
dec_cfg_min_sum_4_early = DecoderConfig(
    max_iters=4,
    alpha=0.8,
    early_stop=True,   # baseline: allow early convergence
)

dec_cfg_min_sum_4_no_early = DecoderConfig(
    max_iters=4,
    alpha=0.8,
    early_stop=True,   # hybrid stage-1: early-stop; GRAND only if LDPC fails
)


# %%
### CELL number 17 ###
if NUMBA_AVAILABLE:
    @njit(parallel=True, cache=True)
    def _check_node_update_numba(msg_v2c_flat, msg_c2v_flat, c2v_ptrs, M, alpha):
        """
        Numba-accelerated check node update, parallel over checks.

        For each check j, we compute outgoing CN->VN messages on all its edges
        using the normalized min-sum rule with factor 'alpha'.
        """
        for j in prange(M):
            start = c2v_ptrs[j]
            end = c2v_ptrs[j + 1]
            d = end - start

            if d == 0:
                continue

            sign_all = 1.0
            min1 = 1e30
            min2 = 1e30
            idx_min1 = 0

            # Scan incoming messages on this check
            for e in range(d):
                msg = msg_v2c_flat[start + e]

                if msg < 0.0:
                    sign_all *= -1.0
                    abs_val = -msg
                else:
                    # Treat very small positives as zero to match original behaviour
                    abs_val = msg if msg > 0.0 else 0.0

                if abs_val < min1:
                    min2 = min1
                    min1 = abs_val
                    idx_min1 = e
                elif abs_val < min2:
                    min2 = abs_val

            if d == 1:
                # For degree-1 checks, fall back to min1 for all edges (same as original)
                min2 = min1

            # Produce outgoing messages on each edge of this check
            for e in range(d):
                msg = msg_v2c_flat[start + e]
                sign_e = -sign_all if msg < 0.0 else sign_all
                mag_e = min2 if e == idx_min1 else min1
                msg_c2v_flat[start + e] = alpha * sign_e * mag_e

    @njit(parallel=True, cache=True)
    def _variable_node_update_numba(llr_channel,
                                    msg_c2v_flat,
                                    v2c_ptrs,
                                    v2c_checks,
                                    v2c_edge_pos,
                                    c2v_ptrs,
                                    N):
        """
        Numba-accelerated variable node update, parallel over variables.

        For each variable v:
            L_post[v] = L_ch[v] + sum_{j in N(v)} m_{j->v}
        """
        llr_posterior = np.empty_like(llr_channel)

        for v in prange(N):
            start = v2c_ptrs[v]
            end = v2c_ptrs[v + 1]

            total = 0.0
            for idx in range(start, end):
                j = v2c_checks[idx]
                e = v2c_edge_pos[idx]
                total += msg_c2v_flat[c2v_ptrs[j] + e]

            llr_posterior[v] = llr_channel[v] + total

        return llr_posterior

    @njit(parallel=True, cache=True)
    def _vn_to_cn_update_numba(llr_posterior,
                               msg_c2v_flat,
                               msg_v2c_flat,
                               v2c_ptrs,
                               v2c_checks,
                               v2c_edge_pos,
                               c2v_ptrs,
                               N):
        """
        Numba-accelerated VN->CN message update, parallel over variables.

        For each variable v and each neighbouring check j:
            m_{v->j} = L_post[v] - m_{j->v}
        """
        for v in prange(N):
            start = v2c_ptrs[v]
            end = v2c_ptrs[v + 1]
            L_v = llr_posterior[v]

            for idx in range(start, end):
                j = v2c_checks[idx]
                e = v2c_edge_pos[idx]
                base = c2v_ptrs[j] + e
                msg_v2c_flat[base] = L_v - msg_c2v_flat[base]


# %%
### CELL number 18 ###
def ldpc_min_sum_decode(llr_channel: np.ndarray,
                        code_cfg,
                        dec_cfg,
                        snapshot_iters: Optional[List[int]] = None,
                        snapshots: Optional[Dict[str, Dict[int, np.ndarray]]] = None):
    """
    Normalized min-sum LDPC decoding.
    Uses Numba acceleration if available.
    """
    N = code_cfg.N
    M = code_cfg.M
    
    # Use fast path if Numba structures are prepared
    use_fast = NUMBA_AVAILABLE and hasattr(code_cfg, '_c2v_ptrs')
    
    if use_fast:
        return _ldpc_min_sum_decode_fast(llr_channel, code_cfg, dec_cfg,
                                          snapshot_iters, snapshots)
    else:
        return _ldpc_min_sum_decode_original(llr_channel, code_cfg, dec_cfg,
                                              snapshot_iters, snapshots)


def _ldpc_min_sum_decode_fast(llr_channel, code_cfg, dec_cfg,
                               snapshot_iters, snapshots):
    """Numba-accelerated implementation."""
    N = code_cfg.N
    M = code_cfg.M
    
    c2v_ptrs = code_cfg._c2v_ptrs
    c2v_indices = code_cfg._c2v_indices
    v2c_ptrs = code_cfg._v2c_ptrs
    v2c_checks = code_cfg._v2c_checks
    v2c_edge_pos = code_cfg._v2c_edge_pos
    check_ptrs = code_cfg._check_ptrs
    check_indices = code_cfg._check_indices
    
    total_edges = c2v_ptrs[M]
    msg_v2c_flat = np.zeros(total_edges, dtype=np.float64)
    msg_c2v_flat = np.zeros(total_edges, dtype=np.float64)
    
    # Initialize VN->CN messages
    for j in range(M):
        start = c2v_ptrs[j]
        end = c2v_ptrs[j + 1]
        for idx in range(start, end):
            v = c2v_indices[idx]
            msg_v2c_flat[idx] = llr_channel[v]
    
    iter_used = dec_cfg.max_iters
    alpha = dec_cfg.alpha
    snapshot_set = set(snapshot_iters) if snapshot_iters else set()
    
    if snapshots is not None:
        snapshots.setdefault("llr", {})
        snapshots.setdefault("hard_bits", {})
        snapshots.setdefault("syndrome", {})
        snapshots.setdefault("unsat_checks", {})
    
    llr_posterior = llr_channel.copy()
    
    for it in range(1, dec_cfg.max_iters + 1):
        _check_node_update_numba(msg_v2c_flat, msg_c2v_flat, c2v_ptrs, M, alpha)
        
        llr_posterior = _variable_node_update_numba(
            llr_channel, msg_c2v_flat, v2c_ptrs, v2c_checks,
            v2c_edge_pos, c2v_ptrs, N
        )
        
        hard_bits = (llr_posterior < 0.0).astype(np.uint8)
        syndrome = _compute_syndrome_numba(hard_bits, check_ptrs, check_indices, M)
        
        if snapshots is not None and it in snapshot_set:
            snapshots["llr"][it] = llr_posterior.copy()
            snapshots["hard_bits"][it] = hard_bits.copy()
            snapshots["syndrome"][it] = syndrome.copy()
            snapshots["unsat_checks"][it] = np.flatnonzero(syndrome)
        
        if dec_cfg.early_stop and syndrome.sum() == 0:
            iter_used = it
            break
        
        _vn_to_cn_update_numba(
            llr_posterior, msg_c2v_flat, msg_v2c_flat,
            v2c_ptrs, v2c_checks, v2c_edge_pos, c2v_ptrs, N
        )
        iter_used = it
    
    hard_bits = (llr_posterior < 0.0).astype(np.uint8)
    syndrome = _compute_syndrome_numba(hard_bits, check_ptrs, check_indices, M)
    
    return hard_bits, llr_posterior, syndrome, iter_used


def _ldpc_min_sum_decode_original(llr_channel, code_cfg, dec_cfg,
                                   snapshot_iters, snapshots):
    """Original implementation (fallback)."""
    # [Keep your original implementation here as fallback]
    # Copy lines 813-928 from your original CELL 24
    N = code_cfg.N
    M = code_cfg.M
    checks_to_vars = code_cfg.checks_to_vars
    vars_to_checks = code_cfg.vars_to_checks
    var_to_checks_edge_pos = code_cfg.var_to_checks_edge_pos

    msg_v2c = [np.zeros(len(checks_to_vars[j]), dtype=np.float64) for j in range(M)]
    msg_c2v = [np.zeros(len(checks_to_vars[j]), dtype=np.float64) for j in range(M)]

    for j in range(M):
        neigh_vars = checks_to_vars[j]
        if neigh_vars.size == 0:
            continue
        msg_v2c[j][:] = llr_channel[neigh_vars]

    llr_posterior = llr_channel.copy()
    iter_used = dec_cfg.max_iters

    if snapshot_iters is not None:
        snapshot_set = set(snapshot_iters)
    else:
        snapshot_set = set()

    if snapshots is not None:
        snapshots.setdefault("llr", {})
        snapshots.setdefault("hard_bits", {})
        snapshots.setdefault("syndrome", {})
        snapshots.setdefault("unsat_checks", {})

    for it in range(1, dec_cfg.max_iters + 1):
        alpha = dec_cfg.alpha
        for j in range(M):
            msgs = msg_v2c[j]
            d = msgs.size
            if d == 0:
                continue

            signs = np.sign(msgs)
            signs[signs == 0] = 1.0
            abs_vals = np.abs(msgs)

            idx_min1 = int(np.argmin(abs_vals))
            min1 = abs_vals[idx_min1]
            if d > 1:
                tmp = abs_vals.copy()
                tmp[idx_min1] = np.inf
                min2 = float(tmp.min())
            else:
                min2 = min1

            sign_all = float(np.prod(signs))
            out = msg_c2v[j]

            for e in range(d):
                sign_e = sign_all * signs[e]
                mag_e = min2 if e == idx_min1 else min1
                out[e] = alpha * sign_e * mag_e

        llr_posterior = llr_channel.copy()

        for v in range(N):
            checks = vars_to_checks[v]
            if checks.size == 0:
                continue
            edge_pos = var_to_checks_edge_pos[v]
            total = 0.0
            for k, j in enumerate(checks):
                e = int(edge_pos[k])
                total += msg_c2v[j][e]
            llr_posterior[v] += total

        hard_bits = (llr_posterior < 0.0).astype(np.uint8)
        syndrome = compute_syndrome_from_checks(hard_bits, code_cfg)

        if snapshots is not None and it in snapshot_set:
            snapshots["llr"][it] = llr_posterior.copy()
            snapshots["hard_bits"][it] = hard_bits.copy()
            snapshots["syndrome"][it] = syndrome.copy()
            unsat_idx = np.flatnonzero(syndrome)
            snapshots["unsat_checks"][it] = unsat_idx

        if dec_cfg.early_stop and int(syndrome.sum()) == 0:
            iter_used = it
            break

        for v in range(N):
            checks = vars_to_checks[v]
            if checks.size == 0:
                continue
            edge_pos = var_to_checks_edge_pos[v]
            L_v = llr_posterior[v]
            for k, j in enumerate(checks):
                e = int(edge_pos[k])
                msg_v2c[j][e] = L_v - msg_c2v[j][e]

        iter_used = it

    hard_bits = (llr_posterior < 0.0).astype(np.uint8)
    syndrome = compute_syndrome_from_checks(hard_bits, code_cfg)

    return hard_bits, llr_posterior, syndrome, iter_used

# %%
### CELL number 19 ###
def ldpc_min_sum_decoder_frame(frame: FrameLog,
                               sim_cfg: SimulationConfig,
                               dec_cfg: DecoderConfig) -> None:
    """
    Run LDPC normalized min-sum decoding on a single AWGN frame and
    populate the FrameLog with decoder outputs + per-iteration snapshots.
    """
    # Channel LLRs (AWGN BPSK)
    sigma2 = float(frame.channel_realization["sigma2"][0])
    llr_channel = compute_llr_bpsk_awgn(frame.y_received, sigma2)
    frame.llr_channel = llr_channel

    # Prepare snapshots dict on the frame
    frame.snapshots = {
        "llr": {},
        "hard_bits": {},
        "syndrome": {},
        "unsat_checks": {},
    }

    # Core LDPC decoding with snapshot support
    hard_bits, llr_post, syndrome, iter_used = ldpc_min_sum_decode(
        llr_channel,
        sim_cfg.code,
        dec_cfg,
        snapshot_iters=sim_cfg.snapshot_iters,
        snapshots=frame.snapshots,
    )

    # Fill standard FrameLog fields
    frame.hard_bits_final = hard_bits
    frame.llr_final = llr_post
    frame.syndrome_final = syndrome
    frame.iter_used = iter_used

    # Compare against transmitted codeword
    diff = (hard_bits != frame.c_bits)
    frame.error_positions_final = np.flatnonzero(diff)
    frame.dec_success = bool(frame.error_positions_final.size == 0)




### CELL number 20 ###
# Optional sanity check. On SLURM, set RUN_SANITY_CHECKS=0 to skip.
### CELL number 20 ###
# Optional sanity check. On SLURM, set RUN_SANITY_CHECKS=0 to skip.
_run_sanity = str(os.environ.get("RUN_SANITY_CHECKS", "1")).strip().lower()
if _run_sanity not in ("0", "false", "no", "off"):

    # If default systematic LDPC was skipped, the global sim_cfg/code_cfg may not be "prepared"
    # (no code_cfg.M / neighbor structures). In that case, skip sanity instead of crashing.
    if not hasattr(sim_cfg.code, "M"):
        print("[Info] Skipping sanity check because code graph is not prepared "
              "(missing code_cfg.M). Set BUILD_DEFAULT_SYSTEMATIC_LDPC=1 or RUN_SANITY_CHECKS=0.")
    else:
        dec_cfg_min_sum = DecoderConfig(max_iters=40, alpha=0.8, early_stop=True)
        global_rng = np.random.default_rng(sim_cfg.rng_seed_global + 202)

        test_frame = run_single_frame_awgn(sim_cfg, frame_id=0, global_rng=global_rng)
        ldpc_min_sum_decoder_frame(test_frame, sim_cfg, dec_cfg_min_sum)

        print("Snapshot iterations stored:", list(test_frame.snapshots["llr"].keys()))
        for it in sim_cfg.snapshot_iters:
            if it in test_frame.snapshots["syndrome"]:
                syn_w = int(test_frame.snapshots["syndrome"][it].sum())
                num_unsat = len(test_frame.snapshots["unsat_checks"][it])
                print(f"  iter {it}: syndrome weight = {syn_w}, #unsat checks = {num_unsat}")
            else:
                print(f"  iter {it}: no snapshot (iteration not reached or not recorded)")




# %%
### CELL number 21 ###
def find_variable_clusters_from_syndrome(syndrome: np.ndarray,
                                         code_cfg: CodeConfig) -> List[np.ndarray]:
    """
    Given a syndrome vector (0/1) and the Tanner graph in code_cfg, return
    clusters of variable nodes that are connected via *unsatisfied* checks.

    Each cluster is a connected component in the graph where:
      - Nodes are variable indices v with degree > 0 in the unsatisfied-check subgraph.
      - There is an (undirected) edge between v1 and v2 if they share an unsatisfied check.
    """
    checks_to_vars = code_cfg.checks_to_vars
    N = code_cfg.N
    M = code_cfg.M

    # 1) Indices of unsatisfied checks
    unsat_checks = np.flatnonzero(syndrome)
    if unsat_checks.size == 0:
        return []

    # 2) Collect all variables touched by unsatisfied checks
    active_vars_set = set()
    for j in unsat_checks:
        for v in checks_to_vars[j]:
            active_vars_set.add(int(v))

    if not active_vars_set:
        return []

    active_vars = sorted(active_vars_set)
    L = len(active_vars)

    # Map variable index -> local index in [0..L-1]
    var_to_local = {v: i for i, v in enumerate(active_vars)}

    # 3) Build adjacency list for variable-variable graph (only active vars)
    adj = [[] for _ in range(L)]
    for j in unsat_checks:
        vars_j = [var_to_local[int(v)] for v in checks_to_vars[j]]
        d = len(vars_j)
        # Fully connect all vars in this unsatisfied check
        for a in range(d):
            va = vars_j[a]
            for b in range(a + 1, d):
                vb = vars_j[b]
                adj[va].append(vb)
                adj[vb].append(va)

    # 4) Find connected components via BFS/DFS
    clusters: List[np.ndarray] = []
    visited = np.zeros(L, dtype=bool)

    for start in range(L):
        if visited[start]:
            continue
        # BFS from 'start'
        queue = [start]
        visited[start] = True
        comp_local = []

        while queue:
            u = queue.pop()
            comp_local.append(u)
            for w in adj[u]:
                if not visited[w]:
                    visited[w] = True
                    queue.append(w)

        # Map local indices back to global variable indices
        comp_vars = np.array([active_vars[idx] for idx in comp_local], dtype=np.int32)
        clusters.append(comp_vars)

    return clusters




# %%
### CELL number 22 ###
from dataclasses import dataclass
from typing import Optional
import numpy as np

@dataclass
class ClusterGrandConfig:
    '''
    Config for local GRAND search on clusters / unions of clusters.

    Ordering rule used in this code:
      - enumerate flip patterns of weight 1..max_weight over a set of
        candidate bits;
      - assign each pattern a cost = sum(|LLR|) of the flipped bits;
      - test patterns in ascending cost (ties broken by lower weight).

    Key knobs:
      max_bits_from_cluster:
        - If an integer: use at most this many candidate bits (after sorting).
        - If None: AUTO-pick the number of candidate bits so that the total
          number of generated patterns stays close to max_patterns.
          (controlled by pattern_overgen_ratio).

      llr_source:
        - "posterior": use the LDPC posterior LLR snapshot for ordering/cost.
        - "channel"  : use the channel LLRs for ordering/cost (often better
                       when the LDPC posterior becomes over-confident on wrong bits).

      max_syndrome_weight_for_grand:
        - Optional guardrail. If set and the snapshot syndrome weight exceeds
          this threshold, skip GRAND (likely too many errors for a low-weight search).

    Notes:
      - max_patterns is BOTH a cap on *tested* patterns and (when AUTO bit-picking
        is used) an implicit cap on *generated/sorted* patterns, which is important
        for keeping the GRAND front-end cost reasonable.
    '''
    # Search space
    max_weight: int = 2
    max_patterns: int = 2000
    max_bits_from_cluster: Optional[int] = None

    # Logging / debug
    verbose: bool = True

    # Reliability / fade-aware gating (used by union-of-clusters code)
    low_llr_fraction: Optional[float] = None
    num_worst_blocks: Optional[int] = None

    # Chunked batching: number of patterns per Numba batch (if enabled)
    batch_size: int = 256

    # --- New knobs (hybrid performance + robustness) ---
    llr_source: str = "posterior"          # "posterior" or "channel"
    pattern_overgen_ratio: float = 1.02    # used only when max_bits_from_cluster is None
    max_syndrome_weight_for_grand: Optional[int] = None



### CELL number 23 ###
from dataclasses import dataclass
from typing import List, Tuple
import itertools
import numpy as np

@dataclass
class ClusterGrandResult:
    success: bool
    pattern_weight: int
    flipped_vars: np.ndarray
    patterns_tested: int
    initial_syndrome_weight: int
    final_syndrome_weight: int
    initial_bit_errors: int
    final_bit_errors: int

    # -------- NEW: op / complexity counters for hardware-like modeling --------
    # Total # of variable-to-check edges visited while testing patterns
    total_v2c_edge_visits: int = 0
    # Total # of UNIQUE checks encountered while testing patterns
    total_unique_checks_visited: int = 0
    # Total # of UNIQUE checks toggled odd times (i.e., weight-update touches)
    total_unique_checks_toggled: int = 0
    # Total patterns generated (before applying max_patterns cap)
    patterns_generated: int = 0


def _syndrome_weight_and_counts_after_flips_from_base(
    base_syndrome: np.ndarray,
    base_weight: int,
    flipped_vars: List[int],
    code_cfg: CodeConfig,
) -> Tuple[int, int, int, int]:
    """
    Exact incremental syndrome-weight update + op counters.

    Candidate = base_bits with flips at flipped_vars.
    Syndrome update:
        syn(cand) = syn(base) XOR (XOR of columns for flipped vars)

    Returns:
        syn_weight,
        v2c_edge_visits          : sum_{v in flipped} deg(v)
        unique_checks_visited    : | union of neighbouring checks |
        unique_checks_toggled    : | checks toggled odd times |
    """
    if not flipped_vars:
        return int(base_weight), 0, 0, 0

    toggled_checks = set()   # odd-toggle set
    visited_checks = set()   # union of checks seen at least once
    v2c = code_cfg.vars_to_checks

    edge_visits = 0
    for v in flipped_vars:
        for j in v2c[v]:
            edge_visits += 1
            j_int = int(j)
            visited_checks.add(j_int)
            if j_int in toggled_checks:
                toggled_checks.remove(j_int)
            else:
                toggled_checks.add(j_int)

    w = int(base_weight)
    for j in toggled_checks:
        if base_syndrome[j] == 0:
            w += 1
        else:
            w -= 1

    return w, edge_visits, len(visited_checks), len(toggled_checks)


def _bit_errors_after_flips_from_base(
    base_bits: np.ndarray,
    true_bits: np.ndarray,
    base_bit_errors: int,
    flipped_vars: List[int],
) -> int:
    """
    Exact incremental bit-error-count update (vs. true_bits).
    Only depends on whether each flipped bit was correct/incorrect in base_bits.
    """
    err = int(base_bit_errors)
    for v in flipped_vars:
        if base_bits[v] == true_bits[v]:
            err += 1
        else:
            err -= 1
    return err


# Batched GRAND pattern evaluation (per-batch, parallel over patterns)
# Optimized: incremental syndrome update + op counters
_GRAND_MAX_TOGGLES = 256  # must exceed (max_weight * max_variable_degree)


if NUMBA_AVAILABLE:
    @njit(parallel=True, cache=True)
    def _grand_eval_batch_numba_incremental(
        base_syndrome,
        base_syndrome_weight,
        base_bit_errors,
        base_bits,
        true_c_bits,
        search_vars,
        pattern_starts,
        pattern_lengths,
        pattern_positions,
        v2c_ptrs,
        v2c_checks,
    ):
        num_patterns = pattern_lengths.shape[0]
        M = base_syndrome.shape[0]

        syn_weights = np.empty(num_patterns, dtype=np.int32)
        bit_errors = np.full(num_patterns, -1, dtype=np.int32)

        # ---- NEW: per-pattern op counters ----
        edge_visits = np.zeros(num_patterns, dtype=np.int32)
        uniq_checks_visited = np.zeros(num_patterns, dtype=np.int32)
        uniq_checks_toggled = np.zeros(num_patterns, dtype=np.int32)

        for p in prange(num_patterns):
            start_p = pattern_starts[p]
            len_p = pattern_lengths[p]

            overflow = False

            # Track unique checks encountered; check_tog holds odd/even parity.
            check_ids = np.empty(_GRAND_MAX_TOGGLES, dtype=np.int32)
            check_tog = np.empty(_GRAND_MAX_TOGGLES, dtype=np.uint8)
            num_tog = 0

            err = base_bit_errors
            edges = 0

            # Build toggle set + error count
            for k in range(len_p):
                local_pos = pattern_positions[start_p + k]
                v = search_vars[local_pos]

                # bit-error update
                if base_bits[v] == true_c_bits[v]:
                    err += 1
                else:
                    err -= 1

                # syndrome toggles induced by flipping bit v
                vs = v2c_ptrs[v]
                ve = v2c_ptrs[v + 1]
                for idx in range(vs, ve):
                    edges += 1
                    j = v2c_checks[idx]

                    # find j in current unique list
                    found_idx = -1
                    for t in range(num_tog):
                        if check_ids[t] == j:
                            found_idx = t
                            break

                    if found_idx >= 0:
                        check_tog[found_idx] ^= np.uint8(1)
                    else:
                        if num_tog < _GRAND_MAX_TOGGLES:
                            check_ids[num_tog] = j
                            check_tog[num_tog] = np.uint8(1)
                            num_tog += 1
                        else:
                            overflow = True
                            break

                if overflow:
                    break

            if overflow:
                # Very rare for this project, but keep correctness.
                cand_syn = base_syndrome.copy()
                err2 = base_bit_errors
                edges2 = 0

                for k in range(len_p):
                    local_pos = pattern_positions[start_p + k]
                    v = search_vars[local_pos]

                    if base_bits[v] == true_c_bits[v]:
                        err2 += 1
                    else:
                        err2 -= 1

                    vs = v2c_ptrs[v]
                    ve = v2c_ptrs[v + 1]
                    for idx in range(vs, ve):
                        edges2 += 1
                        j = v2c_checks[idx]
                        cand_syn[j] ^= np.uint8(1)

                w = 0
                toggled = 0
                for j in range(M):
                    if cand_syn[j] != 0:
                        w += 1
                    if cand_syn[j] != base_syndrome[j]:
                        toggled += 1

                syn_weights[p] = w
                bit_errors[p] = err2 if w == 0 else -1

                edge_visits[p] = edges2
                uniq_checks_visited[p] = -1   # unknown in overflow path
                uniq_checks_toggled[p] = toggled
                continue

            # Store op counts
            edge_visits[p] = edges
            uniq_checks_visited[p] = num_tog

            toggled_cnt = 0
            for t in range(num_tog):
                if check_tog[t] != 0:
                    toggled_cnt += 1
            uniq_checks_toggled[p] = toggled_cnt

            # Fast weight update from base_syndrome_weight
            w = base_syndrome_weight
            for t in range(num_tog):
                if check_tog[t] != 0:
                    j = check_ids[t]
                    if base_syndrome[j] == 0:
                        w += 1
                    else:
                        w -= 1

            syn_weights[p] = w
            if w == 0:
                bit_errors[p] = err

        return syn_weights, bit_errors, edge_visits, uniq_checks_visited, uniq_checks_toggled


def run_local_grand_on_cluster(frame: FrameLog,
                               sim_cfg: SimulationConfig,
                               snapshot_iter: int,
                               cluster_index: int,
                               cfg: ClusterGrandConfig) -> ClusterGrandResult:
    """
    Local GRAND-style search on a single variable cluster at a given
    decoder iteration snapshot, with chunked batched pattern testing.

    Membership test:
      - incremental syndrome updates (no full syndrome recomputation per pattern)

    NEW:
      - accumulates per-frame op counters for hardware-like modeling.
    """
    code_cfg = sim_cfg.code

    # ---- Extract snapshot data ----
    snaps = frame.snapshots
    syn_snaps = snaps.get("syndrome", {})
    hard_snaps = snaps.get("hard_bits", {})
    llr_snaps = snaps.get("llr", {})

    if (snapshot_iter not in syn_snaps or
        snapshot_iter not in hard_snaps or
        snapshot_iter not in llr_snaps):
        raise ValueError(
            f"Snapshot at iter {snapshot_iter} is not fully available "
            f"(keys: syndrome={list(syn_snaps.keys())}, "
            f"hard_bits={list(hard_snaps.keys())}, "
            f"llr={list(llr_snaps.keys())})"
        )

    syndrome = syn_snaps[snapshot_iter]
    hard_bits_snapshot = hard_snaps[snapshot_iter].copy()
    llr_snapshot = llr_snaps[snapshot_iter]

    initial_syndrome_weight = int(syndrome.sum())

    # If already a codeword, nothing to do
    if initial_syndrome_weight == 0:
        diff_init = (hard_bits_snapshot != frame.c_bits)
        initial_bit_errors = int(diff_init.sum())
        return ClusterGrandResult(
            success=True,
            pattern_weight=0,
            flipped_vars=np.array([], dtype=np.int32),
            patterns_tested=0,
            initial_syndrome_weight=initial_syndrome_weight,
            final_syndrome_weight=initial_syndrome_weight,
            initial_bit_errors=initial_bit_errors,
            final_bit_errors=initial_bit_errors,
            total_v2c_edge_visits=0,
            total_unique_checks_visited=0,
            total_unique_checks_toggled=0,
            patterns_generated=0,
        )

    # ---- Build clusters from current syndrome ----
    clusters = find_variable_clusters_from_syndrome(syndrome, code_cfg)
    if not clusters:
        diff_init = (hard_bits_snapshot != frame.c_bits)
        initial_bit_errors = int(diff_init.sum())
        return ClusterGrandResult(
            success=False,
            pattern_weight=-1,
            flipped_vars=np.array([], dtype=np.int32),
            patterns_tested=0,
            initial_syndrome_weight=initial_syndrome_weight,
            final_syndrome_weight=initial_syndrome_weight,
            initial_bit_errors=initial_bit_errors,
            final_bit_errors=initial_bit_errors,
            total_v2c_edge_visits=0,
            total_unique_checks_visited=0,
            total_unique_checks_toggled=0,
            patterns_generated=0,
        )

    if cluster_index < 0 or cluster_index >= len(clusters):
        raise IndexError(f"cluster_index {cluster_index} out of range [0, {len(clusters)-1}]")

    cluster_vars = clusters[cluster_index]
    cluster_size = cluster_vars.size

    # Initial bit errors at snapshot vs ground truth
    diff_init = (hard_bits_snapshot != frame.c_bits)
    initial_bit_errors = int(diff_init.sum())

    # ---- Order cluster bits by |LLR| (least reliable first) ----
    abs_llr_cluster = np.abs(llr_snapshot[cluster_vars])
    order = np.argsort(abs_llr_cluster)   # ascending |LLR|
    cluster_vars_sorted = cluster_vars[order]

    if cfg.max_bits_from_cluster is not None and cfg.max_bits_from_cluster < cluster_size:
        search_vars = cluster_vars_sorted[:cfg.max_bits_from_cluster]
    else:
        search_vars = cluster_vars_sorted
    L = search_vars.size

    patterns_tested = 0
    found = False
    found_weight = -1
    found_flipped = np.array([], dtype=np.int32)
    final_syn_weight = initial_syndrome_weight
    final_bit_errors = initial_bit_errors

    # ---- NEW totals ----
    total_edge_visits = 0
    total_uniq_checks_visited = 0
    total_uniq_checks_toggled = 0

    if L == 0 or cfg.max_weight <= 0:
        return ClusterGrandResult(
            success=False,
            pattern_weight=-1,
            flipped_vars=np.array([], dtype=np.int32),
            patterns_tested=0,
            initial_syndrome_weight=initial_syndrome_weight,
            final_syndrome_weight=initial_syndrome_weight,
            initial_bit_errors=initial_bit_errors,
            final_bit_errors=final_bit_errors,
            total_v2c_edge_visits=0,
            total_unique_checks_visited=0,
            total_unique_checks_toggled=0,
            patterns_generated=0,
        )

    max_w = min(cfg.max_weight, L)

    # ---- Build all patterns and order them by sum‑|LLR| ----
    pattern_items: List[tuple] = []
    abs_llr_local = np.abs(llr_snapshot[search_vars])

    for w in range(1, max_w + 1):
        for comb in itertools.combinations(range(L), w):
            cost = float(abs_llr_local[list(comb)].sum())
            pattern_items.append((cost, w, comb))

    pattern_items.sort(key=lambda t: (t[0], t[1]))
    patterns_generated = len(pattern_items)

    if not pattern_items:
        return ClusterGrandResult(
            success=False,
            pattern_weight=-1,
            flipped_vars=np.array([], dtype=np.int32),
            patterns_tested=0,
            initial_syndrome_weight=initial_syndrome_weight,
            final_syndrome_weight=initial_syndrome_weight,
            initial_bit_errors=initial_bit_errors,
            final_bit_errors=initial_bit_errors,
            total_v2c_edge_visits=0,
            total_unique_checks_visited=0,
            total_unique_checks_toggled=0,
            patterns_generated=0,
        )

    use_batch = (
        NUMBA_AVAILABLE
        and hasattr(code_cfg, "_v2c_ptrs")
        and hasattr(code_cfg, "_v2c_checks")
        and getattr(cfg, "batch_size", 0) > 0
    )

    if use_batch:
        base_bits = hard_bits_snapshot.astype(np.uint8)
        true_c_bits = frame.c_bits.astype(np.uint8)
        search_vars_int = search_vars.astype(np.int64)

        base_syn = syndrome.astype(np.uint8)
        base_syn_w = np.int32(initial_syndrome_weight)
        base_bit_err = np.int32(initial_bit_errors)

        total_patterns = len(pattern_items)
        max_patterns = int(cfg.max_patterns)
        limit = min(total_patterns, max_patterns)
        batch_size = int(getattr(cfg, "batch_size", 256))
        if batch_size <= 0:
            batch_size = limit

        for start_idx in range(0, limit, batch_size):
            end_idx = min(start_idx + batch_size, limit)
            num_batch = end_idx - start_idx

            # Pack this batch
            total_positions = 0
            for i in range(start_idx, end_idx):
                total_positions += pattern_items[i][1]

            pattern_starts = np.zeros(num_batch, dtype=np.int32)
            pattern_lengths = np.zeros(num_batch, dtype=np.int32)
            pattern_positions = np.zeros(total_positions, dtype=np.int32)

            pos_ptr = 0
            for b in range(num_batch):
                _, w, comb = pattern_items[start_idx + b]
                pattern_starts[b] = pos_ptr
                pattern_lengths[b] = w
                for lp in comb:
                    pattern_positions[pos_ptr] = int(lp)
                    pos_ptr += 1

            syn_w_arr, bit_err_arr, edge_arr, uniq_arr, tog_arr = _grand_eval_batch_numba_incremental(
                base_syn,
                base_syn_w,
                base_bit_err,
                base_bits,
                true_c_bits,
                search_vars_int,
                pattern_starts,
                pattern_lengths,
                pattern_positions,
                code_cfg._v2c_ptrs,
                code_cfg._v2c_checks,
            )

            # Find first success in this batch
            success_rel = -1
            for b in range(num_batch):
                if syn_w_arr[b] == 0:
                    success_rel = b
                    break

            if success_rel >= 0:
                # Accumulate counters up to and including success_rel
                total_edge_visits += int(edge_arr[:success_rel + 1].sum())
                total_uniq_checks_visited += int(np.maximum(uniq_arr[:success_rel + 1], 0).sum())
                total_uniq_checks_toggled += int(tog_arr[:success_rel + 1].sum())

                global_idx = start_idx + success_rel
                patterns_tested = global_idx + 1
                _, w, comb = pattern_items[global_idx]
                flipped = [int(search_vars[pos]) for pos in comb]
                found_flipped = np.array(flipped, dtype=np.int32)
                found_weight = w
                final_syn_weight = 0
                be = int(bit_err_arr[success_rel])
                final_bit_errors = be if be >= 0 else initial_bit_errors
                found = True
                break
            else:
                # Accumulate full batch counters
                total_edge_visits += int(edge_arr.sum())
                total_uniq_checks_visited += int(np.maximum(uniq_arr, 0).sum())
                total_uniq_checks_toggled += int(tog_arr.sum())
                patterns_tested = end_idx

    else:
        # Sequential one‑by‑one testing (incremental membership + counters)
        for _, w, comb in pattern_items:
            patterns_tested += 1
            if patterns_tested > cfg.max_patterns:
                break

            flipped = [int(search_vars[pos]) for pos in comb]

            syn_w, e_cnt, uq_cnt, tg_cnt = _syndrome_weight_and_counts_after_flips_from_base(
                base_syndrome=syndrome,
                base_weight=initial_syndrome_weight,
                flipped_vars=flipped,
                code_cfg=code_cfg,
            )

            total_edge_visits += e_cnt
            total_uniq_checks_visited += uq_cnt
            total_uniq_checks_toggled += tg_cnt

            if syn_w == 0:
                bit_err_cand = _bit_errors_after_flips_from_base(
                    base_bits=hard_bits_snapshot,
                    true_bits=frame.c_bits,
                    base_bit_errors=initial_bit_errors,
                    flipped_vars=flipped,
                )

                found = True
                found_weight = w
                found_flipped = np.array(flipped, dtype=np.int32)
                final_syn_weight = 0
                final_bit_errors = bit_err_cand
                break

    return ClusterGrandResult(
        success=found,
        pattern_weight=found_weight if found else -1,
        flipped_vars=found_flipped,
        patterns_tested=patterns_tested,
        initial_syndrome_weight=initial_syndrome_weight,
        final_syndrome_weight=final_syn_weight,
        initial_bit_errors=initial_bit_errors,
        final_bit_errors=final_bit_errors,
        total_v2c_edge_visits=int(total_edge_visits),
        total_unique_checks_visited=int(total_uniq_checks_visited),
        total_unique_checks_toggled=int(total_uniq_checks_toggled),
        patterns_generated=int(patterns_generated),
    )




# %%
### CELL number 24 ###
dec_cfg_min_sum_8 = DecoderConfig(
    max_iters=8,
    alpha=0.8,
    early_stop=True,   # LDPC(8) stage-1 with early stopping
)



### CELL number 25 ###
dec_cfg_min_sum_20 = DecoderConfig(
    max_iters=20,
    alpha=0.8,
    early_stop=True,
)

dec_cfg_min_sum_40 = DecoderConfig(
    max_iters=40,
    alpha=0.8,
    early_stop=True,
)

dec_cfg_min_sum_100 = DecoderConfig(
    max_iters=100,
    alpha=0.8,
    early_stop=True,
)

# Stage-1 LDPC config with 15 iterations and early stopping.
# Used for the LDPC(15) stage-1 + GRAND experiments.
dec_cfg_min_sum_15_no_early = DecoderConfig(
    max_iters=15,
    alpha=0.8,
    early_stop=True,
)

print("Defined LDPC decoder configs for 20, 40, 100, 15 iterations (all with early stop).")



# %%
### CELL number 26 ###
def build_allowed_mask_from_config(frame: FrameLog,
                                   sim_cfg: SimulationConfig,
                                   snapshot_iter: int,
                                   cfg: ClusterGrandConfig) -> np.ndarray:
    """
    Build a boolean mask allowed_mask[v] telling GRAND which variable
    nodes it is allowed to flip at the given snapshot.

    Combines:
      - global low-|LLR| gating via cfg.low_llr_fraction in (0, 1),
      - block-fading gating via cfg.num_worst_blocks (integer >= 1).

    If those attributes are missing or None, we fall back to
    'all bits allowed'.
    """
    N = sim_cfg.code.N

    # Start with everything allowed
    allowed = np.ones(N, dtype=bool)

    # Pull LLR snapshot
    llr_snaps = frame.snapshots.get("llr", {})
    if snapshot_iter not in llr_snaps:
        # No LLR at this iteration; don't gate anything.
        return allowed

    llr_snapshot = llr_snaps[snapshot_iter]
    if llr_snapshot.shape[0] != N:
        raise ValueError(f"LLR snapshot length {llr_snapshot.shape[0]} != N={N}")

    # ---- 1) low-|LLR| gating (reliability gating) ----
    low_frac = getattr(cfg, "low_llr_fraction", None)
    if isinstance(low_frac, (int, float)) and 0.0 < low_frac < 1.0:
        abs_llr = np.abs(llr_snapshot)
        K = max(1, int(np.round(low_frac * N)))
        if K < N:
            # Threshold tau: K smallest |LLR|
            tau = np.partition(abs_llr, K - 1)[K - 1]
            mask_low = abs_llr <= tau
        else:
            mask_low = np.ones_like(allowed)
        allowed &= mask_low

    # ---- 2) block-fading gating (worst B blocks) ----
    num_worst_blocks = getattr(cfg, "num_worst_blocks", None)
    if isinstance(num_worst_blocks, int) and num_worst_blocks > 0:
        ch = frame.channel_realization
        block_idx = ch.get("block_index_per_bit", None)
        num_blocks_arr = ch.get("num_blocks", None)

        if block_idx is not None and num_blocks_arr is not None:
            block_idx = block_idx.astype(np.int64)
            F = int(num_blocks_arr[0])
            abs_llr = np.abs(llr_snapshot)

            # Per-block mean |LLR|
            block_scores = np.full(F, np.inf, dtype=np.float64)
            for b in range(F):
                mask_b = (block_idx == b)
                if not mask_b.any():
                    continue
                # Score = avg |LLR| in the block
                block_scores[b] = abs_llr[mask_b].mean()

            B = min(num_worst_blocks, F)
            worst_ids = np.argsort(block_scores)[:B]
            in_worst = np.isin(block_idx, worst_ids)
            allowed &= in_worst

    return allowed




### CELL number 27 ### updated
def run_local_grand_on_union_of_clusters(frame: FrameLog,
                                         sim_cfg: SimulationConfig,
                                         snapshot_iter: int,
                                         cfg: ClusterGrandConfig) -> ClusterGrandResult:
    """
    Local GRAND-style search over the *union* of all variable clusters
    induced by the snapshot syndrome at iteration `snapshot_iter`.

    Membership test:
      - incremental syndrome updates (no full syndrome recomputation per pattern)

    IMPORTANT for hardware-time modeling:
      - We distinguish "tested" work (up to first success) from "evaluated" work
        (the actual chunk/batch work performed by the batch-parallel engine).
      - We also expose front-end GRAND work: union sorting length, pattern generation,
        and pattern ordering complexity proxies.

    Notes:
      - The returned ClusterGrandResult keeps the original fields for backward
        compatibility (tested counters).
      - Extra hardware-relevant fields are attached dynamically as attributes:
            patterns_evaluated
            total_v2c_edge_visits_evaluated
            total_unique_checks_visited_evaluated
            total_unique_checks_toggled_evaluated
            union_size, search_size, llr_sort_len
            sum_pattern_weights_generated
            cluster_unsat_edges, cluster_pair_edges
            num_batches_evaluated
            positions_packed_evaluated
            batch_size_used
            llr_source_used
    """
    code_cfg = sim_cfg.code

    # ---- Extract snapshot data ----
    snaps = frame.snapshots
    syn_snaps = snaps.get("syndrome", {})
    hard_snaps = snaps.get("hard_bits", {})
    llr_snaps = snaps.get("llr", {})

    if (snapshot_iter not in syn_snaps or
        snapshot_iter not in hard_snaps or
        snapshot_iter not in llr_snaps):
        raise ValueError(
            f"Snapshot at iter {snapshot_iter} is not fully available "
            f"(keys: syndrome={list(syn_snaps.keys())}, "
            f"hard_bits={list(hard_snaps.keys())}, "
            f"llr={list(llr_snaps.keys())})"
        )

    syndrome = syn_snaps[snapshot_iter]
    hard_bits_snapshot = hard_snaps[snapshot_iter].copy()
    llr_snapshot = llr_snaps[snapshot_iter]

    initial_syndrome_weight = int(syndrome.sum())
    diff_init = (hard_bits_snapshot != frame.c_bits)
    initial_bit_errors = int(diff_init.sum())

    # ---- LLR source selection (posterior vs channel) ----
    llr_source_used = "posterior"
    llr_for_sort = llr_snapshot

    llr_source = str(getattr(cfg, "llr_source", "posterior") or "posterior").strip().lower()
    if llr_source == "channel":
        if getattr(frame, "llr_channel", None) is not None:
            llr_for_sort = frame.llr_channel
            llr_source_used = "channel"
        else:
            llr_for_sort = llr_snapshot
            llr_source_used = "posterior"
    elif llr_source == "posterior":
        llr_for_sort = llr_snapshot
        llr_source_used = "posterior"
    else:
        llr_for_sort = llr_snapshot
        llr_source_used = "posterior"

    # ---- Cluster-complexity proxy counters from the snapshot syndrome ----
    #   cluster_unsat_edges: total degree sum over unsatisfied checks
    #   cluster_pair_edges : sum over unsat checks of (deg choose 2)
    unsat_checks = np.flatnonzero(syndrome).astype(np.int32)

    cluster_unsat_edges = 0
    cluster_pair_edges = 0
    if unsat_checks.size > 0:
        for j in unsat_checks:
            # FIX: CodeConfig uses checks_to_vars (plural), not check_to_vars
            neigh = code_cfg.checks_to_vars[int(j)]
            d = int(neigh.size)
            cluster_unsat_edges += d
            if d >= 2:
                cluster_pair_edges += int(d * (d - 1) // 2)

    # If already a codeword, nothing to do
    if initial_syndrome_weight == 0:
        res = ClusterGrandResult(
            success=True,
            pattern_weight=0,
            flipped_vars=np.array([], dtype=np.int32),
            patterns_tested=0,
            initial_syndrome_weight=initial_syndrome_weight,
            final_syndrome_weight=initial_syndrome_weight,
            initial_bit_errors=initial_bit_errors,
            final_bit_errors=initial_bit_errors,
            total_v2c_edge_visits=0,
            total_unique_checks_visited=0,
            total_unique_checks_toggled=0,
            patterns_generated=0,
        )
        # Attach meta (mostly zeros)
        setattr(res, "patterns_evaluated", 0)
        setattr(res, "total_v2c_edge_visits_evaluated", 0)
        setattr(res, "total_unique_checks_visited_evaluated", 0)
        setattr(res, "total_unique_checks_toggled_evaluated", 0)
        setattr(res, "union_size", 0)
        setattr(res, "search_size", 0)
        setattr(res, "llr_sort_len", 0)
        setattr(res, "sum_pattern_weights_generated", 0)
        setattr(res, "cluster_unsat_edges", int(cluster_unsat_edges))
        setattr(res, "cluster_pair_edges", int(cluster_pair_edges))
        setattr(res, "num_batches_evaluated", 0)
        setattr(res, "positions_packed_evaluated", 0)
        setattr(res, "batch_size_used", 0)
        setattr(res, "llr_source_used", str(llr_source_used))
        return res

    # Optional guardrail: skip GRAND when syndrome is huge (likely too many errors)
    max_syn = getattr(cfg, "max_syndrome_weight_for_grand", None)
    if isinstance(max_syn, int) and max_syn > 0 and initial_syndrome_weight > int(max_syn):
        res = ClusterGrandResult(
            success=False,
            pattern_weight=-1,
            flipped_vars=np.array([], dtype=np.int32),
            patterns_tested=0,
            initial_syndrome_weight=initial_syndrome_weight,
            final_syndrome_weight=initial_syndrome_weight,
            initial_bit_errors=initial_bit_errors,
            final_bit_errors=initial_bit_errors,
            total_v2c_edge_visits=0,
            total_unique_checks_visited=0,
            total_unique_checks_toggled=0,
            patterns_generated=0,
        )
        setattr(res, "patterns_evaluated", 0)
        setattr(res, "total_v2c_edge_visits_evaluated", 0)
        setattr(res, "total_unique_checks_visited_evaluated", 0)
        setattr(res, "total_unique_checks_toggled_evaluated", 0)
        setattr(res, "union_size", 0)
        setattr(res, "search_size", 0)
        setattr(res, "llr_sort_len", 0)
        setattr(res, "sum_pattern_weights_generated", 0)
        setattr(res, "cluster_unsat_edges", int(cluster_unsat_edges))
        setattr(res, "cluster_pair_edges", int(cluster_pair_edges))
        setattr(res, "num_batches_evaluated", 0)
        setattr(res, "positions_packed_evaluated", 0)
        setattr(res, "batch_size_used", 0)
        setattr(res, "llr_source_used", "skipped")
        return res

    # Reliability + fade gating
    allowed_mask = build_allowed_mask_from_config(frame, sim_cfg, snapshot_iter, cfg)

    # Build unsatisfied-check clusters (structure only)
    clusters = find_variable_clusters_from_syndrome(syndrome, code_cfg)
    if not clusters:
        res = ClusterGrandResult(
            success=False,
            pattern_weight=-1,
            flipped_vars=np.array([], dtype=np.int32),
            patterns_tested=0,
            initial_syndrome_weight=initial_syndrome_weight,
            final_syndrome_weight=initial_syndrome_weight,
            initial_bit_errors=initial_bit_errors,
            final_bit_errors=initial_bit_errors,
            total_v2c_edge_visits=0,
            total_unique_checks_visited=0,
            total_unique_checks_toggled=0,
            patterns_generated=0,
        )
        setattr(res, "patterns_evaluated", 0)
        setattr(res, "total_v2c_edge_visits_evaluated", 0)
        setattr(res, "total_unique_checks_visited_evaluated", 0)
        setattr(res, "total_unique_checks_toggled_evaluated", 0)
        setattr(res, "union_size", 0)
        setattr(res, "search_size", 0)
        setattr(res, "llr_sort_len", 0)
        setattr(res, "sum_pattern_weights_generated", 0)
        setattr(res, "cluster_unsat_edges", int(cluster_unsat_edges))
        setattr(res, "cluster_pair_edges", int(cluster_pair_edges))
        setattr(res, "num_batches_evaluated", 0)
        setattr(res, "positions_packed_evaluated", 0)
        setattr(res, "batch_size_used", 0)
        setattr(res, "llr_source_used", str(llr_source_used))
        return res

    # Union of all cluster variables, then intersect with allowed_mask
    union_vars = np.unique(np.concatenate(clusters)).astype(np.int32)
    union_vars = union_vars[allowed_mask[union_vars]]
    L_full = int(union_vars.size)

    if L_full == 0:
        res = ClusterGrandResult(
            success=False,
            pattern_weight=-1,
            flipped_vars=np.array([], dtype=np.int32),
            patterns_tested=0,
            initial_syndrome_weight=initial_syndrome_weight,
            final_syndrome_weight=initial_syndrome_weight,
            initial_bit_errors=initial_bit_errors,
            final_bit_errors=initial_bit_errors,
            total_v2c_edge_visits=0,
            total_unique_checks_visited=0,
            total_unique_checks_toggled=0,
            patterns_generated=0,
        )
        setattr(res, "patterns_evaluated", 0)
        setattr(res, "total_v2c_edge_visits_evaluated", 0)
        setattr(res, "total_unique_checks_visited_evaluated", 0)
        setattr(res, "total_unique_checks_toggled_evaluated", 0)
        setattr(res, "union_size", int(L_full))
        setattr(res, "search_size", 0)
        setattr(res, "llr_sort_len", int(L_full))
        setattr(res, "sum_pattern_weights_generated", 0)
        setattr(res, "cluster_unsat_edges", int(cluster_unsat_edges))
        setattr(res, "cluster_pair_edges", int(cluster_pair_edges))
        setattr(res, "num_batches_evaluated", 0)
        setattr(res, "positions_packed_evaluated", 0)
        setattr(res, "batch_size_used", 0)
        setattr(res, "llr_source_used", str(llr_source_used))
        return res

    # AUTO-pick L if max_bits_from_cluster is None
    if cfg.max_bits_from_cluster is None:
        # keep number of generated patterns close to max_patterns
        over = float(getattr(cfg, "pattern_overgen_ratio", 1.02) or 1.02)
        target = max(1, int(round(over * int(cfg.max_patterns))))

        # Find largest L such that sum_{w=1..max_weight} C(L, w) <= target
        max_w = max(1, int(cfg.max_weight))
        L = 1
        while True:
            L_try = L + 1
            total = 0
            for w in range(1, max_w + 1):
                total += math.comb(L_try, w)
                if total > target:
                    break
            if total > target:
                break
            if L_try >= L_full:
                L = L_try
                break
            L = L_try

        # clamp
        L = int(min(max(L, 1), L_full))
        # Select L least reliable bits in the union
        abs_llr_union = np.abs(llr_for_sort[union_vars])
        order = np.argsort(abs_llr_union)
        search_vars = union_vars[order[:L]]
    else:
        # Order union bits by |LLR| and truncate by max_bits_from_cluster
        abs_llr_union = np.abs(llr_for_sort[union_vars])
        order = np.argsort(abs_llr_union)
        union_sorted = union_vars[order]

        L = int(L_full)
        if int(cfg.max_bits_from_cluster) < L_full:
            search_vars = union_sorted[:int(cfg.max_bits_from_cluster)]
            L = int(search_vars.size)
        else:
            search_vars = union_sorted
            L = int(L_full)

    if L == 0:
        res = ClusterGrandResult(
            success=False,
            pattern_weight=-1,
            flipped_vars=np.array([], dtype=np.int32),
            patterns_tested=0,
            initial_syndrome_weight=initial_syndrome_weight,
            final_syndrome_weight=initial_syndrome_weight,
            initial_bit_errors=initial_bit_errors,
            final_bit_errors=initial_bit_errors,
            total_v2c_edge_visits=0,
            total_unique_checks_visited=0,
            total_unique_checks_toggled=0,
            patterns_generated=0,
        )
        setattr(res, "patterns_evaluated", 0)
        setattr(res, "total_v2c_edge_visits_evaluated", 0)
        setattr(res, "total_unique_checks_visited_evaluated", 0)
        setattr(res, "total_unique_checks_toggled_evaluated", 0)
        setattr(res, "union_size", int(L_full))
        setattr(res, "search_size", int(L))
        setattr(res, "llr_sort_len", int(L_full))
        setattr(res, "sum_pattern_weights_generated", 0)
        setattr(res, "cluster_unsat_edges", int(cluster_unsat_edges))
        setattr(res, "cluster_pair_edges", int(cluster_pair_edges))
        setattr(res, "num_batches_evaluated", 0)
        setattr(res, "positions_packed_evaluated", 0)
        setattr(res, "batch_size_used", 0)
        setattr(res, "llr_source_used", str(llr_source_used))
        return res

    patterns_tested = 0
    patterns_evaluated = 0
    found = False
    found_weight = -1
    found_flipped = np.array([], dtype=np.int32)
    final_syn_weight = initial_syndrome_weight
    final_bit_errors = initial_bit_errors

    # ---- Counters (tested vs evaluated) ----
    total_edge_visits_tested = 0
    total_uniq_checks_visited_tested = 0
    total_uniq_checks_toggled_tested = 0

    total_edge_visits_eval = 0
    total_uniq_checks_visited_eval = 0
    total_uniq_checks_toggled_eval = 0

    # Batch/packing overhead proxy: total pattern positions packed (sum of weights)
    positions_packed_eval = 0
    num_batches_evaluated = 0
    batch_size_used = 0

    if cfg.max_weight <= 0:
        res = ClusterGrandResult(
            success=False,
            pattern_weight=-1,
            flipped_vars=np.array([], dtype=np.int32),
            patterns_tested=0,
            initial_syndrome_weight=initial_syndrome_weight,
            final_syndrome_weight=initial_syndrome_weight,
            initial_bit_errors=initial_bit_errors,
            final_bit_errors=initial_bit_errors,
            total_v2c_edge_visits=0,
            total_unique_checks_visited=0,
            total_unique_checks_toggled=0,
            patterns_generated=0,
        )
        setattr(res, "patterns_evaluated", 0)
        setattr(res, "total_v2c_edge_visits_evaluated", 0)
        setattr(res, "total_unique_checks_visited_evaluated", 0)
        setattr(res, "total_unique_checks_toggled_evaluated", 0)
        setattr(res, "union_size", int(L_full))
        setattr(res, "search_size", int(L))
        setattr(res, "llr_sort_len", int(L_full))
        setattr(res, "sum_pattern_weights_generated", 0)
        setattr(res, "cluster_unsat_edges", int(cluster_unsat_edges))
        setattr(res, "cluster_pair_edges", int(cluster_pair_edges))
        setattr(res, "num_batches_evaluated", 0)
        setattr(res, "positions_packed_evaluated", 0)
        setattr(res, "batch_size_used", 0)
        setattr(res, "llr_source_used", str(llr_source_used))
        return res

    max_w = min(int(cfg.max_weight), int(L))

    # ---- Build all patterns and order them by sum‑|LLR| ----
    pattern_items: List[tuple] = []
    abs_llr_local = np.abs(llr_for_sort[search_vars])

    # This counts the total number of abs-LLR terms summed across all generated patterns.
    # It is a direct proxy for "pattern cost computation" complexity.
    sum_pattern_weights_generated = 0

    for w in range(1, max_w + 1):
        for comb in itertools.combinations(range(L), w):
            # cost = sum_{i in comb} |LLR_i|
            # Hardware ops proxy: w reads + (w-1) adds (we store w; model can convert)
            sum_pattern_weights_generated += int(w)
            cost = float(abs_llr_local[list(comb)].sum())
            pattern_items.append((cost, w, comb))

    pattern_items.sort(key=lambda t: (t[0], t[1]))
    patterns_generated = int(len(pattern_items))

    if not pattern_items:
        res = ClusterGrandResult(
            success=False,
            pattern_weight=-1,
            flipped_vars=np.array([], dtype=np.int32),
            patterns_tested=0,
            initial_syndrome_weight=initial_syndrome_weight,
            final_syndrome_weight=initial_syndrome_weight,
            initial_bit_errors=initial_bit_errors,
            final_bit_errors=initial_bit_errors,
            total_v2c_edge_visits=0,
            total_unique_checks_visited=0,
            total_unique_checks_toggled=0,
            patterns_generated=0,
        )
        setattr(res, "patterns_evaluated", 0)
        setattr(res, "total_v2c_edge_visits_evaluated", 0)
        setattr(res, "total_unique_checks_visited_evaluated", 0)
        setattr(res, "total_unique_checks_toggled_evaluated", 0)
        setattr(res, "union_size", int(L_full))
        setattr(res, "search_size", int(L))
        setattr(res, "llr_sort_len", int(L_full))
        setattr(res, "sum_pattern_weights_generated", int(sum_pattern_weights_generated))
        setattr(res, "cluster_unsat_edges", int(cluster_unsat_edges))
        setattr(res, "cluster_pair_edges", int(cluster_pair_edges))
        setattr(res, "num_batches_evaluated", 0)
        setattr(res, "positions_packed_evaluated", 0)
        setattr(res, "batch_size_used", 0)
        setattr(res, "llr_source_used", str(llr_source_used))
        return res

    # ---- Pattern testing: batch-parallel (evaluated counters) or sequential (tested counters) ----
    use_batch = (
        NUMBA_AVAILABLE
        and hasattr(code_cfg, "_v2c_ptrs")
        and hasattr(code_cfg, "_v2c_checks")
        and getattr(cfg, "batch_size", 0) > 0
    )

    if use_batch:
        base_bits = hard_bits_snapshot.astype(np.uint8)
        true_c_bits = frame.c_bits.astype(np.uint8)
        search_vars_int = search_vars.astype(np.int64)

        base_syn = syndrome.astype(np.uint8)
        base_syn_w = np.int32(initial_syndrome_weight)
        base_bit_err = np.int32(initial_bit_errors)

        total_patterns = int(len(pattern_items))
        max_patterns = int(cfg.max_patterns)
        limit = int(min(total_patterns, max_patterns))
        batch_size = int(getattr(cfg, "batch_size", 256))
        if batch_size <= 0:
            batch_size = limit
        batch_size_used = int(batch_size)

        for start_idx in range(0, limit, batch_size):
            end_idx = min(start_idx + batch_size, limit)
            num_batch = end_idx - start_idx
            if num_batch <= 0:
                continue

            num_batches_evaluated += 1
            patterns_evaluated += int(num_batch)

            # Pack this batch (proxy cost: positions_packed_eval += sum(weights))
            total_positions = 0
            for i in range(start_idx, end_idx):
                total_positions += int(pattern_items[i][1])
            positions_packed_eval += int(total_positions)

            pattern_starts = np.zeros(num_batch, dtype=np.int32)
            pattern_lengths = np.zeros(num_batch, dtype=np.int32)
            pattern_positions = np.zeros(total_positions, dtype=np.int32)

            pos_ptr = 0
            for b in range(num_batch):
                _, w, comb = pattern_items[start_idx + b]
                pattern_starts[b] = pos_ptr
                pattern_lengths[b] = int(w)
                for lp in comb:
                    pattern_positions[pos_ptr] = int(lp)
                    pos_ptr += 1

            syn_w_arr, bit_err_arr, edge_arr, uniq_arr, tog_arr = _grand_eval_batch_numba_incremental(
                base_syn,
                base_syn_w,
                base_bit_err,
                base_bits,
                true_c_bits,
                search_vars_int,
                pattern_starts,
                pattern_lengths,
                pattern_positions,
                code_cfg._v2c_ptrs,
                code_cfg._v2c_checks,
            )

            # Hardware-evaluated counters: full batch always evaluated
            total_edge_visits_eval += int(edge_arr.sum())
            total_uniq_checks_visited_eval += int(np.maximum(uniq_arr, 0).sum())
            total_uniq_checks_toggled_eval += int(tog_arr.sum())

            # Find first success in this batch
            success_rel = -1
            for b in range(num_batch):
                if syn_w_arr[b] == 0:
                    success_rel = b
                    break

            if success_rel >= 0:
                # Tested counters: only up to success
                total_edge_visits_tested += int(edge_arr[:success_rel + 1].sum())
                total_uniq_checks_visited_tested += int(np.maximum(uniq_arr[:success_rel + 1], 0).sum())
                total_uniq_checks_toggled_tested += int(tog_arr[:success_rel + 1].sum())

                global_idx = start_idx + success_rel
                patterns_tested = int(global_idx + 1)

                _, w, comb = pattern_items[global_idx]
                flipped = [int(search_vars[pos]) for pos in comb]

                found = True
                found_weight = int(w)
                found_flipped = np.array(flipped, dtype=np.int32)
                final_syn_weight = 0
                be = int(bit_err_arr[success_rel])
                final_bit_errors = be if be >= 0 else int(initial_bit_errors)
                break
            else:
                # Tested counters: entire batch tested
                total_edge_visits_tested += int(edge_arr.sum())
                total_uniq_checks_visited_tested += int(np.maximum(uniq_arr, 0).sum())
                total_uniq_checks_toggled_tested += int(tog_arr.sum())
                patterns_tested = int(end_idx)

    else:
        # Sequential one‑by‑one testing (incremental membership + counters)
        for _, w, comb in pattern_items:
            patterns_tested += 1
            if patterns_tested > int(cfg.max_patterns):
                break

            flipped = [int(search_vars[pos]) for pos in comb]

            syn_w, e_cnt, uq_cnt, tg_cnt = _syndrome_weight_and_counts_after_flips_from_base(
                base_syndrome=syndrome,
                base_weight=int(initial_syndrome_weight),
                flipped_vars=flipped,
                code_cfg=code_cfg,
            )

            total_edge_visits_tested += int(e_cnt)
            total_uniq_checks_visited_tested += int(uq_cnt)
            total_uniq_checks_toggled_tested += int(tg_cnt)

            # In sequential mode, evaluated == tested
            patterns_evaluated = int(patterns_tested)
            total_edge_visits_eval = int(total_edge_visits_tested)
            total_uniq_checks_visited_eval = int(total_uniq_checks_visited_tested)
            total_uniq_checks_toggled_eval = int(total_uniq_checks_toggled_tested)

            if syn_w == 0:
                bit_err_cand = _bit_errors_after_flips_from_base(
                    base_bits=hard_bits_snapshot,
                    true_bits=frame.c_bits,
                    base_bit_errors=int(initial_bit_errors),
                    flipped_vars=flipped,
                )

                found = True
                found_weight = int(w)
                found_flipped = np.array(flipped, dtype=np.int32)
                final_syn_weight = 0
                final_bit_errors = int(bit_err_cand)
                break

    # Build result (keep legacy semantics: these are TESTED counters)
    res = ClusterGrandResult(
        success=bool(found),
        pattern_weight=int(found_weight) if found else -1,
        flipped_vars=found_flipped,
        patterns_tested=int(patterns_tested),
        initial_syndrome_weight=int(initial_syndrome_weight),
        final_syndrome_weight=int(final_syn_weight),
        initial_bit_errors=int(initial_bit_errors),
        final_bit_errors=int(final_bit_errors),
        total_v2c_edge_visits=int(total_edge_visits_tested),
        total_unique_checks_visited=int(total_uniq_checks_visited_tested),
        total_unique_checks_toggled=int(total_uniq_checks_toggled_tested),
        patterns_generated=int(patterns_generated),
    )

    # Attach evaluated counters + front-end meta for hardware-time model
    setattr(res, "patterns_evaluated", int(patterns_evaluated))
    setattr(res, "total_v2c_edge_visits_evaluated", int(total_edge_visits_eval))
    setattr(res, "total_unique_checks_visited_evaluated", int(total_uniq_checks_visited_eval))
    setattr(res, "total_unique_checks_toggled_evaluated", int(total_uniq_checks_toggled_eval))

    setattr(res, "union_size", int(L_full))
    setattr(res, "search_size", int(L))
    setattr(res, "llr_sort_len", int(L_full))

    setattr(res, "sum_pattern_weights_generated", int(sum_pattern_weights_generated))

    setattr(res, "cluster_unsat_edges", int(cluster_unsat_edges))
    setattr(res, "cluster_pair_edges", int(cluster_pair_edges))

    setattr(res, "num_batches_evaluated", int(num_batches_evaluated))
    setattr(res, "positions_packed_evaluated", int(positions_packed_eval))
    setattr(res, "batch_size_used", int(batch_size_used))

    setattr(res, "llr_source_used", str(llr_source_used))

    return res







# ==================== CELL 28 (DROP-IN REPLACEMENT) ====================
import os

def _get_int_env(name: str, default: int) -> int:
    v = os.environ.get(name, None)
    if v is None:
        return default
    try:
        return int(v)
    except Exception:
        return default

def _get_float_env(name: str, default: float) -> float:
    v = os.environ.get(name, None)
    if v is None:
        return default
    try:
        return float(v)
    except Exception:
        return default

# ---- Baseline GRAND (keep your current behavior) ----
grand_cfg_awgn = ClusterGrandConfig(
    max_weight=_get_int_env("GRAND_MAX_WEIGHT", 5),
    max_patterns=_get_int_env("GRAND_MAX_PATTERNS", 5000),
    max_bits_from_cluster=None,     # keep auto-pick L
    verbose=False,
    llr_source=os.environ.get("GRAND_LLR_SOURCE", "channel"),
    pattern_overgen_ratio=_get_float_env("GRAND_OVERGEN", 1.02),
    max_syndrome_weight_for_grand=None,
    batch_size=_get_int_env("GRAND_BATCH_SIZE", 256),
)

# ---- Boost GRAND (only for baseline-exhausted hard frames) ----
GRAND_USE_BOOST = bool(_get_int_env("GRAND_USE_BOOST", 1))

grand_cfg_awgn_boost = ClusterGrandConfig(
    max_weight=_get_int_env("GRAND_BOOST_MAX_WEIGHT", 5),
    max_patterns=_get_int_env("GRAND_BOOST_MAX_PATTERNS", 15000),
    max_bits_from_cluster=None,     # keep auto-pick L
    verbose=False,
    llr_source=os.environ.get("GRAND_LLR_SOURCE", "channel"),
    pattern_overgen_ratio=_get_float_env("GRAND_BOOST_OVERGEN", 1.02),
    # Optional: set to e.g. 0 or leave None; using None keeps boost always eligible
    max_syndrome_weight_for_grand=None,
    batch_size=_get_int_env("GRAND_BATCH_SIZE", 256),
)
# ======================================================================





### CELL number 28-B ###
import os
import math
from dataclasses import dataclass, asdict

def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    if v is None or str(v).strip() == "":
        return int(default)
    try:
        return int(float(v))
    except Exception:
        return int(default)

@dataclass
class HardwareTimingModel:
    # Global clock (MHz)
    fclk_mhz: int = 800

    # LDPC throughputs
    ldpc_edges_per_cycle: int = 64
    ldpc_bits_per_cycle_hd: int = 64
    ldpc_iter_overhead_cycles: int = 20

    # GRAND throughputs (membership test)
    grand_edges_per_cycle: int = 64
    grand_checks_per_cycle: int = 64
    grand_batch_overhead_cycles: int = 200

    # GRAND front-end (LLR sorting + pattern formation)
    grand_abs_per_cycle: int = 64
    grand_sort_elem_log2_per_cycle: int = 64
    grand_cost_add_per_cycle: int = 64
    grand_patsort_patlog2_per_cycle: int = 64

    # Optional: cluster clique-building proxy
    cluster_pair_edges_per_cycle: int = 0

def load_hw_model_from_env() -> HardwareTimingModel:
    return HardwareTimingModel(
        fclk_mhz=_env_int("HW_FCLK_MHZ", 800),

        ldpc_edges_per_cycle=_env_int("HW_LDPC_EDGES_PER_CYCLE", 64),
        ldpc_bits_per_cycle_hd=_env_int("HW_LDPC_BITS_PER_CYCLE_HD", 64),
        ldpc_iter_overhead_cycles=_env_int("HW_LDPC_ITER_OVERHEAD_CYCLES", 20),

        grand_edges_per_cycle=_env_int("HW_GRAND_EDGES_PER_CYCLE", 64),
        grand_checks_per_cycle=_env_int("HW_GRAND_CHECKS_PER_CYCLE", 64),
        grand_batch_overhead_cycles=_env_int("HW_GRAND_BATCH_OVERHEAD_CYCLES", 200),

        grand_abs_per_cycle=_env_int("HW_GRAND_ABS_PER_CYCLE", 64),
        grand_sort_elem_log2_per_cycle=_env_int("HW_GRAND_SORT_ELEMLOG2_PER_CYCLE", 64),
        grand_cost_add_per_cycle=_env_int("HW_GRAND_COST_ADD_PER_CYCLE", 64),
        grand_patsort_patlog2_per_cycle=_env_int("HW_GRAND_PATSORT_PATLOG2_PER_CYCLE", 64),

        cluster_pair_edges_per_cycle=_env_int("HW_CLUSTER_PAIR_EDGES_PER_CYCLE", 0),
    )

def _ceil_div(a: int, b: int) -> int:
    if b <= 0:
        raise ValueError("Throughput parameter must be > 0")
    if a <= 0:
        return 0
    return int((a + b - 1) // b)

def _safe_log2_int(n: int) -> int:
    """Return ceil(log2(n)) for n>=2, else 0."""
    if n <= 1:
        return 0
    return int(math.ceil(math.log2(float(n))))

def cycles_to_us(cycles: int, hw: HardwareTimingModel) -> float:
    """Convert cycles to microseconds (fclk_mhz cycles per microsecond)."""
    return float(cycles) / float(hw.fclk_mhz)

def _ldpc_total_edges(code_cfg: CodeConfig) -> int:
    """Total Tanner-graph edges E = |{(check,var): H[check,var]=1}|."""
    if hasattr(code_cfg, "_c2v_ptrs"):
        return int(code_cfg._c2v_ptrs[int(code_cfg.M)])
    # Fallback (slower)
    return int(sum(len(cv) for cv in code_cfg.checks_to_vars))

def ldpc_hw_cycles_frame(
    iter_used: int,
    code_cfg: CodeConfig,
    hw: HardwareTimingModel,
    final_vn2cn_executed: bool = False,
) -> int:
    """
    Cycle model for ONE LDPC decoding invocation on ONE frame.

    IMPORTANT:
      - This is an ALGORITHMIC hardware-intent model,
        NOT a model of Python overhead.

    Counted operations:
      (A) Message initialization (VN->CN): write E messages.
      (B) For each executed iteration:
            - check node update        : process E edges
            - variable node update     : process E edges
            - hard decision            : process N bits
            - syndrome computation     : process E edges
            - iteration control overhead (constant)
      (C) VN->CN update pass:
            - for iterations 1..(iter_used-1): ALWAYS executed
            - on the LAST iteration: executed only if the software actually ran it,
              controlled by final_vn2cn_executed.

    This makes the HW-cycle accounting match the *actual control flow* of the
    current software implementation:
      - if early-stop triggers, the last VN->CN update is skipped
      - if early-stop does NOT trigger (e.g. decode fails at max_iters),
        the last VN->CN update *is* executed by the current code.
    """
    it = int(iter_used) if iter_used is not None else 0
    if it <= 0:
        return 0

    N = int(code_cfg.N)
    E = _ldpc_total_edges(code_cfg)

    c_edge = _ceil_div(E, int(hw.ldpc_edges_per_cycle))
    c_hd = _ceil_div(N, int(hw.ldpc_bits_per_cycle_hd))

    # Init: VN->CN message init across all edges
    c_init = c_edge

    # Iteration core (excluding VN->CN)
    c_iter_core = (
        c_edge               # CN update
        + c_edge             # VN update
        + c_hd               # hard decision
        + c_edge             # syndrome compute
        + int(hw.ldpc_iter_overhead_cycles)
    )

    # VN->CN:
    # - Always for the first (it-1) iterations
    # - Plus the last one iff the software executed it (final_vn2cn_executed)
    c_vn2cn = c_edge * max(0, it - 1)
    if bool(final_vn2cn_executed):
        c_vn2cn += c_edge

    return int(c_init + it * c_iter_core + c_vn2cn)

def grand_hw_cycles_from_result(
    result: ClusterGrandResult,
    sim_cfg: SimulationConfig,
    hw: HardwareTimingModel
) -> int:
    """
    Cycle model for ONE GRAND (union-of-clusters) decoding invocation.

    IMPORTANT:
      - Uses the "evaluated" counters, which represent the workload actually
        executed by the chunked/batch-parallel engine. This is the correct
        quantity for serial-parallel (chunked) hardware timing.
      - Front-end costs (LLR abs+sort, pattern cost computation, pattern sort)
        are ALSO charged using metadata recorded by run_local_grand_on_union_of_clusters().
    """
    code_cfg = sim_cfg.code
    M = int(code_cfg.M)

    # --- Evaluated counters (batch-true workload) ---
    edge_visits = int(getattr(result, "total_v2c_edge_visits_evaluated",
                              getattr(result, "total_v2c_edge_visits", 0)))
    checks_toggled = int(getattr(result, "total_unique_checks_toggled_evaluated",
                                 getattr(result, "total_unique_checks_toggled", 0)))
    num_batches = int(getattr(result, "num_batches_evaluated", 0))
    positions_packed = int(getattr(result, "positions_packed_evaluated", 0))

    # --- Front-end meta (always generated, even if early success) ---
    llr_sort_len = int(getattr(result, "llr_sort_len", 0))
    search_sz = int(getattr(result, "search_size", 0))
    patterns_gen = int(getattr(result, "patterns_generated", 0))
    sumw_gen = int(getattr(result, "sum_pattern_weights_generated", 0))

    # --- Cluster extraction proxies ---
    cluster_unsat_edges = int(getattr(result, "cluster_unsat_edges", 0))
    cluster_pair_edges = int(getattr(result, "cluster_pair_edges", 0))

    # --- Throughputs ---
    epc = int(hw.grand_edges_per_cycle)
    cpc = int(hw.grand_checks_per_cycle)
    abs_pc = int(hw.grand_abs_per_cycle)
    sort_pc = int(hw.grand_sort_elem_log2_per_cycle)
    add_pc = int(hw.grand_cost_add_per_cycle)
    psort_pc = int(hw.grand_patsort_patlog2_per_cycle)

    cycles = 0

    # (0) Scan syndrome to identify unsatisfied checks (proxy = M checks)
    cycles += _ceil_div(M, cpc)

    # (1) Cluster extraction proxies
    cycles += _ceil_div(cluster_unsat_edges, epc)
    if int(hw.cluster_pair_edges_per_cycle) > 0:
        cycles += _ceil_div(cluster_pair_edges, int(hw.cluster_pair_edges_per_cycle))

    # (2) LLR abs computations:
    #     - abs for union bits (length llr_sort_len)
    #     - abs AGAIN for the truncated search set (length search_sz)
    cycles += _ceil_div(llr_sort_len, abs_pc)
    cycles += _ceil_div(search_sz, abs_pc)

    # (3) Sort union bits by |LLR| : O(n log2 n)
    cycles += _ceil_div(llr_sort_len * _safe_log2_int(llr_sort_len), sort_pc)

    # (4) Pattern cost computation: total number of |LLR| terms summed
    cycles += _ceil_div(sumw_gen, add_pc)

    # (5) Pattern ordering sort: O(P log2 P)
    cycles += _ceil_div(patterns_gen * _safe_log2_int(patterns_gen), psort_pc)

    # (6) Packing overhead proxy: sum of weights of evaluated patterns
    cycles += _ceil_div(positions_packed, add_pc)

    # (7) Membership test evaluation workload (evaluated counters)
    cycles += _ceil_div(edge_visits, epc)
    cycles += _ceil_div(checks_toggled, cpc)

    # (8) Chunk/batch overhead (serial-parallel engine granularity)
    cycles += int(num_batches) * int(hw.grand_batch_overhead_cycles)

    return int(cycles)

# A single global instance (each Loky process will have its own copy)
HW_MODEL = load_hw_model_from_env()
print("[HW model] ", asdict(HW_MODEL))




### CELL number 29 ###
from dataclasses import dataclass
from typing import Dict, Any, Optional

MAX_FRAMES_CAP = 1600

@dataclass
class AdaptiveMCConfig:
    """
    Configuration for adaptive Monte-Carlo simulations.

    target_frame_errors:
        Stop when this many frame errors have been observed
        (unless max_frames is hit first).

    min_frames:
        Reserved for future use (no minimum-frame requirement in current runs).

    max_frames:
        Hard cap on number of frames simulated.
    """
    target_frame_errors: int = 200
    min_frames: int = 0
    max_frames: int = MAX_FRAMES_CAP


def run_ldpc_min_sum_adaptive(
    sim_cfg: SimulationConfig,
    dec_cfg: DecoderConfig,
    mc_cfg: AdaptiveMCConfig,
    rng_seed: Optional[int] = None,
    label: Optional[str] = None,
    hw_model: Optional[HardwareTimingModel] = None,
) -> Dict[str, Any]:
    """
    Adaptive LDPC-only Monte-Carlo over AWGN.

    Hardware timing model:
      - NO CPU wall-time is used.
      - Per-frame LDPC cycles are computed from:
            * iter_used (early stopping / max-iters)
            * code Tanner-graph edge count E
            * throughput parameters in hw_model / environment variables
      - IMPORTANT detail:
            The last VN->CN update pass is charged iff the current *software*
            actually executed it. This occurs when early-stop did not trigger
            (e.g., failure at max_iters, or early_stop=False).
    """
    if hw_model is None:
        hw_model = HW_MODEL

    if rng_seed is None:
        rng_seed = sim_cfg.rng_seed_global + 1234

    global_rng = np.random.default_rng(rng_seed)

    N = sim_cfg.code.N
    max_frames = int(mc_cfg.max_frames)
    target_fe = int(mc_cfg.target_frame_errors)

    per_frame_errs = []
    per_frame_iters = []
    per_frame_hw_cycles = []
    per_frame_hw_time_us = []

    total_bits = 0
    total_bit_errs = 0
    frame_errors = 0
    total_unsat_checks = 0
    total_iters = 0

    total_hw_cycles = 0

    frame_id = 0
    while True:
        if frame_id >= max_frames:
            break

        frame = run_single_frame_awgn(sim_cfg, frame_id, global_rng)

        # ---- LDPC decode ----
        ldpc_min_sum_decoder_frame(frame, sim_cfg, dec_cfg)

        num_err = int(frame.error_positions_final.size)
        unsat = int(frame.syndrome_final.sum())
        it_used = int(frame.iter_used if frame.iter_used is not None else 0)

        # ---- Hardware cycles / time ----
        # If early-stop did NOT trigger, the software executed the last VN->CN pass.
        final_vn2cn_executed = bool((not dec_cfg.early_stop) or (unsat != 0))

        hw_cycles = ldpc_hw_cycles_frame(
            it_used,
            sim_cfg.code,
            hw_model,
            final_vn2cn_executed=final_vn2cn_executed,
        )
        hw_time_us = cycles_to_us(hw_cycles, hw_model)

        # Accumulate
        per_frame_errs.append(num_err)
        per_frame_iters.append(it_used)
        per_frame_hw_cycles.append(hw_cycles)
        per_frame_hw_time_us.append(hw_time_us)

        total_bits += int(N)
        total_bit_errs += num_err
        total_unsat_checks += unsat
        total_iters += it_used
        total_hw_cycles += hw_cycles

        if num_err > 0:
            frame_errors += 1

        frame_id += 1

        # Stopping condition
        if frame_errors >= target_fe:
            break

    num_frames = frame_id
    if num_frames == 0:
        return {
            "ber": 0.0,
            "fer": 0.0,
            "avg_unsat_checks": 0.0,
            "avg_iters": 0.0,
            "num_frames": 0,
            "frame_errors": 0,
            "per_frame_errs": np.array([], dtype=np.int32),
            "per_frame_iters": np.array([], dtype=np.int32),
            "per_frame_hw_cycles": np.array([], dtype=np.int64),
            "per_frame_hw_time_us": np.array([], dtype=np.float64),
            "avg_hw_cycles_per_frame": 0.0,
            "avg_hw_time_us_per_frame": 0.0,
        }

    ber = total_bit_errs / total_bits
    fer = frame_errors / num_frames
    avg_unsat_checks = total_unsat_checks / num_frames
    avg_iters = total_iters / num_frames

    avg_hw_cycles_per_frame = total_hw_cycles / num_frames
    avg_hw_time_us_per_frame = cycles_to_us(avg_hw_cycles_per_frame, hw_model)

    if label is None:
        label = (
            f"LDPC-only, max_iters={dec_cfg.max_iters}, "
            f"early_stop={dec_cfg.early_stop}"
        )

    print("\n=== Adaptive LDPC-only Monte-Carlo (AWGN) ===")
    print(f"Decoder label                 : {label}")
    print(f"SNR (dB)                      : {sim_cfg.channel.snr_db:.2f}")
    print(f"Frames simulated              : {num_frames}")
    print(f"Frame errors                  : {frame_errors} (target={target_fe})")
    print(f"Bit error rate (BER)          : {ber:.3e}")
    print(f"Frame error rate (FER)        : {fer:.3e}")
    print(f"Avg LDPC iterations/frame     : {avg_iters:.2f}")
    print(f"Avg HW cycles/frame           : {avg_hw_cycles_per_frame:.2f}")
    print(f"Avg HW decode time/frame      : {avg_hw_time_us_per_frame:.2f} µs")
    print(f"HW model (fclk_mhz)            : {hw_model.fclk_mhz:.1f} MHz")

    return {
        "ber": float(ber),
        "fer": float(fer),
        "avg_unsat_checks": float(avg_unsat_checks),
        "avg_iters": float(avg_iters),
        "num_frames": int(num_frames),
        "frame_errors": int(frame_errors),
        "per_frame_errs": np.array(per_frame_errs, dtype=np.int32),
        "per_frame_iters": np.array(per_frame_iters, dtype=np.int32),
        "per_frame_hw_cycles": np.array(per_frame_hw_cycles, dtype=np.int64),
        "per_frame_hw_time_us": np.array(per_frame_hw_time_us, dtype=np.float64),
        "avg_hw_cycles_per_frame": float(avg_hw_cycles_per_frame),
        "avg_hw_time_us_per_frame": float(avg_hw_time_us_per_frame),
        "hw_model": asdict(hw_model),
    }






### CELL number 30 ###
from typing import Dict, Any, Optional

def run_hybrid_ldpc_grand_adaptive(
    sim_cfg: SimulationConfig,
    dec_cfg_stage1: DecoderConfig,
    grand_cfg: ClusterGrandConfig,
    snapshot_iter: int,
    mc_cfg: AdaptiveMCConfig,
    rng_seed: Optional[int] = None,
    label: Optional[str] = None,
    hw_model: Optional[HardwareTimingModel] = None,
) -> Dict[str, Any]:
    """
    Hybrid decoder (two-stage):

      Stage-1: LDPC (normalized min-sum) with early stopping, up to max_iters.
      Stage-2: If stage-1 does NOT converge (syndrome != 0),
               run GRAND over the union-of-clusters induced by the snapshot syndrome
               at iteration = snapshot_iter.

    Hardware timing model:
      - NO CPU wall-time is used.
      - Stage-1 cycles are computed from iter_used and the code edge count.
        The last VN->CN pass is charged iff the software executed it:
           * early_stop=False  -> always executed
           * early_stop=True   -> executed only if the stage-1 decode did NOT converge
                                (syn_w != 0).
      - Stage-2 cycles use the *evaluated* (batch-true) GRAND counters:
            total_v2c_edge_visits_evaluated
            total_unique_checks_toggled_evaluated
            num_batches_evaluated
        plus GRAND front-end metadata:
            llr_sort_len, search_size, patterns_generated, sum_pattern_weights_generated,
            cluster_unsat_edges, cluster_pair_edges, positions_packed_evaluated.
    """
    if hw_model is None:
        hw_model = HW_MODEL

    if label is None:
        label = f"hyb: LDPC({dec_cfg_stage1.max_iters})+GRAND (snap={snapshot_iter})"

    if rng_seed is None:
        rng_seed = sim_cfg.rng_seed_global + 900 + int(snapshot_iter)

    rng = np.random.default_rng(rng_seed)

    N = int(sim_cfg.code.N)
    max_frames = int(mc_cfg.max_frames)
    target_fe = int(mc_cfg.target_frame_errors)

    # ---- Stage-1 (LDPC) stats ----
    total_bit_errs_stage1 = 0
    frame_errs_stage1 = 0
    total_iters_stage1 = 0

    # ---- Final (LDPC+GRAND) stats ----
    total_bit_errs_after = 0
    frame_errs_after = 0

    # ---- Hardware cycles ----
    total_hw_cycles_stage1 = 0
    total_hw_cycles_grand = 0
    total_hw_cycles_total = 0

    per_frame_iters_stage1 = []
    per_frame_stage1_failed = []

    per_frame_hw_cycles_stage1 = []
    per_frame_hw_cycles_grand = []
    per_frame_hw_cycles_total = []

    # GRAND logs (evaluated workload + front-end)
    per_frame_patterns_tested = []
    per_frame_patterns_evaluated = []
    per_frame_grand_edge_visits_eval = []
    per_frame_grand_checks_toggled_eval = []
    per_frame_grand_num_batches = []
    per_frame_grand_llr_sort_len = []
    per_frame_grand_search_size = []
    per_frame_grand_patterns_generated = []
    per_frame_grand_sumw_generated = []
    per_frame_grand_positions_packed = []
    per_frame_cluster_unsat_edges = []
    per_frame_cluster_pair_edges = []

    n_frames = 0
    frame_id = 0

    while True:
        if frame_id >= max_frames:
            break
        if frame_errs_after >= target_fe:
            break

        # ---- Generate frame ----
        frame = run_single_frame_awgn(sim_cfg, frame_id, rng)

        # ---- Stage-1 LDPC ----
        ldpc_min_sum_decoder_frame(frame, sim_cfg, dec_cfg_stage1)

        it1 = int(frame.iter_used if frame.iter_used is not None else 0)
        total_iters_stage1 += it1
        per_frame_iters_stage1.append(it1)

        be1 = int(frame.error_positions_final.size)
        total_bit_errs_stage1 += be1
        if be1 > 0:
            frame_errs_stage1 += 1

        syn_w = int(frame.syndrome_final.sum())
        stage1_failed = (syn_w != 0)
        per_frame_stage1_failed.append(bool(stage1_failed))

        # ---- Stage-1 HW cycles ----
        final_vn2cn_executed_stage1 = bool((not dec_cfg_stage1.early_stop) or (syn_w != 0))

        hw_c_stage1 = ldpc_hw_cycles_frame(
            it1,
            sim_cfg.code,
            hw_model,
            final_vn2cn_executed=final_vn2cn_executed_stage1,
        )

        # Defaults for stage-2
        hw_c_grand = 0
        be_after = be1

        # Defaults for GRAND logs
        pt = 0
        pe = 0
        evis = 0
        ctog = 0
        nb = 0
        llrs = 0
        ss = 0
        pg = 0
        sw = 0
        posp = 0
        cu_e = 0
        cu_p = 0



        # ---- Stage-2 GRAND ----
        if stage1_failed:
            try:
                res = run_local_grand_on_union_of_clusters(
                    frame=frame,
                    sim_cfg=sim_cfg,
                    snapshot_iter=int(snapshot_iter),
                    cfg=grand_cfg,
                )
            except Exception as e:
                print(f"[WARN] GRAND failed to run on frame {frame_id} at snap={snapshot_iter}: {e}")
                res = None

            # If baseline GRAND exhausted its search and failed, optionally boost
            if (res is not None) and (not bool(res.success)) and ("GRAND_USE_BOOST" in globals()) and GRAND_USE_BOOST:
                pt1 = int(getattr(res, "patterns_tested", 0))
                pg1 = int(getattr(res, "patterns_generated", 0))
                cap1 = int(getattr(grand_cfg, "max_patterns", pt1))

                exhausted = (pg1 > 0) and (pt1 >= min(pg1, cap1))

                if exhausted and ("grand_cfg_awgn_boost" in globals()):
                    try:
                        res2 = run_local_grand_on_union_of_clusters(
                            frame=frame,
                            sim_cfg=sim_cfg,
                            snapshot_iter=int(snapshot_iter),
                            cfg=grand_cfg_awgn_boost,
                        )
                    except Exception as e:
                        print(f"[WARN] BOOST GRAND failed on frame {frame_id} at snap={snapshot_iter}: {e}")
                        res2 = None

                    if res2 is not None:
                        # Combine HW cycles (you actually executed both searches)
                        hw_c_grand = grand_hw_cycles_from_result(res,  sim_cfg, hw_model) + \
                                    grand_hw_cycles_from_result(res2, sim_cfg, hw_model)

                        # Combine logs (so tails reflect total work)
                        pt2 = int(getattr(res2, "patterns_tested", 0))
                        pe2 = int(getattr(res2, "patterns_evaluated", pt2))

                        pt = int(getattr(res, "patterns_tested", 0)) + pt2
                        pe = int(getattr(res, "patterns_evaluated", int(getattr(res, "patterns_tested", 0)))) + pe2

                        # Prefer boosted result for success/failure
                        if bool(res2.success):
                            be_after = int(res2.final_bit_errors)
                        else:
                            be_after = be1

                        # Replace res with res2 so metadata below reflects the boosted attempt
                        res = res2

            if res is not None:
                # If hw_c_grand wasn't already set by the boost-combine path, compute it
                if hw_c_grand == 0:
                    hw_c_grand = grand_hw_cycles_from_result(res, sim_cfg, hw_model)

                if bool(res.success):
                    be_after = int(res.final_bit_errors)
                else:
                    be_after = be1

                # Logs (evaluated workload is the correct one for hardware time)
                if pt == 0:
                    pt = int(getattr(res, "patterns_tested", 0))
                if pe == 0:
                    pe = int(getattr(res, "patterns_evaluated", pt))

                evis = int(getattr(res, "total_v2c_edge_visits_evaluated",
                                getattr(res, "total_v2c_edge_visits", 0)))
                ctog = int(getattr(res, "total_unique_checks_toggled_evaluated",
                                getattr(res, "total_unique_checks_toggled", 0)))
                nb = int(getattr(res, "num_batches_evaluated", 0))

                # Front-end meta (from the final attempt)
                llrs = int(getattr(res, "llr_sort_len", 0))
                ss = int(getattr(res, "search_size", 0))
                pg = int(getattr(res, "patterns_generated", 0))
                sw = int(getattr(res, "sum_pattern_weights_generated", 0))
                posp = int(getattr(res, "positions_packed_evaluated", 0))

                # Cluster proxies
                cu_e = int(getattr(res, "cluster_unsat_edges", 0))
                cu_p = int(getattr(res, "cluster_pair_edges", 0))


        # ---- Accumulate final stats ----
        total_bit_errs_after += be_after
        if be_after > 0:
            frame_errs_after += 1

        hw_c_total = int(hw_c_stage1) + int(hw_c_grand)

        total_hw_cycles_stage1 += int(hw_c_stage1)
        total_hw_cycles_grand += int(hw_c_grand)
        total_hw_cycles_total += int(hw_c_total)

        per_frame_hw_cycles_stage1.append(int(hw_c_stage1))
        per_frame_hw_cycles_grand.append(int(hw_c_grand))
        per_frame_hw_cycles_total.append(int(hw_c_total))

        per_frame_patterns_tested.append(pt)
        per_frame_patterns_evaluated.append(pe)
        per_frame_grand_edge_visits_eval.append(evis)
        per_frame_grand_checks_toggled_eval.append(ctog)
        per_frame_grand_num_batches.append(nb)

        per_frame_grand_llr_sort_len.append(llrs)
        per_frame_grand_search_size.append(ss)
        per_frame_grand_patterns_generated.append(pg)
        per_frame_grand_sumw_generated.append(sw)
        per_frame_grand_positions_packed.append(posp)

        per_frame_cluster_unsat_edges.append(cu_e)
        per_frame_cluster_pair_edges.append(cu_p)

        n_frames += 1
        frame_id += 1

    if n_frames <= 0:
        return {
            "label": label,
            "snr_db": float(sim_cfg.channel.snr_db),
            "n_frames": 0,
            "ber_ldpc": 0.0,
            "fer_ldpc": 0.0,
            "ber_after": 0.0,
            "fer_after": 0.0,
            "ldpc_iters_hybrid_avg": 0.0,
            "avg_hw_cycles_stage1_per_frame": 0.0,
            "avg_hw_cycles_grand_per_frame": 0.0,
            "avg_hw_cycles_total_per_frame": 0.0,
            "avg_hw_time_stage1_us_per_frame": 0.0,
            "avg_hw_time_grand_us_per_frame": 0.0,
            "avg_hw_time_total_us_per_frame": 0.0,
            "hw_model": asdict(hw_model),
        }

    # Stage-1 metrics
    ber_ldpc = total_bit_errs_stage1 / (n_frames * N)
    fer_ldpc = frame_errs_stage1 / n_frames
    avg_iters_stage1 = total_iters_stage1 / n_frames

    # Final metrics
    ber_after = total_bit_errs_after / (n_frames * N)
    fer_after = frame_errs_after / n_frames

    # HW averages
    avg_hw_cycles_stage1 = total_hw_cycles_stage1 / n_frames
    avg_hw_cycles_grand = total_hw_cycles_grand / n_frames
    avg_hw_cycles_total = total_hw_cycles_total / n_frames

    avg_hw_time_stage1_us = cycles_to_us(avg_hw_cycles_stage1, hw_model)
    avg_hw_time_grand_us = cycles_to_us(avg_hw_cycles_grand, hw_model)
    avg_hw_time_total_us = cycles_to_us(avg_hw_cycles_total, hw_model)

    print("\n=== Adaptive HYBRID Monte-Carlo (AWGN) ===")
    print(f"Decoder label                 : {label}")
    print(f"SNR (dB)                      : {sim_cfg.channel.snr_db:.2f}")
    print(f"Frames simulated              : {n_frames}")
    print(f"Final frame errors            : {frame_errs_after} (target={target_fe})")
    print(f"Stage-1 FER                   : {fer_ldpc:.3e}")
    print(f"Final FER (LDPC+GRAND)        : {fer_after:.3e}")
    print(f"Avg stage-1 iters/frame       : {avg_iters_stage1:.2f}")
    print(f"Avg HW time/frame (stage-1)   : {avg_hw_time_stage1_us:.2f} µs")
    print(f"Avg HW time/frame (GRAND)     : {avg_hw_time_grand_us:.2f} µs")
    print(f"Avg HW time/frame (total)     : {avg_hw_time_total_us:.2f} µs")

    return {
        "label": label,
        "snr_db": float(sim_cfg.channel.snr_db),
        "n_frames": int(n_frames),

        # Stage-1 only
        "ber_ldpc": float(ber_ldpc),
        "fer_ldpc": float(fer_ldpc),
        "ldpc_iters_hybrid_avg": float(avg_iters_stage1),

        # Final hybrid
        "ber_after": float(ber_after),
        "fer_after": float(fer_after),

        # HW averages
        "avg_hw_cycles_stage1_per_frame": float(avg_hw_cycles_stage1),
        "avg_hw_cycles_grand_per_frame": float(avg_hw_cycles_grand),
        "avg_hw_cycles_total_per_frame": float(avg_hw_cycles_total),

        "avg_hw_time_stage1_us_per_frame": float(avg_hw_time_stage1_us),
        "avg_hw_time_grand_us_per_frame": float(avg_hw_time_grand_us),
        "avg_hw_time_total_us_per_frame": float(avg_hw_time_total_us),

        # Per-frame HW cycles
        "per_frame_hw_cycles_stage1": np.array(per_frame_hw_cycles_stage1, dtype=np.int64),
        "per_frame_hw_cycles_grand": np.array(per_frame_hw_cycles_grand, dtype=np.int64),
        "per_frame_hw_cycles_total": np.array(per_frame_hw_cycles_total, dtype=np.int64),

        # Per-frame stage-1 logs
        "per_frame_iters_stage1": np.array(per_frame_iters_stage1, dtype=np.int32),
        "per_frame_stage1_failed": np.array(per_frame_stage1_failed, dtype=np.bool_),

        # Per-frame GRAND logs (evaluated)
        "per_frame_patterns_tested": np.array(per_frame_patterns_tested, dtype=np.int32),
        "per_frame_patterns_evaluated": np.array(per_frame_patterns_evaluated, dtype=np.int32),
        "per_frame_grand_edge_visits_evaluated": np.array(per_frame_grand_edge_visits_eval, dtype=np.int64),
        "per_frame_grand_checks_toggled_evaluated": np.array(per_frame_grand_checks_toggled_eval, dtype=np.int64),
        "per_frame_grand_num_batches_evaluated": np.array(per_frame_grand_num_batches, dtype=np.int32),

        # Front-end meta
        "per_frame_grand_llr_sort_len": np.array(per_frame_grand_llr_sort_len, dtype=np.int32),
        "per_frame_grand_search_size": np.array(per_frame_grand_search_size, dtype=np.int32),
        "per_frame_grand_patterns_generated": np.array(per_frame_grand_patterns_generated, dtype=np.int64),
        "per_frame_grand_sum_pattern_weights_generated": np.array(per_frame_grand_sumw_generated, dtype=np.int64),
        "per_frame_grand_positions_packed_evaluated": np.array(per_frame_grand_positions_packed, dtype=np.int64),

        # Cluster proxies
        "per_frame_cluster_unsat_edges": np.array(per_frame_cluster_unsat_edges, dtype=np.int64),
        "per_frame_cluster_pair_edges": np.array(per_frame_cluster_pair_edges, dtype=np.int64),

        "hw_model": asdict(hw_model),
    }






### CELL number 30-B ##########################################################################################################################
# Publication-run overrides (multi-SNR + realistic adaptive MC stopping)
# Stop rule per SNR: 200 frame errors OR 160000 frames cap.

import os

# Option A (default): multi-SNR sweep in one job (EDIT this list as needed)
snr_sweep_global = [2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.75]

# Option B (optional): run ONE SNR per Slurm job by exporting SNR_DB
# Example: export SNR_DB=3.0
snr_env = os.environ.get("SNR_DB", "").strip()
if snr_env:
    snr_sweep_global = [float(snr_env)]

mc_cfg = AdaptiveMCConfig(
    target_frame_errors=200,
    min_frames=0,
    max_frames=160000,
)


### CELL number 31 ###
import csv
import pickle

def _dist_stats(arr) -> dict:
    """Return mean/p95/p99/max for a 1D array; NaNs if empty."""
    a = np.asarray(arr)
    if a.size == 0:
        return {"mean": np.nan, "p95": np.nan, "p99": np.nan, "max": np.nan}
    a = a.astype(np.float64, copy=False)
    return {
        "mean": float(a.mean()),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }

def _cycles_to_us_arr(cycles_arr, hw_model_dict) -> np.ndarray:
    a = np.asarray(cycles_arr)
    if a.size == 0:
        return np.array([], dtype=np.float64)
    fclk = float(hw_model_dict.get("fclk_mhz", np.nan))
    if not np.isfinite(fclk) or fclk <= 0:
        return np.array([], dtype=np.float64)
    return a.astype(np.float64, copy=False) / fclk  # cycles_to_us == cycles / fclk_mhz

def save_awgn_results(
    results: Dict[float, Dict[str, Any]],
    output_dir: str,
    prefix: str = "awgn_adaptive_hw",
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    base_name = f"{prefix}_{timestamp}"

    # ---- RAW pickle (unchanged) ----
    pkl_path = os.path.join(output_dir, base_name + "_raw.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)

    # ---- Mean-only summary (unchanged) ----
    csv_path = os.path.join(output_dir, base_name + "_summary.csv")
    fieldnames = [
        "snr_db",
        "decoder",
        "ber",
        "fer",
        "avg_iters",
        "avg_hw_time_us",
        "avg_hw_cycles",
        "avg_hw_time_stage1_us",
        "avg_hw_time_grand_us",
        "ber_stage1",
        "fer_stage1",
    ]

    with open(csv_path, "w", newline="") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=fieldnames)
        writer.writeheader()

        for snr in sorted(results.keys()):
            stats_all = results[snr]
            for dec_name, stats in stats_all.items():
                row = {
                    "snr_db": float(snr),
                    "decoder": str(dec_name),
                    "ber": np.nan,
                    "fer": np.nan,
                    "avg_iters": np.nan,
                    "avg_hw_time_us": np.nan,
                    "avg_hw_cycles": np.nan,
                    "avg_hw_time_stage1_us": np.nan,
                    "avg_hw_time_grand_us": np.nan,
                    "ber_stage1": np.nan,
                    "fer_stage1": np.nan,
                }

                if str(dec_name).startswith("ldpc"):
                    row["ber"] = float(stats.get("ber", np.nan))
                    row["fer"] = float(stats.get("fer", np.nan))
                    row["avg_iters"] = float(stats.get("avg_iters", np.nan))
                    row["avg_hw_cycles"] = float(stats.get("avg_hw_cycles_per_frame", np.nan))
                    row["avg_hw_time_us"] = float(stats.get("avg_hw_time_us_per_frame", np.nan))
                    row["avg_hw_time_stage1_us"] = row["avg_hw_time_us"]
                    row["avg_hw_time_grand_us"] = 0.0
                else:
                    row["ber"] = float(stats.get("ber_after", np.nan))
                    row["fer"] = float(stats.get("fer_after", np.nan))
                    row["avg_iters"] = float(stats.get("ldpc_iters_hybrid_avg", np.nan))
                    row["avg_hw_cycles"] = float(stats.get("avg_hw_cycles_total_per_frame", np.nan))
                    row["avg_hw_time_us"] = float(stats.get("avg_hw_time_total_us_per_frame", np.nan))
                    row["avg_hw_time_stage1_us"] = float(stats.get("avg_hw_time_stage1_us_per_frame", np.nan))
                    row["avg_hw_time_grand_us"] = float(stats.get("avg_hw_time_grand_us_per_frame", np.nan))
                    row["ber_stage1"] = float(stats.get("ber_ldpc", np.nan))
                    row["fer_stage1"] = float(stats.get("fer_ldpc", np.nan))

                writer.writerow(row)

    # ---- NEW: tails + patterns summary ----
    tails_path = os.path.join(output_dir, base_name + "_summary_tails.csv")
    tails_fields = [
        "snr_db", "decoder", "n_frames",
        "ber", "fer", "avg_iters",

        # Total HW cycles/time tails
        "hw_cycles_mean", "hw_cycles_p95", "hw_cycles_p99", "hw_cycles_max",
        "hw_time_us_mean", "hw_time_us_p95", "hw_time_us_p99", "hw_time_us_max",

        # Hybrid decomposition (NaN for LDPC-only)
        "ber_stage1", "fer_stage1", "grand_invocation_rate",
        "stage1_cycles_mean", "stage1_cycles_p95", "stage1_cycles_p99", "stage1_cycles_max",
        "grand_cycles_mean", "grand_cycles_p95", "grand_cycles_p99", "grand_cycles_max",

        # GRAND pattern stats (overall; NaN for LDPC-only)
        "patterns_tested_mean", "patterns_tested_p95", "patterns_tested_p99", "patterns_tested_max",
        "patterns_evaluated_mean", "patterns_evaluated_p95", "patterns_evaluated_p99", "patterns_evaluated_max",

        # GRAND pattern stats conditional on GRAND invoked (stage1_failed==True)
        "patterns_tested_mean_if_grand", "patterns_tested_p95_if_grand", "patterns_tested_p99_if_grand", "patterns_tested_max_if_grand",
        "patterns_evaluated_mean_if_grand", "patterns_evaluated_p95_if_grand", "patterns_evaluated_p99_if_grand", "patterns_evaluated_max_if_grand",
    ]

    with open(tails_path, "w", newline="") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=tails_fields)
        writer.writeheader()

        for snr in sorted(results.keys()):
            stats_all = results[snr]
            for dec_name, stats in stats_all.items():
                dec_name = str(dec_name)
                hw_model_dict = stats.get("hw_model", {}) if isinstance(stats, dict) else {}

                row = {k: np.nan for k in tails_fields}
                row["snr_db"] = float(snr)
                row["decoder"] = dec_name

                if dec_name.startswith("ldpc"):
                    n_frames = int(stats.get("num_frames", 0))
                    row["n_frames"] = n_frames
                    row["ber"] = float(stats.get("ber", np.nan))
                    row["fer"] = float(stats.get("fer", np.nan))
                    row["avg_iters"] = float(stats.get("avg_iters", np.nan))

                    cyc = np.asarray(stats.get("per_frame_hw_cycles", []), dtype=np.int64)
                    t_us = np.asarray(stats.get("per_frame_hw_time_us", []), dtype=np.float64)
                    cyc_s = _dist_stats(cyc)
                    t_s = _dist_stats(t_us)

                    row["hw_cycles_mean"] = cyc_s["mean"]
                    row["hw_cycles_p95"]  = cyc_s["p95"]
                    row["hw_cycles_p99"]  = cyc_s["p99"]
                    row["hw_cycles_max"]  = cyc_s["max"]

                    row["hw_time_us_mean"] = t_s["mean"]
                    row["hw_time_us_p95"]  = t_s["p95"]
                    row["hw_time_us_p99"]  = t_s["p99"]
                    row["hw_time_us_max"]  = t_s["max"]

                    # LDPC-only: stage1 == total, grand == 0
                    row["ber_stage1"] = row["ber"]
                    row["fer_stage1"] = row["fer"]
                    row["grand_invocation_rate"] = 0.0

                    row["stage1_cycles_mean"] = row["hw_cycles_mean"]
                    row["stage1_cycles_p95"]  = row["hw_cycles_p95"]
                    row["stage1_cycles_p99"]  = row["hw_cycles_p99"]
                    row["stage1_cycles_max"]  = row["hw_cycles_max"]

                    row["grand_cycles_mean"] = 0.0
                    row["grand_cycles_p95"]  = 0.0
                    row["grand_cycles_p99"]  = 0.0
                    row["grand_cycles_max"]  = 0.0

                else:
                    n_frames = int(stats.get("n_frames", 0))
                    row["n_frames"] = n_frames
                    row["ber"] = float(stats.get("ber_after", np.nan))
                    row["fer"] = float(stats.get("fer_after", np.nan))
                    row["avg_iters"] = float(stats.get("ldpc_iters_hybrid_avg", np.nan))

                    row["ber_stage1"] = float(stats.get("ber_ldpc", np.nan))
                    row["fer_stage1"] = float(stats.get("fer_ldpc", np.nan))

                    cyc_stage1 = np.asarray(stats.get("per_frame_hw_cycles_stage1", []), dtype=np.int64)
                    cyc_grand  = np.asarray(stats.get("per_frame_hw_cycles_grand",  []), dtype=np.int64)
                    cyc_total  = np.asarray(stats.get("per_frame_hw_cycles_total",  []), dtype=np.int64)

                    # Total tails
                    cyc_s = _dist_stats(cyc_total)
                    row["hw_cycles_mean"] = cyc_s["mean"]
                    row["hw_cycles_p95"]  = cyc_s["p95"]
                    row["hw_cycles_p99"]  = cyc_s["p99"]
                    row["hw_cycles_max"]  = cyc_s["max"]

                    t_us_total = _cycles_to_us_arr(cyc_total, hw_model_dict)
                    t_s = _dist_stats(t_us_total)
                    row["hw_time_us_mean"] = t_s["mean"]
                    row["hw_time_us_p95"]  = t_s["p95"]
                    row["hw_time_us_p99"]  = t_s["p99"]
                    row["hw_time_us_max"]  = t_s["max"]

                    # Decomposition tails
                    s1 = _dist_stats(cyc_stage1)
                    g  = _dist_stats(cyc_grand)
                    row["stage1_cycles_mean"] = s1["mean"]
                    row["stage1_cycles_p95"]  = s1["p95"]
                    row["stage1_cycles_p99"]  = s1["p99"]
                    row["stage1_cycles_max"]  = s1["max"]
                    row["grand_cycles_mean"]  = g["mean"]
                    row["grand_cycles_p95"]   = g["p95"]
                    row["grand_cycles_p99"]   = g["p99"]
                    row["grand_cycles_max"]   = g["max"]

                    # GRAND invocation + pattern stats
                    stage1_failed = np.asarray(stats.get("per_frame_stage1_failed", []), dtype=np.bool_)
                    if stage1_failed.size > 0:
                        row["grand_invocation_rate"] = float(stage1_failed.mean())
                    else:
                        row["grand_invocation_rate"] = np.nan

                    pt = np.asarray(stats.get("per_frame_patterns_tested", []), dtype=np.int64)
                    pe = np.asarray(stats.get("per_frame_patterns_evaluated", []), dtype=np.int64)

                    pt_s = _dist_stats(pt)
                    pe_s = _dist_stats(pe)
                    row["patterns_tested_mean"] = pt_s["mean"]
                    row["patterns_tested_p95"]  = pt_s["p95"]
                    row["patterns_tested_p99"]  = pt_s["p99"]
                    row["patterns_tested_max"]  = pt_s["max"]

                    row["patterns_evaluated_mean"] = pe_s["mean"]
                    row["patterns_evaluated_p95"]  = pe_s["p95"]
                    row["patterns_evaluated_p99"]  = pe_s["p99"]
                    row["patterns_evaluated_max"]  = pe_s["max"]

                    if stage1_failed.size > 0 and pt.size == stage1_failed.size:
                        pt_if = pt[stage1_failed]
                        pe_if = pe[stage1_failed]
                    else:
                        pt_if = np.array([], dtype=np.int64)
                        pe_if = np.array([], dtype=np.int64)

                    pt_if_s = _dist_stats(pt_if)
                    pe_if_s = _dist_stats(pe_if)

                    row["patterns_tested_mean_if_grand"] = pt_if_s["mean"]
                    row["patterns_tested_p95_if_grand"]  = pt_if_s["p95"]
                    row["patterns_tested_p99_if_grand"]  = pt_if_s["p99"]
                    row["patterns_tested_max_if_grand"]  = pt_if_s["max"]

                    row["patterns_evaluated_mean_if_grand"] = pe_if_s["mean"]
                    row["patterns_evaluated_p95_if_grand"]  = pe_if_s["p95"]
                    row["patterns_evaluated_p99_if_grand"]  = pe_if_s["p99"]
                    row["patterns_evaluated_max_if_grand"]  = pe_if_s["max"]

                writer.writerow(row)

    print(f"[save_awgn_results] Wrote raw results : {pkl_path}")
    print(f"[save_awgn_results] Wrote mean summary: {csv_path}")
    print(f"[save_awgn_results] Wrote tails summary: {tails_path}")



### CELL number 32 ###
import re
import zlib
import csv as _csv

def _parse_csv_float_list(s: str):
    s = (s or "").strip()
    if not s:
        return None
    out = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.append(float(tok))
    return out if out else None

def _stable_u32_seed_from_string(s: str) -> int:
    return int(zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF)

def _snr_sweep_from_env(default_list):
    env = os.environ.get("SNR_SWEEP", "").strip()
    parsed = _parse_csv_float_list(env)
    if parsed is not None:
        return parsed
    return list(default_list)

def _mc_cfg_from_env(default_mc_cfg: AdaptiveMCConfig) -> AdaptiveMCConfig:
    return AdaptiveMCConfig(
        target_frame_errors=_env_int("TARGET_FRAME_ERRORS", int(default_mc_cfg.target_frame_errors)),
        min_frames=int(default_mc_cfg.min_frames),
        max_frames=_env_int("MAX_FRAMES", int(default_mc_cfg.max_frames)),
    )

def _make_random_interleaver(N: int, seed: int) -> InterleaverConfig:
    rng = np.random.default_rng(int(seed))
    pattern = rng.permutation(int(N)).astype(np.int32, copy=False)
    return create_interleaver_from_pattern(pattern, name=f"randperm_seed{seed}_N{N}")

def _5g_lifting_size_sets():
    # 3GPP TS 38.212 lifting sizes grouped into 8 sets (set index 0..7)
    return [
        [2, 4, 8, 16, 32, 64, 128, 256],
        [3, 6, 12, 24, 48, 96, 192, 384],
        [5, 10, 20, 40, 80, 160, 320],
        [7, 14, 28, 56, 112, 224],
        [9, 18, 36, 72, 144, 288],
        [11, 22, 44, 88, 176, 352],
        [13, 26, 52, 104, 208],
        [15, 30, 60, 120, 240],
    ]

def _5g_set_index_from_z(Z: int) -> int:
    Z = int(Z)
    for s_idx, zs in enumerate(_5g_lifting_size_sets()):
        if Z in zs:
            return s_idx
    raise ValueError(f"Invalid 5G lifting factor Z={Z}. Not found in TS 38.212 lifting-size sets.")

def _load_5g_bg_entries(csv_path: str):
    """
    Parse 5G basegraph CSV in the same sparse format used by Sionna:
      Row index ; Column index ; Set0 ; Set1 ; ... ; Set7
    Row index can be blank, meaning "same as previous row".
    Returns: (mb, nb, entries) where entries is list of (r, c, shifts[8]).
    """
    entries = []
    cur_r = None
    max_r = -1
    max_c = -1

    with open(csv_path, "r", newline="") as f:
        reader = _csv.reader(f, delimiter=";")
        # Skip first two header lines
        next(reader, None)
        next(reader, None)

        for row in reader:
            if not row or len(row) < 3:
                continue

            r0 = row[0].strip() if len(row) > 0 else ""
            c0 = row[1].strip() if len(row) > 1 else ""
            if r0 != "":
                cur_r = int(float(r0))
            if cur_r is None:
                continue
            if c0 == "":
                continue
            c_ind = int(float(c0))

            shifts = []
            for k in range(8):
                idx = 2 + k
                tok = row[idx].strip() if idx < len(row) else ""
                shifts.append(int(float(tok)) if tok != "" else 0)

            entries.append((cur_r, c_ind, shifts))
            if cur_r > max_r:
                max_r = cur_r
            if c_ind > max_c:
                max_c = c_ind

    mb = max_r + 1
    nb = max_c + 1
    return mb, nb, entries

def build_5g_qc_code_cfg(
    bg: str,
    Z: int,
    csv_dir: str,
    interleaver_seed: int = 2025,
) -> Tuple[CodeConfig, InterleaverConfig]:
    """
    Build a 5G-style QC-LDPC Tanner graph (pure lifted basegraph).

    IMPORTANT: this is NOT full TS 38.212 rate-matching; it is the lifted BG Tanner graph.
    Encoding mode: all-zero (no generator-matrix construction).
    """
    bg = str(bg).strip().lower()
    Z = int(Z)

    if bg not in ("bg1", "bg2"):
        raise ValueError(f"LDPC_5G_BG must be bg1 or bg2, got: {bg}")

    csv_name = "5G_bg1.csv" if bg == "bg1" else "5G_bg2.csv"
    csv_path = os.path.join(str(csv_dir), csv_name)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"5G basegraph CSV not found: {csv_path}")

    set_idx = _5g_set_index_from_z(Z)
    mb, nb, entries = _load_5g_bg_entries(csv_path)

    N = nb * Z
    M = mb * Z
    K = N - M
    rate = float(K) / float(N)

    # Build checks_to_vars adjacency
    c2v_lists = [[] for _ in range(M)]
    for r, c, shifts in entries:
        p = int(shifts[set_idx]) % Z
        base_check = int(r) * Z
        base_var = int(c) * Z
        for i in range(Z):
            chk = base_check + i
            var = base_var + ((i + p) % Z)
            c2v_lists[chk].append(var)

    checks_to_vars = [np.asarray(lst, dtype=np.int32) for lst in c2v_lists]

    # Build vars_to_checks and edge positions
    v2c_lists = [[] for _ in range(N)]
    v2c_ep_lists = [[] for _ in range(N)]
    for chk in range(M):
        vs = checks_to_vars[chk]
        for local_e, v in enumerate(vs):
            v_int = int(v)
            v2c_lists[v_int].append(chk)
            v2c_ep_lists[v_int].append(local_e)

    vars_to_checks = [np.asarray(lst, dtype=np.int32) for lst in v2c_lists]
    var_to_checks_edge_pos = [np.asarray(lst, dtype=np.int32) for lst in v2c_ep_lists]

    code_name = f"5g_{bg}_Z{Z}_N{N}_K{K}_R{rate:.3f}"
    code_cfg = CodeConfig(
        code_name=code_name,
        N=int(N),
        K=int(K),
        rate=float(rate),
        H_path=None,
        checks_to_vars=checks_to_vars,
        vars_to_checks=vars_to_checks,
        var_to_checks_edge_pos=var_to_checks_edge_pos,
    )
    code_cfg.M = int(M)
    code_cfg.encoder_mode = "all_zero"

    prepare_code_for_fast_decoding(code_cfg)

    interleaver = _make_random_interleaver(N, interleaver_seed)
    return code_cfg, interleaver

def build_gallager36_code_cfg(
    N: int,
    interleaver_seed: int = 2025,
    rng_seed_H: int = 2025,
    dv: int = 3,
    dc: int = 6,
) -> Tuple[CodeConfig, InterleaverConfig]:
    """
    Textbook-style (dv,dc) regular LDPC using a configuration-model Tanner graph.

    Encoding mode: all-zero (no generator-matrix construction).
    """
    N = int(N)
    dv = int(dv)
    dc = int(dc)
    if (N * dv) % dc != 0:
        raise ValueError(f"Need (N*dv) divisible by dc. Got N={N}, dv={dv}, dc={dc}.")

    M = (N * dv) // dc
    K = N - M
    rate = float(K) / float(N)

    rng = np.random.default_rng(int(rng_seed_H))
    total_edges = N * dv

    # Socket model: random pairing of variable sockets and check sockets
    var_sockets = np.repeat(np.arange(N, dtype=np.int32), dv)
    chk_sockets = np.repeat(np.arange(M, dtype=np.int32), dc)
    rng.shuffle(var_sockets)
    rng.shuffle(chk_sockets)

    c2v_lists = [[] for _ in range(M)]
    for e in range(total_edges):
        chk = int(chk_sockets[e])
        var = int(var_sockets[e])
        c2v_lists[chk].append(var)

    checks_to_vars = [np.asarray(lst, dtype=np.int32) for lst in c2v_lists]

    v2c_lists = [[] for _ in range(N)]
    v2c_ep_lists = [[] for _ in range(N)]
    for chk in range(M):
        vs = checks_to_vars[chk]
        for local_e, v in enumerate(vs):
            v_int = int(v)
            v2c_lists[v_int].append(chk)
            v2c_ep_lists[v_int].append(local_e)

    vars_to_checks = [np.asarray(lst, dtype=np.int32) for lst in v2c_lists]
    var_to_checks_edge_pos = [np.asarray(lst, dtype=np.int32) for lst in v2c_ep_lists]

    code_name = f"gallager36_N{N}_K{K}_R{rate:.3f}"
    code_cfg = CodeConfig(
        code_name=code_name,
        N=int(N),
        K=int(K),
        rate=float(rate),
        H_path=None,
        checks_to_vars=checks_to_vars,
        vars_to_checks=vars_to_checks,
        var_to_checks_edge_pos=var_to_checks_edge_pos,
    )
    code_cfg.M = int(M)
    code_cfg.encoder_mode = "all_zero"

    prepare_code_for_fast_decoding(code_cfg)

    interleaver = _make_random_interleaver(N, interleaver_seed)
    return code_cfg, interleaver

def _sanitize_prefix(s: str) -> str:
    s = str(s)
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s if s else "awgn_adaptive_hw"


def _set_blas_threads_env_defaults():
    """Prevent BLAS/OpenMP oversubscription when we also use Numba + multiprocessing."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, "1")


def _snr_parallel_plan(snr_sweep: List[float], total_threads: int):
    """Plan SNR-parallelism (processes over SNRs + Numba threads inside each process).

    Environment knobs (all optional):
      - PARALLEL_OVER_SNR: 1/0 (default 1)
      - SNR_PARALLEL_JOBS: number of processes (default auto)
      - SNR_THREADS_PER_WORKER: Numba threads per worker (default auto)
      - SNR_MIN_THREADS_PER_WORKER: minimum threads/worker for auto plan (default 8)
      - JOBLIB_BACKEND: loky|multiprocessing (default loky)
    """
    n_tasks = int(len(snr_sweep))
    total_threads = int(max(1, total_threads))

    if n_tasks <= 1:
        return False, 1, total_threads, "serial"

    if not JOBLIB_AVAILABLE:
        return False, 1, total_threads, "serial"

    if _env_int("PARALLEL_OVER_SNR", 1) != 1:
        return False, 1, total_threads, "serial"

    backend = (os.environ.get("JOBLIB_BACKEND", "loky") or "loky").strip().lower()
    if backend not in ("loky", "multiprocessing"):
        backend = "loky"

    # User overrides
    n_jobs_env = _env_int("SNR_PARALLEL_JOBS", 0)
    t_per_env = _env_int("SNR_THREADS_PER_WORKER", 0)
    min_threads = max(1, _env_int("SNR_MIN_THREADS_PER_WORKER", 8))

    if t_per_env > 0:
        threads_per_job = int(max(1, min(t_per_env, total_threads)))
        n_jobs = int(max(1, min(n_tasks, total_threads // threads_per_job)))
        if n_jobs_env > 0:
            n_jobs = int(max(1, min(n_tasks, n_jobs_env)))
            threads_per_job = int(max(1, total_threads // n_jobs))
    else:
        if n_jobs_env > 0:
            n_jobs = int(max(1, min(n_tasks, n_jobs_env)))
        else:
            n_jobs = int(max(1, min(n_tasks, total_threads // min_threads)))
        threads_per_job = int(max(1, total_threads // n_jobs))

    n_jobs = int(max(1, min(n_tasks, n_jobs)))
    threads_per_job = int(max(1, min(total_threads, threads_per_job)))

    # Parallel only if at least 2 processes
    use_parallel = (n_jobs > 1)
    return use_parallel, n_jobs, threads_per_job, backend


def run_awgn_sweep_for_code(
    code_cfg: CodeConfig,
    interleaver: InterleaverConfig,
    snr_sweep: List[float],
    mc_cfg_local: AdaptiveMCConfig,
    output_dir: str,
    alpha: float = 0.8,
) -> Dict[float, Dict[str, Any]]:
    """Run AWGN sweeps and save outputs via save_awgn_results.

    Parallelism:
      - per-kernel Numba parallelism (already in the decoder + GRAND kernels)
      - OPTIONAL process-level parallelism over SNRs (joblib), with Numba threads
        partitioned across workers to saturate the SLURM allocation.
    """
    _set_blas_threads_env_defaults()

    stage1_list = list(stage1_iters_list_awgn) if "stage1_iters_list_awgn" in globals() else [4, 8, 15]
    baseline_ldpc_list = [20, 40, 100]
    ldpc_list = sorted(set(baseline_ldpc_list + stage1_list))

    base_seed = _env_int("RNG_SEED_GLOBAL", 12345) + _stable_u32_seed_from_string(code_cfg.code_name)

    # Total threads available (as detected in CELL 1); fallback to SLURM/OS
    total_threads = int(globals().get("NUMBA_THREADS", 0) or _detect_num_threads())
    use_parallel, n_jobs, threads_per_job, backend = _snr_parallel_plan(snr_sweep, total_threads)

    if use_parallel:
        print(f"[run_awgn_sweep_for_code] SNR-parallel ON: n_jobs={n_jobs}, threads/worker={threads_per_job}, backend={backend}")
    else:
        # Serial: give Numba the full thread budget
        if NUMBA_AVAILABLE and set_num_threads is not None:
            try:
                set_num_threads(total_threads)
            except Exception:
                pass
        print(f"[run_awgn_sweep_for_code] SNR-parallel OFF (serial); Numba threads={total_threads}")

    def _run_one_snr(snr_db: float):
        snr_db = float(snr_db)

        # In a worker process: partition Numba threads to avoid oversubscription
        if use_parallel and NUMBA_AVAILABLE and set_num_threads is not None:
            try:
                set_num_threads(int(threads_per_job))
            except Exception:
                pass

        sim_cfg_local = SimulationConfig(
            code=code_cfg,
            channel=ChannelConfig(name="AWGN", snr_db=snr_db),
            interleaver=interleaver,
            rng_seed_global=int(base_seed),
            snapshot_iters=[4, 8, 12, 15, 40],
        )

        per_snr = {}

        # LDPC-only
        for it in ldpc_list:
            dec_name = f"ldpc{it}"
            seed = int((base_seed + int(round(snr_db * 100.0)) + it) & 0xFFFFFFFF)
            dec_cfg = DecoderConfig(max_iters=int(it), alpha=float(alpha), early_stop=True)
            per_snr[dec_name] = run_ldpc_min_sum_adaptive(
                sim_cfg=sim_cfg_local,
                dec_cfg=dec_cfg,
                mc_cfg=mc_cfg_local,
                rng_seed=seed,
                label=dec_name,
            )

        # Hybrid
        for it in stage1_list:
            dec_name = f"hyb{int(it)}"
            seed = int((base_seed + 10_000 + int(round(snr_db * 100.0)) + int(it)) & 0xFFFFFFFF)
            dec_cfg = DecoderConfig(max_iters=int(it), alpha=float(alpha), early_stop=True)
            per_snr[dec_name] = run_hybrid_ldpc_grand_adaptive(
                sim_cfg=sim_cfg_local,
                dec_cfg_stage1=dec_cfg,
                grand_cfg=grand_cfg_awgn,
                snapshot_iter=int(it),
                mc_cfg=mc_cfg_local,
                rng_seed=seed,
                label=dec_name,
            )

        return snr_db, per_snr

    results: Dict[float, Dict[str, Any]] = {}

    if use_parallel:
        tasks = Parallel(n_jobs=n_jobs, backend=backend, prefer="processes", batch_size=1)(
            delayed(_run_one_snr)(snr_db) for snr_db in snr_sweep
        )
        for snr_db, per_snr in tasks:
            results[float(snr_db)] = per_snr
    else:
        for snr_db in snr_sweep:
            snr_db_f, per_snr = _run_one_snr(snr_db)
            results[float(snr_db_f)] = per_snr

    prefix = _sanitize_prefix(f"awgn_{code_cfg.code_name}_hw")
    save_awgn_results(results, output_dir=output_dir, prefix=prefix)
    return results


def _run_experiments_main():
    # Guarded entry point for SLURM (safe for joblib multiprocessing)
    if int(float(os.environ.get("RUN_EXPERIMENTS", "0") or "0")) != 1:
        return

    run_codes_env = os.environ.get("RUN_CODES", "").strip()
    run_codes = [c.strip().lower() for c in run_codes_env.split(",") if c.strip()] if run_codes_env else []

    if not run_codes:
        run_codes = ["hw4_sys"]

    snr_sweep = _snr_sweep_from_env(snr_sweep_global)
    mc_cfg_local = _mc_cfg_from_env(mc_cfg)

    out_dir = os.environ.get("RESULTS_DIR", "./results")
    os.makedirs(out_dir, exist_ok=True)

    interleaver_seed = _env_int("INTERLEAVER_SEED", 2025)

    print(f"[RUN_EXPERIMENTS] codes={run_codes}  snr_sweep={snr_sweep}  out_dir={out_dir}")
    print(f"[RUN_EXPERIMENTS] mc_cfg={mc_cfg_local}")

    for code_token in run_codes:
        if code_token not in ("hw4_sys", "hw4", "systematic", "sysldpc"):
            print(f"[RUN_EXPERIMENTS] WARNING: unknown RUN_CODES token '{code_token}' -> skipping.")
            continue

        # ------------------------------------------------------------
        # HW4-style systematic LDPC: build H = [A | P] on the fly
        # N=8448, K=4224, dv_info=3, dv_parity_extra=1, seed=2025
        # ------------------------------------------------------------
        code_cfg_local = CodeConfig(
            code_name="5G_NR_BG1_example_N8448_R05",  # keep name consistent with your earlier scripts
            N=8448,
            K=4224,
            rate=0.5,
            H_path=None,
        )

        dv_info = _env_int("SYS_DV_INFO", 3)
        dv_par_extra = _env_int("SYS_DV_PARITY_EXTRA", 1)
        h_seed = _env_int("SYS_H_SEED", 2025)

        build_systematic_ldpc_H(code_cfg_local, dv_info=dv_info, dv_parity_extra=dv_par_extra, rng_seed=h_seed)
        code_cfg_local.encoder_mode = "systematic"
        prepare_code_for_fast_decoding(code_cfg_local)

        # Interleaver: same seed style; pattern is reproducible
        rng_ilv = np.random.default_rng(int(interleaver_seed))
        pat = rng_ilv.permutation(code_cfg_local.N).astype(np.int64, copy=False)
        interleaver_local = create_interleaver_from_pattern(pat, name=f"random_perm_seed{interleaver_seed}_N{code_cfg_local.N}")


        print(f"[RUN_EXPERIMENTS] Built code: {code_cfg_local.code_name}")
        run_awgn_sweep_for_code(
            code_cfg=code_cfg_local,
            interleaver=interleaver_local,
            snr_sweep=snr_sweep,
            mc_cfg_local=mc_cfg_local,
            output_dir=out_dir,
            alpha=0.8,
        )


if __name__ == "__main__":
    _run_experiments_main()
