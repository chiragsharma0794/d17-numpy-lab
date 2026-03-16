import numpy as np
import time

# -----------------------------------------------------------------------
# Part C: Interview Ready
# -----------------------------------------------------------------------

# Q1 — explain the slow loop, rewrite in one line, estimate speedup
print("=" * 55)
print("Q1: Vectorization vs nested loops")
print("=" * 55)

print("""
Why the loop version is slow:

  The original code uses two nested Python for-loops that touch every
  element one at a time — that's n*m iterations of the Python interpreter
  itself, each of which has significant overhead (bytecode dispatch,
  type checks, memory allocation for the result list). For a 1000×1000
  matrix that's 1,000,000 Python loop iterations.

  NumPy operations like (data + 1)**2 run in compiled C/Fortran code
  that processes the entire array in a single vectorized call. The CPU
  can also use SIMD (Single Instruction Multiple Data) instructions to
  compute multiple elements simultaneously. There's no Python overhead
  per element — just one function call that hands control to compiled code.

  Estimated speedup for 1000×1000: typically 50–200×, depending on CPU.
  The loop version also builds a Python list one .append() at a time
  before converting to an array at the end — that's extra memory churn
  on top of the loop cost.

The expression  data[i][j]**2 + 2*data[i][j] + 1  is just (x+1)² :
""")

data = np.random.randn(1000, 1000)

# time the loop version (using a smaller matrix to not wait too long)
small = data[:100, :100]
t0 = time.perf_counter()
result_loop = []
for i in range(len(small)):
    for j in range(len(small[0])):
        result_loop.append(small[i][j] ** 2 + 2 * small[i][j] + 1)
result_loop = np.array(result_loop).reshape(small.shape)
t_loop = time.perf_counter() - t0

# vectorized version — one line
t0 = time.perf_counter()
result_vec = (data + 1) ** 2
t_vec = time.perf_counter() - t0

# time the loop extrapolated vs full vectorized
t0 = time.perf_counter()
result_small_vec = (small + 1) ** 2
t_small_vec = time.perf_counter() - t0

print(f"  Loop (100×100)    : {t_loop*1000:.2f} ms")
print(f"  Vectorized (100×100): {t_small_vec*1000:.3f} ms")
speedup = t_loop / t_small_vec if t_small_vec > 0 else 9999
print(f"  Speedup (100×100) : ~{speedup:.0f}×")
print(f"\n  Vectorized one-liner: result = (data + 1) ** 2")
print(f"  Correctness check: {np.allclose(result_loop, result_small_vec)}")


# Q2 — k nearest neighbours, fully vectorized
print("\n" + "=" * 55)
print("Q2: k_nearest()")
print("=" * 55)

def k_nearest(data: np.ndarray, point: np.ndarray, k: int) -> np.ndarray:
    """
    Return indices of k closest points to 'point' in 'data'.

    data : (n, 2) array of 2D points
    point: (2,)  query point
    k    : number of nearest neighbours to return

    Approach:
      1. Subtract point from every row (broadcasting)
      2. Square and sum across columns → squared Euclidean distance
      3. argsort gives indices that would sort distances ascending
      4. Take first k indices
    """
    diffs     = data - point                     # (n, 2) — broadcast (2,) over rows
    sq_dists  = (diffs ** 2).sum(axis=1)         # (n,)   — sum over x,y
    sorted_idx = np.argsort(sq_dists)            # ascending order
    return sorted_idx[:k]

# test
np.random.seed(7)
points = np.random.randn(20, 2)
query  = np.array([0.0, 0.0])
nn3    = k_nearest(points, query, k=3)

print("Query point:", query)
print("3 nearest neighbour indices:", nn3)
print("Their coordinates:")
for idx in nn3:
    dist = np.sqrt(((points[idx] - query) ** 2).sum())
    print(f"  [{idx}] {points[idx].round(3)}  dist={dist:.4f}")


# Q3 — debug the column normalization code
print("\n" + "=" * 55)
print("Q3: Debug column normalization")
print("=" * 55)

print("""
Original buggy code:
  data  = np.random.randn(100, 5)
  means = data.mean(axis=1)    # Line A  ← BUG 1
  stds  = data.std(axis=1)     # Line B  ← BUG 2
  normalized = (data - means) / stds   # Line C  ← BUG 3

BUG 1 & 2 — wrong axis:
  axis=1 computes the mean/std across the 5 columns for each row,
  giving shape (100,). That's row statistics, not column statistics.
  For column normalization we need the mean/std across the 100 rows
  for each column → axis=0, giving shape (5,).

BUG 3 — broadcasting fails:
  means has shape (100,) after the wrong axis. When NumPy tries
  `data - means` it pads means to (1, 100) and can't broadcast
  against (100, 5) because dim 1 is 100 vs 5 — mismatch.
  Even if axis were correct, the result of axis=0 has shape (5,)
  which broadcasts fine against (100, 5) as (1, 5). But with axis=1
  we'd need keepdims=True or an explicit reshape to (100, 1).
  The cleanest fix is just to use axis=0 — no reshape needed.
""")

# corrected version
data_c = np.random.randn(100, 5)
means  = data_c.mean(axis=0)    # FIX 1: axis=0 → shape (5,)
stds   = data_c.std(axis=0)     # FIX 2: axis=0 → shape (5,)
# FIX 3: broadcasting now works — (5,) broadcasts over (100, 5) as (1, 5)
normalized = (data_c - means) / stds

print("Corrected normalized stats (each column should be ~N(0,1)):")
print("  Column means:", normalized.mean(axis=0).round(6))
print("  Column stds :", normalized.std(axis=0).round(6))
print("  Shape:", normalized.shape)

print("\n" + "=" * 55)
print("Part C complete.")
print("=" * 55)
