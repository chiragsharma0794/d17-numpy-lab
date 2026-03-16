import numpy as np

# -----------------------------------------------------------------------
# Part D: AI-Augmented Task — IQR-based outlier detection
# -----------------------------------------------------------------------

# PROMPT USED (Claude):
# "Write a NumPy function that performs IQR-based outlier detection on
# each column of a 2D array, replacing outliers with the column median."
#
# AI OUTPUT (copy-pasted):
# ─────────────────────────────────────────────────────────────────────
# def iqr_replace_outliers(arr):
#     q1 = np.percentile(arr, 25, axis=0)
#     q3 = np.percentile(arr, 75, axis=0)
#     iqr = q3 - q1
#     lower = q1 - 1.5 * iqr
#     upper = q3 + 1.5 * iqr
#     medians = np.median(arr, axis=0)
#     result = arr.copy()
#     for i in range(arr.shape[1]):
#         col = result[:, i]
#         outlier_mask = (col < lower[i]) | (col > upper[i])
#         col[outlier_mask] = medians[i]
#     return result
# ─────────────────────────────────────────────────────────────────────
#
# CRITICAL EVALUATION:
# The IQR math is correct (Tukey's 1.5×IQR rule), the function does
# return a copy (not in-place), and it handles the replacement logic
# correctly. The big issue is the loop over columns — it's iterating
# with  for i in range(arr.shape[1])  which is exactly what the
# assignment asks us to avoid. For a wide matrix (hundreds of columns)
# this will be noticeably slower than a fully vectorized version.
#
# Another miss: it doesn't handle the edge case where IQR = 0 (a column
# where Q1 = Q3, meaning at least 50% of values are identical). In that
# case lower = upper = Q1 = Q3, so nearly every value outside the constant
# plateau gets flagged as an outlier and replaced, which is probably wrong.
# A constant-valued column should just be left alone.
#
# The fix is to mask out zero-IQR columns from replacement and to
# eliminate the loop by broadcasting the masks across all columns at once.


def iqr_replace_outliers(arr: np.ndarray) -> np.ndarray:
    """
    Replace outliers in each column with the column median.
    Outliers are defined by Tukey's rule: outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR].
    Columns with IQR = 0 (constant columns) are left untouched.
    Fully vectorized — no loops.

    Returns a copy, does not modify the original.
    """
    result = arr.copy().astype(float)

    q1  = np.percentile(result, 25, axis=0)   # shape (n_cols,)
    q3  = np.percentile(result, 75, axis=0)
    iqr = q3 - q1

    lower   = q1 - 1.5 * iqr
    upper   = q3 + 1.5 * iqr
    medians = np.median(result, axis=0)

    # boolean mask shape (n_rows, n_cols) — True where value is outlier
    # broadcasting: lower/upper are (n_cols,) → compared against (n_rows, n_cols)
    outlier_mask = (result < lower) | (result > upper)

    # don't replace anything in zero-IQR columns
    # iqr == 0 has shape (n_cols,) → broadcast to (n_rows, n_cols) with [np.newaxis]
    zero_iqr_cols = (iqr == 0)[np.newaxis, :]       # shape (1, n_cols)
    outlier_mask  = outlier_mask & ~zero_iqr_cols   # clear those columns

    # replace: np.where with medians broadcast across rows
    result = np.where(outlier_mask, medians, result)

    return result


# --- tests ---

print("Test 1: known outliers")
rng = np.random.default_rng(42)
clean = rng.normal(0, 1, (100, 3))
# inject obvious outliers
clean[0, 0]  = 999.0
clean[50, 1] = -888.0
clean[99, 2] = 500.0

cleaned = iqr_replace_outliers(clean)
print(f"  Col 0 max before: {clean[:,0].max():.1f}  after: {cleaned[:,0].max():.4f}")
print(f"  Col 1 min before: {clean[:,1].min():.1f}  after: {cleaned[:,1].min():.4f}")
print(f"  Col 2 max before: {clean[:,2].max():.1f}  after: {cleaned[:,2].max():.4f}")
print(f"  Original unchanged? {not np.shares_memory(clean, cleaned)}")

print("\nTest 2: constant column (IQR = 0) — should stay unchanged")
X = np.array([[1.0, 5.0, 1.0],
              [2.0, 5.0, 1.0],
              [3.0, 5.0, 1.0],
              [100.0, 5.0, 1.0],   # outlier in col 0
              [4.0, 5.0, 1.0]])
out = iqr_replace_outliers(X)
print(f"  Col 1 (all 5s) unchanged? {np.all(out[:,1] == 5.0)}")
print(f"  Col 2 (all 1s) unchanged? {np.all(out[:,2] == 1.0)}")
print(f"  Col 0 outlier replaced?   {out[3,0] != 100.0}")
print("  Result:\n", out)

print("\nTest 3: no outliers — array should be identical")
normal = rng.normal(0, 1, (50, 4))
result = iqr_replace_outliers(normal)
# some values near the fence might get replaced; count changes
n_changed = (normal != result).sum()
print(f"  Values changed: {n_changed} (expect very few for normal data)")
