import numpy as np

# -----------------------------------------------------------------------
# Part B: NumPy Linear Algebra deep dive
# -----------------------------------------------------------------------

print("=" * 55)
print("Task 1: Matrix operations")
print("=" * 55)

# using a matrix that's nicely invertible
A = np.array([[4, 2, 1],
              [1, 3, 2],
              [0, 1, 5]], dtype=float)

det_A   = np.linalg.det(A)
inv_A   = np.linalg.inv(A)
eig_vals, eig_vecs = np.linalg.eig(A)

print("Matrix A:")
print(A)
print(f"\nDeterminant: {det_A:.4f}")
print("\nInverse A:")
print(inv_A.round(4))
print("\nEigenvalues:", eig_vals.round(4))

# verify A @ A_inv = I
product = A @ inv_A
is_identity = np.allclose(product, np.eye(3))
print(f"\nA @ A_inv ≈ Identity? {is_identity}")
print("Product (should be eye):")
print(product.round(6))

print("\n" + "=" * 55)
print("Task 2: Solve linear system")
print("=" * 55)

# 2x + 3y = 8
# 4x +  y = 10
# expressed as Ax = b
A_sys = np.array([[2, 3],
                  [4, 1]], dtype=float)
b     = np.array([8, 10], dtype=float)

solution = np.linalg.solve(A_sys, b)
print("System:  2x + 3y = 8")
print("         4x +  y = 10")
print(f"\nSolution: x = {solution[0]:.4f},  y = {solution[1]:.4f}")

# verify by plugging back
check = A_sys @ solution
print(f"Verify A @ solution = {check}  (should be {b})")
print("Match?", np.allclose(check, b))

print("\n" + "=" * 55)
print("Task 3: SVD — research notes")
print("=" * 55)
print("""
SVD (Singular Value Decomposition) decomposes any matrix M into three
matrices: M = U Σ Vᵀ, where U and V are orthonormal and Σ is diagonal
with non-negative real values called singular values.

In ML it's most well-known as the engine behind PCA (Principal Component
Analysis) — by keeping only the top-k singular values you project high-
dimensional data into a lower-dimensional space that preserves most of
the variance. This is why np.linalg.svd is what sklearn's TruncatedSVD
uses under the hood.

Recommendation systems use a closely related technique called Matrix
Factorization: the user-item rating matrix is decomposed with SVD, and
the low-rank approximation captures latent user preferences and item
properties. Netflix's early recommender was largely built on this idea.

The nice property that makes SVD practical is that you can truncate —
keeping only the k largest singular values gives the best rank-k
approximation to the original matrix in terms of Frobenius norm, which
is provably optimal for compression and noise reduction.
""")

# quick SVD demo on a small matrix
M = np.array([[1, 2, 3],
              [4, 5, 6]], dtype=float)
U, S, Vt = np.linalg.svd(M, full_matrices=False)
print(f"M shape: {M.shape}")
print(f"U: {U.shape}, S: {S.shape}, Vt: {Vt.shape}")
print(f"Singular values: {S.round(4)}")
# reconstruct and verify
reconstructed = U @ np.diag(S) @ Vt
print("Reconstruction matches original?", np.allclose(reconstructed, M))
