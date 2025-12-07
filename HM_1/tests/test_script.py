import time
import numpy as np
import matrix_ops

def generate_spd_matrix(n):
    np.random.seed(42)
    A = np.random.rand(n, n)
    spd = np.dot(A, A.T)
    spd += np.eye(n) * 0.1
    return spd

def test_cholesky():
    N = 500
    print(f"Generating {N}x{N} SPD matrix...")
    A = generate_spd_matrix(N)
    
    print("Running Numpy...")
    start = time.time()
    L_np = np.linalg.cholesky(A)
    print(f"Numpy time: {time.time() - start:.6f}s")

    print("Running C++ Binding...")
    start = time.time()
    try:
        L_cpp = matrix_ops.cholesky(A)
    except Exception as e:
        print(f"C++ Execution failed: {e}")
        exit(1)
    print(f"C++ time: {time.time() - start:.6f}s")

    reconstructed = np.dot(L_cpp, L_cpp.T)
    if np.allclose(A, reconstructed):
        print("Check 1 Passed: L * L.T matches original matrix.")
    else:
        print("Check 1 Failed: Reconstruction mismatch.")
        exit(1)

    if np.allclose(L_cpp, L_np):
        print("Check 2 Passed: Matches numpy result.")
        print("SUCCESS!")
    else:
        print("Check 2 Failed: Does not match numpy result.")
        exit(1)

if __name__ == "__main__":
    test_cholesky()