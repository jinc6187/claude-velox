from __future__ import annotations
import numpy as np
try:
    from sklearn.utils.extmath import randomized_svd
except ImportError:                      # scikit-learn 없는 환경용 대체 구현
    from scipy.sparse.linalg import svds

    def randomized_svd(A, n_components, random_state=0):
        k = int(min(n_components, min(A.shape) - 1))
        rng = np.random.default_rng(random_state)
        U, S, Vt = svds(np.asarray(A, dtype=np.float64), k=k, v0=rng.standard_normal(min(A.shape)))
        o = np.argsort(-S)
        return U[:, o], S[o], Vt[o]


def poisson_scale(D: np.ndarray):
    """Keenan-Kotula Poisson 정규화. D(m x n) -> D~, 행합 a, 열합 b."""
    D = np.asarray(D, dtype=np.float32)
    a = D.sum(1, dtype=np.float64)
    b = D.sum(0, dtype=np.float64)
    a = np.where(a > 0, a, 1.0)
    b = np.where(b > 0, b, 1.0)
    Dt = (D / np.sqrt(a, dtype=np.float64)[:, None].astype(np.float32)
          / np.sqrt(b)[None, :].astype(np.float32))
    return Dt, a, b


def parallel_analysis(D: np.ndarray, k_max: int = 30, seed: int = 0, margin: float = 1.15):
    """유의한 성분 수 추정: 같은 주변분포의 Poisson 무작위 데이터와 특이값 비교."""
    rng = np.random.default_rng(seed)
    k = int(min(k_max, min(D.shape) - 1))
    Dt, a, b = poisson_scale(D)
    s = randomized_svd(Dt, k, random_state=seed)[1]
    M = (np.outer(a, b) / a.sum()).astype(np.float32)
    N = rng.poisson(M).astype(np.float32)
    Nt, _, _ = poisson_scale(N)
    s0 = randomized_svd(Nt, k, random_state=seed)[1]
    # 첫 특이값은 평균 스펙트럼(자명한 성분)이라 null과 같게 나온다 -> 건너뛰고 비교
    n = 1
    for x, y in zip(s[1:], s0[1:]):
        if x > margin * y:
            n += 1
        else:
            break
    return n, s, s0
