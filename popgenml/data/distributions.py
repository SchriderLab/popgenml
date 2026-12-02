import numpy as np
from scipy.stats import rv_continuous
from scipy.stats import randint

class UniformFloatDiscrete:
    """
    Selects uniformly from a specific list of floating-point numbers.
    Acts like a SciPy distribution but securely handles floats.
    """
    def __init__(self, values):
        self.values = np.sort(np.unique(values))
        self.n = len(self.values)
        self.prob = 1.0 / self.n
        
        self._idx_dist = randint(0, self.n)

    def rvs(self, size=None, random_state=None):
        """
        Draw random variates uniformly from the discrete support.

        Args:
            size (int or tuple of ints, optional): Output shape for drawn samples. Default is None (scalar).
            random_state (int, np.random.Generator, or np.random.RandomState, optional): Random number generator or seed. Default is None.

        Returns:
            float or np.ndarray: Sampled value(s) from self.values.
        """
        indices = self._idx_dist.rvs(size=size, random_state=random_state)
        return self.values[indices]

    def pmf(self, x):
        """Probability Mass Function: P(X = x)."""
        x = np.asarray(x)
        return np.where(np.isin(x, self.values), self.prob, 0.0)

    def logpmf(self, x):
        """
        Log of the Probability Mass Function: log P(X = x).

        Args:
            x (float or array-like): Value(s) at which to evaluate the log PMF.

        Returns:
            np.ndarray: Log probability mass at x.
        """
        with np.errstate(divide='ignore'):
            return np.log(self.pmf(x))

    def cdf(self, x):
        """Cumulative Distribution Function: P(X <= x)."""
        x = np.asarray(x)
        counts = np.searchsorted(self.values, x, side='right')
        return counts * self.prob

    def mean(self):
        """Expected value."""
        return np.mean(self.values)
        
    def var(self):
        """Variance."""
        return np.var(self.values)

class _trunc_expon_gen(rv_continuous):
    """Stateless generator for the truncated exponential."""
    def _argcheck(self, lam):
        return lam > 0

    def _pdf(self, x, lam):
        denom = np.exp(-lam * self.a) - np.exp(-lam * self.b)
        return (lam * np.exp(-lam * x)) / denom

    def _cdf(self, x, lam):
        denom = np.exp(-lam * self.a) - np.exp(-lam * self.b)
        return (np.exp(-lam * self.a) - np.exp(-lam * x)) / denom

    def _ppf(self, q, lam):
        term = np.exp(-lam * self.a) - q * (np.exp(-lam * self.a) - np.exp(-lam * self.b))
        return -np.log(term) / lam

def TruncatedExponential(a, b, lam):
    """
    Factory function that returns a frozen SciPy truncated exponential distribution.
    This behaves exactly how popgenml expects.

    Args:
        a (float): Lower bound of the distribution support.
        b (float): Upper bound of the distribution support.
        lam (float): Positive rate parameter of the exponential distribution.

    Returns:
        scipy.stats.rv_frozen: Frozen truncated exponential distribution on [a, b].
    """
    gen = _trunc_expon_gen(a=a, b=b, name='trunc_expon', shapes='lam')
    
    return gen(lam=lam)
