# StatisticsLib

A Python library for advanced statistical hypothesis testing with robust p-value calculations.

## Features

- **Two-sided t-tests** with multiple variance estimation methods
- **HAC (Heteroskedasticity and Autocorrelation Consistent)** standard errors using Newey-West estimator
- **Stationary bootstrap** resampling for non-parametric inference
- Support for **studentized and non-studentized** bootstrap statistics

## Installation

```bash
pip install numpy scipy
```

## Usage

```python
from pvalue import t_test_pvalue
import numpy as np

# Generate sample data
data = np.random.normal(0, 1, 100)

# Classic t-test
p_classic = t_test_pvalue(data, x0=0.0, method='classic')

# HAC-robust test (Newey-West)
p_hac = t_test_pvalue(data, x0=0.0, method='hac')

# Bootstrap test
p_bootstrap = t_test_pvalue(data, x0=0.0, method='bootstrap')

print(f"Classic p-value: {p_classic:.4f}")
print(f"HAC p-value: {p_hac:.4f}")
print(f"Bootstrap p-value: {p_bootstrap:.4f}")
```

## Methods

### `t_test_pvalue(data, x0=0.0, method='hac', **kwargs)`

Computes two-sided p-value for H₀: E[X] = x₀

**Parameters:**
- `data`: Array-like data
- `x0`: Null hypothesis mean (default: 0.0)
- `method`: 'classic', 'hac', or 'bootstrap'
- `hac_lag`: Bandwidth for HAC estimation (auto if None)
- `hac_prewhiten`: Apply AR(1) prewhitening (default: True)
- `B`: Bootstrap replications (default: 20000)
- `studentized`: Use studentized bootstrap (default: True)

## License

MIT License