"""Section 3.2 and Figure 2b. Head-wise times, scalar interpolation and attention weights."""

import numpy as np
from style import load, num, read


def audit_trace():
    z = load("trace_11707188")
    q = load("feature_query")
    gt = read("Fig2_sample_times.json")
    np.testing.assert_array_equal(gt["column_offset"], z["offsets"])
    np.testing.assert_array_equal(gt["channel"], 3805 + 16 * z["offsets"])
    # The original metadata also records the reverse displacement back to the query.
    np.testing.assert_allclose(gt["time_shift_to_query_s"], -0.16 * z["shift"][0], atol=1e-5)
    b = z["bias"]
    m = np.array([1, 1, 0, 1, 1])
    t0 = gt["query_time_s"]
    assert abs(t0 - 8.8) < 1e-9
    np.testing.assert_allclose(z["shift"], 7 * b * m, atol=3e-6)
    np.testing.assert_allclose(z["shift"], q["offsets"], atol=1e-5)
    np.testing.assert_allclose(z["times"], t0 + 0.16 * z["shift"], atol=1e-5)
    np.testing.assert_allclose(z["times"][0], gt["sample_time_s"], atol=1e-5)
    np.testing.assert_allclose(z["scores"], z["dots"] + b + z["relative"], atol=3e-6)
    y = np.exp(z["scores"] - z["scores"].max(1, keepdims=True))
    np.testing.assert_allclose(y / y.sum(1, keepdims=True), z["weights"], atol=1e-6)
    np.testing.assert_allclose(z["weights"], q["attention"], atol=3e-5)
    fraction = float(z["kv_alpha"])
    np.testing.assert_allclose(z["kv0"] * (1 - fraction) + z["kv1"] * fraction, z["kv2"], atol=3e-5)
    np.testing.assert_allclose(z["values"][0, 4], z["kv2"][1], atol=3e-6)
    np.testing.assert_allclose(
        np.sum(z["weights"][:, :, None] * z["values"], axis=1) - z["centre_values"],
        z["delta"],
        atol=3e-5,
    )
    assert (
        num(b[0, 2]) == "−0.710"
        and num(z["weights"][0, 2]) == "0.049"
        and num(z["kv2"][1, 0]) == "0.086"
    )
    assert (
        num(fraction) == "0.517"
        and num(z["context"][0, 0]) == "0.244"
        and num(z["delta"][0, 0]) == "0.131"
    )
    return z, gt
