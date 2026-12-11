import numpy as np
import pandas as pd
from scipy.stats import qmc, truncnorm, triang
import copy

"""
Utility for Latin Hypercube sampling and Sobol sampling.
Public functions (no leading underscore) are intended for general use.
Functions prefixed with '_' are internal helpers and may change without notice.
"""


def _load_param_config(csv_path):
    """We encode parameters with their sampling type and ranges in a csv file, with the option for fixed parameters"""
    df = pd.read_csv(csv_path, sep=";")
    param_space = {}
    fixed_params = {}
    full_params = {}
    sampling_order = []

    # each row consists of a parameter name and then several attributes, like the sampling type and ranges
    for _, row in df.iterrows():
        name = row["name"]
        sample_type = str(row["sample_type"]).strip().lower()

        if sample_type == "fixed":
            fixed_params[name] = float(row["value"])
        elif sample_type == "fixed_other":
            fixed_params[name] = row["value"]
        else:
            spec = {
                "type": sample_type,
                "min": row.get("min"),
                "max": row.get("max"),
                "value": row.get("value"),
                "std_dev": row.get("std_dev"),
                "mode": row.get("mode"),
                "steps": row.get("steps"),
                "step_size": row.get("step_size"),
                "discrete_vals": row.get("discrete_vals"),
            }
            if (
                sample_type == "full_range"
                or sample_type == "full_discrete"
                or sample_type == "full_range_int"
            ):
                full_params[name] = spec
            else:
                param_space[name] = spec
                sampling_order.append(name)

    return sampling_order, param_space, fixed_params, full_params


def _transform_sample(u, spec):
    """Transform LHS samples from 0,1 space into the desired range according to the  sampling type (e.g. uniform range, log)"""
    t = spec["type"]
    if t == "uniform":
        if spec["min"] > spec["max"]:
            raise ValueError("Min value should be smaller than max value")
        return spec["min"] + u * (spec["max"] - spec["min"])
    elif t == "log":
        if spec["min"] > spec["max"]:
            raise ValueError("Min value should be smaller than max value")
        if spec["min"] < 0 and spec["max"] >= 0:
            raise ValueError(
                "Can't apply logarithmic dist. with zero inside interval"
            )
        elif spec["min"] < 0:
            return -(
                10
                ** (
                    np.log10(-spec["max"])
                    + u * (np.log10(-spec["min"]) - np.log10(-spec["max"]))
                )
            )
        else:
            return 10 ** (
                np.log10(spec["min"])
                + u * (np.log10(spec["max"]) - np.log10(spec["min"]))
            )
    # for normal distributions around a mean, but with truncation at outer bounds
    elif t == "truncnorm":
        mean = spec["value"]
        std = spec["std_dev"]
        a = (spec["min"] - mean) / std
        b = (spec["max"] - mean) / std
        return truncnorm.ppf(u, a, b, loc=mean, scale=std)
    elif t == "triangular":
        c = (spec["mode"] - spec["min"]) / (spec["max"] - spec["min"])
        return triang.ppf(
            u, c, loc=spec["min"], scale=spec["max"] - spec["min"]
        )
    else:
        raise ValueError(f"Unsupported sample_type: {t}")


def _sample_parameters_lhs(
    param_order, param_space, fixed_params, n_samples, seed=0
):
    """LHS sampling with a fixed seed, with ordered parameters"""
    sampler = qmc.LatinHypercube(d=len(param_order), seed=seed)
    unit_samples = sampler.random(n=n_samples)

    samples = []
    for i in range(n_samples):
        sample = {}
        for j, name in enumerate(param_order):
            u = unit_samples[i, j]
            sample[name] = _transform_sample(u, param_space[name])
        sample.update(fixed_params)
        samples.append(sample)
    return samples


def _add_full_param(param_name, values, existingSamples):
    """Add a parameter that should be run in combination with every existing parameter set.\n
    Values lists the parameter values this should iterate over\n
    existingSamples is a list of dictionaries (mapping param name to concrete value), the method returns the extended list of dictionaries.
    """
    output = []
    for sample in existingSamples:
        for value in values:
            pr_new = copy.deepcopy(sample)
            pr_new[param_name] = value
            output.append(pr_new)
    return output


def _add_full_params(full_params, samples):
    for name, fullPar in full_params.items():
        t = fullPar["type"]
        if t == "full_range":
            values = np.linspace(
                fullPar["min"], fullPar["max"], int(fullPar["steps"])
            )
        elif t == "full_range_int":
            values = np.arange(
                int(fullPar["min"]),
                int(fullPar["max"]),
                int(fullPar["step_size"]),
            )
        elif t == "full_discrete":
            text = fullPar["discrete_vals"]
            values = [item.strip() for item in text.strip("[]").split(",")]
        samples = _add_full_param(name, values, samples)
    return samples


def load_sampled_parameter_table(csv_path):
    """
    Loads a sampled parameter table CSV and returns a list of (index, params_dict) tuples.

    Assumes the CSV has one row per ensemble member, with a column 'index' and one column per parameter.
    """
    df = pd.read_csv(csv_path)

    if "index" not in df.columns:
        raise ValueError("CSV must contain an 'index' column")

    # Extract parameter names (everything except 'index')
    param_columns = [col for col in df.columns if col != "index"]

    samples = []
    for _, row in df.iterrows():
        idx = int(row["index"])
        params = {key: row[key] for key in param_columns}
        samples.append(params)

    return samples


def get_all_params_lhs(
    csv_path: str, lhs_samples: int, lhs_seed: int
) -> list[dict]:
    """Generates the full LHS sample table from the CSV config.

    Parameters
    ----------
    csv_path : str
        Path for the CSV config file. Use LHS_config.csv for the calibrated ensemble.
    lhs_samples : int
        Number of numeric ensemble members (note that 9x this number of members will be generated
        to accommodate discrete model selection of AMOC and GRIS).
    lhs_seed : int
        Seed for the randomization. Holding all three arguments constant guarantees
        identical samples for reproducibility.

    Returns
    -------
    list[dict]
        List of ensemble members, each member as one param dictionary to be used with
        build_tipem_from_dict.
    """
    param_order, param_space, fixed_params, full_params = _load_param_config(
        csv_path
    )
    samples = _sample_parameters_lhs(
        param_order, param_space, fixed_params, lhs_samples, lhs_seed
    )
    samples = _add_full_params(full_params, samples)
    return samples


def serialize_params(samples, out_path):
    """Save samples to a CSV at ``out_path``, e.g. for persistence or runtime optimizations."""
    df = pd.DataFrame(samples)
    df.to_csv(out_path, index=True, index_label="index")
    print(f"Saved samples to " + out_path)
