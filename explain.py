"""Recompute the four prespecified joint DeepSHAP analyses on frozen latent codes."""
import json

import numpy as np
import shap
import torch

from inference import load
from reproduce import ROOT, results


def main():
    torch.set_num_threads(2)
    prep = json.loads((ROOT / "preprocessing.json").read_text())
    with np.load(ROOT / "explanations.npz", allow_pickle=False) as data:
        for (ds, bb, fold, seed, stage), row in results().items():
            if seed != 42 or stage != "joint" or fold not in ("A", "outer-group-fold-0"):
                continue
            model = load(row)
            arrays = {k[len(row["run_id"])+1:]: data[k] for k in data.files
                      if k.startswith(row["run_id"] + "_")}
            print(row["run_id"], len(arrays["background_z_c"]), "background;",
                  len(arrays["z_c"]), "test")
            for branch, head, value_key, base_key in (
                ("z_c", model.classifier, "class_shap_logits", "class_expected_logits"),
                ("z_d", model.rpm_head, "rpm_shap_standardized", "rpm_expected_standardized"),
            ):
                background = torch.from_numpy(arrays["background_" + branch]).float()
                test = torch.from_numpy(arrays[branch]).float()
                explainer = shap.DeepExplainer(head, background)
                phi = np.asarray(explainer.shap_values(test, check_additivity=True))
                base = np.asarray(explainer.expected_value)
                if branch == "z_d":
                    phi = phi.reshape(len(test), 8)
                    base = base.reshape(())
                    scale = prep[fold]["rpm_std"]
                    np.testing.assert_allclose(phi * scale, arrays["rpm_shap_physical"], atol=0.01, rtol=1e-4)
                    np.testing.assert_allclose(base * scale + prep[fold]["rpm_mean"],
                                               arrays["rpm_expected_physical"], atol=0.01)
                np.testing.assert_allclose(base, arrays[base_key], atol=1e-4, rtol=1e-4)
                np.testing.assert_allclose(phi, arrays[value_key], atol=1e-4, rtol=1e-4)
                print(f"  {value_key}: max absolute difference {np.abs(phi-arrays[value_key]).max():.3g}")


if __name__ == "__main__":
    main()
