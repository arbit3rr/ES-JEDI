# JEDI

A Jacobian-based encoder-decoder interface for zero-shot learning across distribution grid clusters. The control problem of a cluster is its multi-period optimal power flow (MPOPF). A cluster is a distribution grid with loads, PV units and BESSs behind a point of common coupling (PCC) with a limited transport capacity. JEDI builds an encoder and a decoder for each cluster from its normalized power flow Jacobian alone: the encoder maps the measurements of the cluster to latent features of a fixed dimension, a policy that all clusters share maps these features and a context (prices, forecasts, stored energy) to target positions of an aggregate channel and k grid modes, and the decoder maps the targets back to BESS set-points and PV curtailment within the limits of the devices and of the grid. The shared policy is trained once, by imitation of the perfect-foresight AC MPOPF on a few clusters, and operates unseen clusters without retraining.

## Structure

`JEDI/` contains the framework:

| Module | Content |
|---|---|
| `networks.py` | Profiles (data of the Netherlands in 2026), cluster model, AC power flow and sensitivities, and the nine test clusters with all parameters |
| `mpopf.py` | MPOPF by successive linear programming (the oracle and teacher), and the economic dispatch of the aggregate BESS |
| `interface.py` | JEDI interface: normalized Jacobian, aggregate channel and grid modes, encoder and decoder |
| `policy.py` | Shared policy: features and context, imitation of the teacher, controller |
| `comparison.py` | Methods that JEDI is compared with: MPC, economic dispatch with a safety filter, myopic OPF, cluster-specific MLP, GNN, the references and the replay of the oracle |
| `simulation.py` | Closed-loop simulation with the AC power flow and the exact battery model, cost and limit violations |
| `dataset.py` | Teacher data and parallel runs |
| `analysis.py` | Evaluation of the methods on the test days and their metrics |
| `solver.py` | LP and MILP (HiGHS) and QP (Clarabel) |

Each results notebook reproduces the figures and tables of one subsection of the paper:

| Notebook | Subsection |
|---|---|
| `results_A_setup.ipynb` | IV-A Implementation Setup |
| `results_B_latent_space.ipynb` | IV-B Latent Space |
| `results_C_comparison.ipynb` | IV-C Comparison With Benchmark Methods |
| `results_D_operation.ipynb` | IV-D Operation of an Unseen Cluster |
| `results_E_ablation.ipynb` | IV-E Ablation Study |

`utils/` contains the visualization: result plots (`vis_tool.py`), single-line diagrams of the clusters (`grid_vis.py`) and the schematic figures of the paper (`schematics.py`). `data/` contains the profiles and the script that extracts them from the ENTSO-E data (`make_profiles.py`).

## Usage

```
pip install -r requirements.txt
```

The teacher solutions, training samples, trained models and closed-loop results are cached in `Logs/`. The first run computes them in parallel; later runs read the cache, and only missing results are computed. After a change of the method, delete the affected files in `Logs/models/` and `Logs/results/`. The closed-loop evaluations take several hours on 16 cores in total, mostly for the MPC. Notebook C also measures the computation times (`Logs/timing.pkl`), so the computer should not run other programs at that time. The notebooks save their figures to `paper/figures/`. The schematic figures are drawn with `python -m utils.schematics`.

The framework can also be used directly:

```python
from JEDI import networks as nw
from JEDI.policy import JEDI, train
from JEDI.simulation import simulate
from JEDI.dataset import initial_energy

model = train()                                   # shared policy, trained on the training clusters (cached)
cl = nw.build_cluster("Kerber village")           # an unseen cluster
day = nw.TEST_DAYS[0]
result = simulate(cl, nw.day_profiles(day), initial_energy(cl, 0.5), JEDI(model))
print(result["cost"], result["violations"])
```
