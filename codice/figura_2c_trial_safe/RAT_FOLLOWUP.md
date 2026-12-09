# Rat figure follow-up

These scripts analyze the completed Full/Reduced campaign and write only to
`results/stime_condivise_1e_ext4_2d/full_definitiva/followup_rats/`.
They read the local Figure 2D decoding table, its provenance manifest and the
embedding files referenced by that manifest. They verify the embedding hashes
and the exact common TRAIN, VALID and TEST source IDs before evaluation.

From the project root, in the existing cebra environment:

```powershell
python -m codice.figura_2c_trial_safe.rat_followup_trajectories
python -m codice.figura_2c_trial_safe.rat_followup_topology
```

Topology uses Ripser 0.6.15 and DREiMac 0.3.2. The packages may be installed in
a separate environment or supplied in the private output directory under
`_portable/`. The rat data, generated plots, checkpoints, tables and any
isolated dependencies are local artifacts.

The trajectory uses one contiguous TEST segment per rat, chosen by support
length before predictions are calculated. The decoder uses the same neighbor
counts selected on VALID in the final 2D campaign, with TRAIN as its reference.
Topology uses shared source IDs on the held-out fold, a fixed sample and ten
subsamples for H1. H2 uses a smaller, nested common sample because of filtration
cost. Circular coordinates use the longest H1 class in the landmark filtration.
The diagrams and coordinate scores are descriptive. A shuffled significance
test would require a separately defined matched null.
