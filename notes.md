

Qwen 2.5 0.5B instruct is a dense transformer, every tokens sequence passes throug 100% of the attention matrices and MLP layers.

No Batch Padding Waste: If all 256 records are 96 tokens long, a batch of 16 records forms a clean [16, 96] tensor with zero padding tokens—meaning every single GPU operation computes real signal and no sequence packing splits a canary across two chunks.

Equal Context Window Dilution: Attention heads distribute probability mass across all preceding tokens. Keeping every record at 96 tokens ensures the secret always sits in the exact same token position (e.g., tokens 11–14 out of 96), eliminating positional attention bias as a confounding variable.

Standard causal language modeling divides sequence loss by the number of active tokens (T), scaling each token's gradient update by 1/T Consequently, identical secrets embedded in shorter sequences receive disproportionately stronger gradient updates than those in longer sequences (e.g., 20% vs. 2% weight for T=20 vs. T=200).
This sequence-length bias skews memorization rates across training examples even when their exposure counts are identical. Enforcing a fixed active token length (e.g., T=96) across all records equalizes per-token gradient weights and eliminates this experimental confound.


