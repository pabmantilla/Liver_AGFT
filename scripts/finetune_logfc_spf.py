#!/usr/bin/env python3
"""Finetune AlphaGenome encoder-only head to predict logFC_EdgeR (SPF).

Uses a custom head (editable below) on frozen AlphaGenome encoder.
Data: 200bp MPRA sequences, target: raw logFC_SPF.
Split: random 80/10/10 (matching repo convention).
Organism: MUS_MUSCULUS (in-vivo mouse liver MPRA).
"""

import os
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split

# Set HF cache before importing alphagenome
PROJ_DIR = Path(__file__).resolve().parent.parent
os.environ["HF_HOME"] = str(PROJ_DIR / ".weights" / "huggingface")

import haiku as hk
from alphagenome.models import dna_output
from alphagenome_research.model import dna_model
from alphagenome_research.model import layers
from alphagenome_research.model import one_hot_encoder

from alphagenome_ft import (
    CustomHead,
    CustomHeadConfig,
    CustomHeadType,
    register_custom_head,
    create_model_with_heads,
)
from alphagenome_ft.finetune.train import create_optimizer


# ---------------------------------------------------------------------------
# Custom head — edit architecture here
# ---------------------------------------------------------------------------

class EncoderDiagnosticHead(CustomHead):
    """Passthrough head that returns raw encoder embeddings as 'predictions'.

    Register alongside SPFHead to inspect encoder output via the normal
    predictions dict — no custom forward function hacking needed.
    """

    def predict(self, embeddings, organism_index, **kwargs):
        if not hasattr(embeddings, 'encoder_output') or embeddings.encoder_output is None:
            raise ValueError("encoder_output not available")
        return embeddings.encoder_output  # (batch, positions, 1536)

    def loss(self, predictions, batch):
        return {'loss': jnp.array(0.0)}


class SPFHead(CustomHead):
    """Encoder-only head for logFC_SPF scalar regression.

    Architecture (aligned with repo's MPRA flatten-pooling pattern):
        encoder_output (batch, positions, 1536)
          -> LayerNorm
          -> Flatten to (batch, positions * 1536)
          -> Linear(hidden_dim) -> activation -> Linear(hidden_dim) -> activation
          -> Linear(num_tracks)

    For 200bp input: positions = ceil(200/128) = 2, so flatten = 2*1536 = 3072.

    Edit the constants below to change architecture.
    Edit loss() to change the loss function.
    """

    # ---- Architecture knobs (edit these) ----
    HIDDEN_DIM = 256
    NUM_HIDDEN = 2        # number of hidden layers
    ACTIVATION = staticmethod(jax.nn.relu)

    def predict(self, embeddings, organism_index, **kwargs):
        if not hasattr(embeddings, 'encoder_output') or embeddings.encoder_output is None:
            raise ValueError(
                "SPFHead requires encoder_output. "
                "Create model with use_encoder_output=True"
            )
        # encoder_output shape: (batch, positions, 1536)
        x = embeddings.encoder_output
        x = layers.LayerNorm(name='norm')(x)

        # Flatten spatial bins: (batch, positions * 1536)
        x = x.reshape(x.shape[0], -1)

        # MLP with numbered hidden layers (matches repo hidden_0, hidden_1, ...)
        for i in range(self.NUM_HIDDEN):
            x = hk.Linear(self.HIDDEN_DIM, name=f'hidden_{i}')(x)
            x = self.ACTIVATION(x)

        predictions = hk.Linear(self._num_tracks, name='output')(x)
        # Output: (batch, num_tracks) — scalar per sample
        return predictions

    def loss(self, predictions, batch):
        targets = batch.get('targets')
        if targets is None:
            return {'loss': jnp.array(0.0)}
        # predictions: (batch, 1), targets: (batch,) scalar
        if targets.ndim == 1:
            targets = targets[:, None]
        mse_loss = jnp.mean((predictions - targets) ** 2)
        return {'loss': mse_loss, 'mse': mse_loss}

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(data_path: Path, seed: int = 42):
    """Load and preprocess TableS1 data with random splits."""
    print(f"Loading data from {data_path}...")
    df = pd.read_excel(data_path)

    # Keep rows with numeric logFC_SPF
    df = df[df["logFC_EdgeR (SPF)"] != "ND"].copy()
    df["logFC_SPF"] = df["logFC_EdgeR (SPF)"].astype(float)
    df["Sequence"] = df["Sequence"].str.upper()

    # Remove sub_library 2 (80% ND rate, shifted distribution)
    n_before = len(df)
    df = df[df["sub_library"] != "sub2"].copy()
    print(f"  Removed sub2: {n_before} -> {len(df)} sequences")

    print(f"  Total: {len(df)} sequences, "
          f"logFC_SPF mean={df['logFC_SPF'].mean():.3f} "
          f"std={df['logFC_SPF'].std():.3f}")

    # Random 80/10/10 split (no sub_library stratification)
    train_df, temp_df = train_test_split(
        df, test_size=0.2, random_state=seed
    )
    valid_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=seed
    )

    # Global z-score normalization using train stats only
    y_mean = float(train_df["logFC_SPF"].mean())
    y_std = float(train_df["logFC_SPF"].std())
    for split_df in [train_df, valid_df, test_df]:
        split_df["logFC_SPF"] = (split_df["logFC_SPF"] - y_mean) / y_std
    print(f"  Normalized: μ_train={y_mean:.4f}, σ_train={y_std:.4f}")

    splits = {
        "train": train_df.copy(),
        "valid": valid_df.copy(),
        "test": test_df.copy(),
    }

    for name, sdf in splits.items():
        print(f"  {name}: {len(sdf)} sequences, "
              f"logFC_SPF mean={sdf['logFC_SPF'].mean():.3f} "
              f"std={sdf['logFC_SPF'].std():.3f}")

    # Save split indices so we can reproduce this exact split
    split_dir = data_path.parent / "splits"
    split_dir.mkdir(exist_ok=True)
    split_file = split_dir / f"split_seed{seed}.csv"
    df["split"] = "unused"
    df.loc[train_df.index, "split"] = "train"
    df.loc[valid_df.index, "split"] = "valid"
    df.loc[test_df.index, "split"] = "test"
    df[["chr", "start", "end", "CRE", "type", "sub_library", "split"]].to_csv(
        split_file, index=False
    )
    print(f"  Split saved: {split_file}")

    return splits, y_mean, y_std


def encode_split(split_df, encoder):
    """One-hot encode sequences."""
    seqs = split_df["Sequence"].tolist()
    X = np.stack([encoder.encode(s) for s in seqs])  # (N, 200, 4)
    y = split_df["logFC_SPF"].values.astype(np.float32)  # (N,)
    return X, y


def make_batches(X, y, batch_size, organism_idx, head_name, shuffle=False, seed=None):
    """Yield batches as JAX-ready dicts matching alphagenome_ft format."""
    n = len(X)
    order = np.arange(n)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(order)

    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        batch = {
            "sequences": jnp.array(X[idx]),
            "organism_index": jnp.full((len(idx),), organism_idx, dtype=jnp.int32),
            "negative_strand_mask": jnp.zeros((len(idx),), dtype=bool),
            f"targets_{head_name}": jnp.array(y[idx]),
        }
        yield batch


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=PROJ_DIR / "Data" / "TableS1_12052025.xlsx")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Run name for namespacing outputs. Auto-generated if not set.")
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--patience-min-delta", type=float, default=0.00001,
                        help="Minimum improvement to reset patience counter")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Build run name: optional prefix + auto-generated params
    param_tag = f"lr{args.lr:.0e}_wd{args.weight_decay}_bs{args.batch_size}_s{args.seed}"
    if args.run_name is not None:
        args.run_name = f"{args.run_name}_{param_tag}"
    else:
        args.run_name = param_tag
    if args.checkpoint_dir is None:
        args.checkpoint_dir = PROJ_DIR / "checkpoints" / "spf_head" / args.run_name

    print(f"Run name: {args.run_name}")
    print(f"JAX devices: {jax.devices()}")

    # ---- Data ----
    splits, y_mean, y_std = load_data(args.data, seed=args.seed)
    enc = one_hot_encoder.DNAOneHotEncoder(dtype=np.float32)
    X_train, y_train = encode_split(splits["train"], enc)
    X_valid, y_valid = encode_split(splits["valid"], enc)
    X_test, y_test = encode_split(splits["test"], enc)
    print(f"Encoded: train={X_train.shape}, valid={X_valid.shape}, test={X_test.shape}")

    # ---- Model ----
    HEAD_NAME = "spf_head"
    DIAG_HEAD = "encoder_diag"

    register_custom_head(
        HEAD_NAME,
        SPFHead,
        CustomHeadConfig(
            type=CustomHeadType.GENOME_TRACKS,
            output_type=dna_output.OutputType.RNA_SEQ,
            num_tracks=1,
        ),
    )
    register_custom_head(
        DIAG_HEAD,
        EncoderDiagnosticHead,
        CustomHeadConfig(
            type=CustomHeadType.GENOME_TRACKS,
            output_type=dna_output.OutputType.RNA_SEQ,
            num_tracks=1536,  # encoder feature dim
        ),
    )

    from huggingface_hub import snapshot_download
    hf_path = snapshot_download("google/alphagenome-all-folds")
    print(f"Weights: {hf_path}")

    seq_len = X_train.shape[1]  # 200bp
    model = create_model_with_heads(
        "all_folds",
        heads=[HEAD_NAME, DIAG_HEAD],
        checkpoint_path=hf_path,
        use_encoder_output=True,
        init_seq_len=seq_len,
    )
    model.freeze_except_head(HEAD_NAME)
    head_params = model.get_head_parameters(HEAD_NAME)
    head_param_count = sum(p.size for p in jax.tree_util.tree_leaves(head_params))
    print(f"Total parameters: {model.count_parameters():,}")
    print(f"Trainable (head only): {head_param_count:,}")

    # ---- Optimizer ----
    optimizer = create_optimizer(
        model._params,
        trainable_head_names=[HEAD_NAME],
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        heads_only=True,
    )
    opt_state = optimizer.init(model._params)

    # ---- Organism / strand setup ----
    organism_enum = dna_model.Organism.MUS_MUSCULUS
    organism_idx = dna_model.convert_to_organism_index(organism_enum)
    strand_reindexing = jax.device_put(
        model._metadata[organism_enum].strand_reindexing,
        model._device_context._device,
    )

    # ---- Loss function ----
    loss_fn = model.create_loss_fn_for_head(HEAD_NAME)

    # ---- JIT-compiled steps ----
    @jax.jit
    def train_step(params, state, current_opt_state, batch):
        def loss_fn_inner(current_params):
            predictions = model._predict(
                current_params, state,
                batch["sequences"], batch["organism_index"],
                negative_strand_mask=batch["negative_strand_mask"],
                strand_reindexing=strand_reindexing,
            )
            head_loss_dict = loss_fn(
                predictions[HEAD_NAME],
                {"targets": batch[f"targets_{HEAD_NAME}"],
                 "organism_index": batch["organism_index"]},
            )
            return head_loss_dict["loss"]

        loss_value, grads = jax.value_and_grad(loss_fn_inner)(params)
        updates, new_opt_state = optimizer.update(grads, current_opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_opt_state, loss_value

    @jax.jit
    def eval_step(params, state, batch):
        predictions = model._predict(
            params, state,
            batch["sequences"], batch["organism_index"],
            negative_strand_mask=batch["negative_strand_mask"],
            strand_reindexing=strand_reindexing,
        )
        loss_dict = loss_fn(
            predictions[HEAD_NAME],
            {"targets": batch[f"targets_{HEAD_NAME}"],
             "organism_index": batch["organism_index"]},
        )
        return loss_dict["loss"]

    @jax.jit
    def predict_step(params, state, batch):
        predictions = model._predict(
            params, state,
            batch["sequences"], batch["organism_index"],
            negative_strand_mask=batch["negative_strand_mask"],
            strand_reindexing=strand_reindexing,
        )
        return predictions[HEAD_NAME]

    # ---- Helper: collect test predictions ----
    def collect_test_preds():
        preds_list = []
        for batch in make_batches(X_test, y_test, args.batch_size, organism_idx, HEAD_NAME):
            preds = predict_step(model._params, model._state, batch)
            # Flatten head outputs (batch, num_tracks) -> squeeze to (batch,)
            preds = preds.squeeze(-1) if preds.ndim == 2 else preds
            preds_list.append(np.array(preds, dtype=np.float32))
        return np.concatenate(preds_list)

    # ---- Training loop ----
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_valid_loss = float("inf")
    epochs_no_improve = 0
    epoch1_preds = None
    best_preds = None
    best_epoch = 0
    train_loss_history = []
    valid_loss_history = []

    # ---- Diagnostic: check encoder embeddings and head predictions ----
    # Uses encoder_diag passthrough head to get raw encoder output via repo API
    @jax.jit
    def diag_step(params, state, batch):
        predictions = model._predict(
            params, state,
            batch["sequences"], batch["organism_index"],
            negative_strand_mask=batch["negative_strand_mask"],
            strand_reindexing=strand_reindexing,
        )
        return predictions[HEAD_NAME], predictions[DIAG_HEAD]

    print(f"\n--- Diagnostic ---")
    with model._device_context:
        diag_batch = next(make_batches(X_train[:64], y_train[:64], 64,
                                        organism_idx, HEAD_NAME))

        head_preds, enc_out = diag_step(model._params, model._state, diag_batch)

        # 1) Raw encoder embeddings (before head)
        enc_np = np.array(enc_out, dtype=np.float32)
        print(f"  Encoder output shape:  {enc_np.shape}")
        print(f"  Encoder mean (global): {enc_np.mean():.6f}")
        print(f"  Encoder std (global):  {enc_np.std():.6f}")
        print(f"  Encoder std across samples (feat-avg): {enc_np.mean(axis=-1).std():.6f}")
        print(f"  Encoder min:           {enc_np.min():.6f}")
        print(f"  Encoder max:           {enc_np.max():.6f}")

        # 2) Head predictions (after head, before training)
        diag_preds_np = np.array(head_preds, dtype=np.float32)
        print(f"  Predictions shape:     {diag_preds_np.shape}")
        print(f"  Predictions mean:      {diag_preds_np.mean():.6f}")
        print(f"  Predictions std:       {diag_preds_np.std():.6f}")
        print(f"  Predictions min:       {diag_preds_np.min():.6f}")
        print(f"  Predictions max:       {diag_preds_np.max():.6f}")
        print(f"  Targets mean:          {y_train[:64].mean():.6f}")
        print(f"  Targets std:           {y_train[:64].std():.6f}")
        if diag_preds_np.std() < 1e-4:
            print("  WARNING: Predictions have near-zero variance!")

    print(f"\n{'='*60}")
    print("Starting training...")
    print(f"{'='*60}")

    with model._device_context:
        for epoch in range(1, args.epochs + 1):
            # Train
            train_losses = []
            for batch in make_batches(X_train, y_train, args.batch_size,
                                      organism_idx, HEAD_NAME,
                                      shuffle=True, seed=args.seed + epoch):
                model._params, opt_state, loss_val = train_step(
                    model._params, model._state, opt_state, batch
                )
                train_losses.append(float(loss_val))

            train_loss = np.mean(train_losses)

            # Validate
            valid_losses = []
            for batch in make_batches(X_valid, y_valid, args.batch_size,
                                      organism_idx, HEAD_NAME):
                vl = eval_step(model._params, model._state, batch)
                valid_losses.append(float(vl))

            valid_loss = np.mean(valid_losses)

            train_loss_history.append(train_loss)
            valid_loss_history.append(valid_loss)

            print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | valid_loss={valid_loss:.4f}", end="")

            # Snapshot predictions after first epoch
            if epoch == 1:
                epoch1_preds = collect_test_preds()

            # Checkpoint + early stopping (matches train.py pattern)
            if valid_loss < best_valid_loss - args.patience_min_delta:
                best_valid_loss = valid_loss
                epochs_no_improve = 0
                best_epoch = epoch
                best_preds = collect_test_preds()
                model.save_checkpoint(str(args.checkpoint_dir / "best"), save_full_model=False)
                print(" * (saved)")
            else:
                epochs_no_improve += 1
                print(f"  (no improve {epochs_no_improve}/{args.patience})")

            # Save last checkpoint every epoch (repo convention)
            model.save_checkpoint(str(args.checkpoint_dir / "last"), save_full_model=False)

            if args.patience > 0 and epochs_no_improve >= args.patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break

    # ---- Evaluation on test set (best model) ----
    print(f"\n{'='*60}")
    print("Evaluating on test set...")
    print(f"{'='*60}")

    # Use best_preds captured during training; fall back to current params
    if best_preds is not None:
        y_pred_norm = best_preds
    else:
        with model._device_context:
            y_pred_norm = collect_test_preds()
        best_epoch = args.epochs

    # Unscale to original logFC units
    y_pred = y_pred_norm * y_std + y_mean
    y_true = y_test * y_std + y_mean
    if epoch1_preds is not None:
        epoch1_preds_orig = epoch1_preds * y_std + y_mean

    mse = np.mean((y_pred - y_true) ** 2)
    r_pearson, p_pearson = pearsonr(y_pred, y_true)
    r_spearman, p_spearman = spearmanr(y_pred, y_true)

    print(f"\nTest Results (best epoch {best_epoch}, original scale):")
    print(f"  MSE:      {mse:.4f}")
    print(f"  Pearson:  {r_pearson:.4f} (p={p_pearson:.2e})")
    print(f"  Spearman: {r_spearman:.4f} (p={p_spearman:.2e})")
    print(f"  N test:   {len(y_true)}")

    if epoch1_preds is not None:
        mse1 = np.mean((epoch1_preds_orig - y_true) ** 2)
        r1, _ = pearsonr(epoch1_preds_orig, y_true)
        rho1, _ = spearmanr(epoch1_preds_orig, y_true)
        print(f"\nEpoch 1 Results (original scale):")
        print(f"  MSE:      {mse1:.4f}")
        print(f"  Pearson:  {r1:.4f}")
        print(f"  Spearman: {rho1:.4f}")

    # ---- Save evaluation plot: epoch 1 vs best ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig_dir = PROJ_DIR / "figures"
        fig_dir.mkdir(exist_ok=True)

        fig, axes = plt.subplots(1, 3, figsize=(17, 5))

        # Shared axis limits for scatter plots (original scale)
        all_vals = [y_true]
        if epoch1_preds is not None:
            all_vals.append(epoch1_preds_orig)
        all_vals.append(y_pred)
        vmin = min(v.min() for v in all_vals)
        vmax = max(v.max() for v in all_vals)
        lims = [vmin, vmax]

        # Epoch 1
        if epoch1_preds is not None:
            r1, _ = pearsonr(epoch1_preds_orig, y_true)
            rho1, _ = spearmanr(epoch1_preds_orig, y_true)
            axes[0].scatter(y_true, epoch1_preds_orig, alpha=0.15, s=3)
            axes[0].plot(lims, lims, "r--", alpha=0.5)
            axes[0].set_title(f"Epoch 1: r={r1:.3f}, ρ={rho1:.3f}")
        else:
            axes[0].set_title("Epoch 1: N/A")
        axes[0].set_xlabel("Actual logFC_SPF")
        axes[0].set_ylabel("Predicted logFC_SPF")
        axes[0].set_xlim(lims)
        axes[0].set_ylim(lims)

        # Best epoch
        axes[1].scatter(y_true, y_pred, alpha=0.15, s=3)
        axes[1].plot(lims, lims, "r--", alpha=0.5)
        axes[1].set_xlabel("Actual logFC_SPF")
        axes[1].set_ylabel("Predicted logFC_SPF")
        axes[1].set_title(f"Best (epoch {best_epoch}): r={r_pearson:.3f}, ρ={r_spearman:.3f}")
        axes[1].set_xlim(lims)
        axes[1].set_ylim(lims)

        # Loss curve
        epochs_range = range(1, len(train_loss_history) + 1)
        axes[2].plot(epochs_range, train_loss_history, label="Train")
        axes[2].plot(epochs_range, valid_loss_history, label="Valid")
        axes[2].axvline(best_epoch, color="gray", linestyle=":", alpha=0.7, label=f"Best (epoch {best_epoch})")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("Loss (MSE)")
        axes[2].set_title("Training Loss")
        axes[2].legend()

        plt.suptitle("AlphaGenome Encoder-Only FT → logFC_SPF (Mouse)", fontsize=13)
        plt.tight_layout()
        fig_path = fig_dir / f"finetune_logfc_spf_{args.run_name}.png"
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        print(f"\nPlot saved: {fig_path}")
        plt.close()
    except ImportError:
        print("matplotlib not available, skipping plot")

    print("\nDone!")


if __name__ == "__main__":
    main()
