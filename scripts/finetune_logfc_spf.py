#!/usr/bin/env python3
"""Finetune AlphaGenome encoder-only head on mouse liver MPRA data.

Architecture aligned with alphagenome_FT_MPRA reference implementation.
Data: 200bp MPRA CRE sequences from mouse liver.
Target (--target flag):
  SPF          logFC_EdgeR (SPF)           enhancer activity under SPF
  GF_over_SPF  logFC_EdgeR (GF over SPF)   fold-change GF vs SPF
Split: random 80/10/10.
Organism: MUS_MUSCULUS (in-vivo mouse liver MPRA).

Two-stage training supported:
  Stage 1: Frozen encoder, train head only (default)
  Stage 2: Unfreeze encoder, train all at lower LR (--second-stage-lr)
"""

import copy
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
# Custom head — aligned with EncoderMPRAHead from alphagenome_FT_MPRA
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

    Architecture aligned with EncoderMPRAHead (alphagenome_FT_MPRA):
        encoder_output (batch, positions, 1536)
          -> LayerNorm
          -> [flatten if pooling_type='flatten']
          -> Linear(nl_size) -> [dropout] -> activation  (per hidden layer)
          -> Linear(num_tracks)

    Configure via metadata dict passed at registration:
        nl_size: int or list[int] — hidden layer size(s). Default: 1024
        do: float or None — dropout rate. Default: 0.1
        activation: 'relu' or 'gelu'. Default: 'relu'
        pooling_type: 'flatten', 'sum', 'mean', 'max', 'center'. Default: 'flatten'
        center_bp: int — center region in bp for window pooling. Default: 256
    """

    ENCODER_RESOLUTION_BP = 128

    def __init__(self, *, name, output_type, num_tracks, num_organisms, metadata):
        super().__init__(
            name=name, num_tracks=num_tracks, output_type=output_type,
            num_organisms=num_organisms, metadata=metadata,
        )
        metadata = metadata or {}

        # Hidden layer sizes
        nl_size = metadata.get('nl_size', 1024)
        if isinstance(nl_size, int):
            self._hidden_sizes = [nl_size]
        elif isinstance(nl_size, list):
            self._hidden_sizes = nl_size
        else:
            raise ValueError(f"nl_size must be int or list, got {type(nl_size)}")

        self._do = metadata.get('do', 0.1)

        self._activation = metadata.get('activation', 'relu')
        assert self._activation in ('relu', 'gelu'), \
            f"Invalid activation: {self._activation}"

        pooling_type = metadata.get('pooling_type', 'flatten')
        assert pooling_type in ('flatten', 'sum', 'mean', 'max', 'center'), \
            f"Invalid pooling type: {pooling_type}"
        self._pooling_type = pooling_type

        center_bp = metadata.get('center_bp', 256)
        self._center_window_positions = max(
            1, int(center_bp / self.ENCODER_RESOLUTION_BP)
        )

    def predict(self, embeddings, organism_index, **kwargs):
        if not hasattr(embeddings, 'encoder_output') or embeddings.encoder_output is None:
            raise ValueError(
                "SPFHead requires encoder_output. "
                "Create model with use_encoder_output=True"
            )
        x = embeddings.encoder_output  # (batch, seq_len//128, D)
        x = layers.LayerNorm(name='norm')(x)

        # Flatten spatial bins before dense layers (if flatten pooling)
        if self._pooling_type == 'flatten':
            x = x.reshape(x.shape[0], -1)  # (batch, positions * D)

        # MLP hidden layers
        for i, hidden_size in enumerate(self._hidden_sizes):
            x = hk.Linear(hidden_size, name=f'hidden_{i}')(x)
            # Dropout (only active when RNG key available, i.e. not in eval)
            if self._do is not None and self._do > 0:
                try:
                    x = hk.dropout(hk.next_rng_key(), self._do, x)
                except (RuntimeError, ValueError, AttributeError):
                    pass  # no RNG in eval mode — skip dropout
            if self._activation == 'gelu':
                x = jax.nn.gelu(x)
            else:
                x = jax.nn.relu(x)

        # Output layer
        if self._pooling_type == 'flatten':
            per_pos = hk.Linear(self._num_tracks, name='output')(x)
            per_pos = per_pos[:, None, :]  # (batch, 1, num_tracks)
        else:
            per_pos = hk.Linear(self._num_tracks, name='output')(x)
            # (batch, seq_len//128, num_tracks)

        return per_pos

    def loss(self, predictions, batch):
        targets = batch.get('targets')
        if targets is None:
            return {'loss': jnp.array(0.0)}

        # Pool predictions to scalar per sample
        seq_len = predictions.shape[1]  # Python int (static for JIT)

        if self._pooling_type == 'flatten':
            pred_values = predictions.squeeze(1)  # (batch, num_tracks)
        elif self._pooling_type == 'center':
            center_idx = seq_len // 2
            pred_values = jax.lax.dynamic_slice_in_dim(
                predictions, center_idx, 1, axis=1,
            ).squeeze(1)
        else:
            # Window pooling (sum/mean/max)
            window_size = min(int(self._center_window_positions), seq_len)
            center_start = max((seq_len - window_size) // 2, 0)
            center_preds = jax.lax.dynamic_slice_in_dim(
                predictions, center_start, window_size, axis=1,
            )
            if self._pooling_type == 'mean':
                pred_values = jnp.mean(center_preds, axis=1)
            elif self._pooling_type == 'max':
                pred_values = jnp.max(center_preds, axis=1)
            elif self._pooling_type == 'sum':
                pred_values = jnp.sum(center_preds, axis=1)

        if targets.ndim == 1:
            targets = targets[:, None]

        mse_loss = jnp.mean((pred_values - targets) ** 2)
        pearson_corr = jnp.corrcoef(
            pred_values.flatten(), targets.flatten()
        )[0, 1]

        return {
            'loss': mse_loss,
            'mse': mse_loss,
            'pearson_corr': pearson_corr,
        }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(data_path: Path, target: str = "SPF", fdr_threshold: float = 0.05,
              seed: int = 42):
    """Load and preprocess TableS1 data with random splits.

    Args:
        target: "SPF" for logFC_EdgeR (SPF), "GF_over_SPF" for logFC_EdgeR (GF over SPF)
        fdr_threshold: Remove entries with FDR_EdgeR (SPF) >= this value. Set to None to skip.
    """
    # Map target flag to column name
    TARGET_COLS = {
        "SPF": "logFC_EdgeR (SPF)",
        "GF_over_SPF": "logFC_EdgeR (GF over SPF)",
    }
    col = TARGET_COLS[target]

    print(f"Loading data from {data_path}...")
    print(f"  Target: {target} -> column '{col}'")
    df = pd.read_excel(data_path)

    # Keep rows with numeric target values
    df = df[df[col] != "ND"].copy()
    df["target"] = df[col].astype(float)
    df["Sequence"] = df["Sequence"].str.upper()

    # Filter by FDR significance
    if fdr_threshold is not None:
        fdr_col = "FDR_EdgeR (SPF)"
        n_before_fdr = len(df)
        df = df[df[fdr_col] != "ND"].copy()
        df[fdr_col] = df[fdr_col].astype(float)
        df = df[df[fdr_col] < fdr_threshold].copy()
        print(f"  FDR filter (<{fdr_threshold}): {n_before_fdr} -> {len(df)} sequences")

    # Remove sub_library 2 (80% ND rate, shifted distribution)
    n_before = len(df)
    df = df[df["sub_library"] != "sub2"].copy()
    print(f"  Removed sub2: {n_before} -> {len(df)} sequences")

    print(f"  Total: {len(df)} sequences, "
          f"target mean={df['target'].mean():.3f} "
          f"std={df['target'].std():.3f}")

    # Random 80/10/10 split (no sub_library stratification)
    train_df, temp_df = train_test_split(
        df, test_size=0.2, random_state=seed
    )
    valid_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=seed
    )

    splits = {
        "train": train_df.copy(),
        "valid": valid_df.copy(),
        "test": test_df.copy(),
    }

    for name, sdf in splits.items():
        print(f"  {name}: {len(sdf)} sequences, "
              f"target mean={sdf['target'].mean():.3f} "
              f"std={sdf['target'].std():.3f}")

    # Save split indices so we can reproduce this exact split
    split_dir = data_path.parent / "splits"
    split_dir.mkdir(exist_ok=True)
    split_file = split_dir / f"split_{target}_seed{seed}.csv"
    df["split"] = "unused"
    df.loc[train_df.index, "split"] = "train"
    df.loc[valid_df.index, "split"] = "valid"
    df.loc[test_df.index, "split"] = "test"
    df[["chr", "start", "end", "CRE", "type", "sub_library", "split"]].to_csv(
        split_file, index=False
    )
    print(f"  Split saved: {split_file}")

    return splits


def encode_split(split_df, encoder):
    """One-hot encode sequences."""
    seqs = split_df["Sequence"].tolist()
    X = np.stack([encoder.encode(s) for s in seqs])  # (N, 200, 4)
    y = split_df["target"].values.astype(np.float32)  # (N,)
    return X, y


def reverse_complement(seq_onehot):
    """Reverse complement a one-hot encoded sequence.

    Reverses position order and swaps channels: [A,C,G,T] -> [T,G,C,A].
    """
    return seq_onehot[::-1, ::-1]


def make_batches(X, y, batch_size, organism_idx, head_name,
                 shuffle=False, seed=None, reverse_complement_aug=False):
    """Yield batches as JAX-ready dicts matching alphagenome_ft format."""
    n = len(X)
    order = np.arange(n)
    rng = np.random.default_rng(seed)
    if shuffle:
        rng.shuffle(order)

    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        batch_X = X[idx].copy()

        # Reverse complement augmentation (50% chance per sample)
        if reverse_complement_aug:
            for i in range(len(batch_X)):
                if rng.random() < 0.5:
                    batch_X[i] = reverse_complement(batch_X[i])

        batch = {
            "sequences": jnp.array(batch_X),
            "organism_index": jnp.full((len(idx),), organism_idx, dtype=jnp.int32),
            "negative_strand_mask": jnp.zeros((len(idx),), dtype=bool),
            f"targets_{head_name}": jnp.array(y[idx]),
        }
        yield batch


# ---------------------------------------------------------------------------
# Training step factory (recreated when optimizer changes between stages)
# ---------------------------------------------------------------------------

def make_train_step(model, optimizer, loss_fn, head_name, strand_reindexing):
    """Create a JIT-compiled train step for the given optimizer.

    Returns a new JIT'd function each time the optimizer changes (e.g.
    between stage 1 and stage 2).
    """

    @jax.jit
    def train_step(params, state, opt_state, batch):
        def loss_fn_inner(p):
            predictions = model._predict(
                p, state,
                batch["sequences"], batch["organism_index"],
                negative_strand_mask=batch["negative_strand_mask"],
                strand_reindexing=strand_reindexing,
            )
            head_loss_dict = loss_fn(
                predictions[head_name],
                {"targets": batch[f"targets_{head_name}"],
                 "organism_index": batch["organism_index"]},
            )
            return head_loss_dict["loss"]

        loss_value, grads = jax.value_and_grad(loss_fn_inner)(params)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_opt_state, loss_value

    return train_step


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data", type=Path,
                        default=PROJ_DIR / "Data" / "TableS1_12052025.xlsx")
    parser.add_argument("--target", type=str, default="SPF",
                        choices=["SPF", "GF_over_SPF"],
                        help="Target: SPF = enhancer activity, "
                             "GF_over_SPF = fold-change GF vs SPF")
    parser.add_argument("--fdr-threshold", type=float, default=0.05,
                        help="FDR_EdgeR (SPF) cutoff. Set to 0 to disable.")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Run name for namespacing outputs. Auto-generated if not set.")
    parser.add_argument("--checkpoint-dir", type=Path, default=None)

    # Hyperparameters (defaults aligned with reference HepG2 optimal config)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--patience-min-delta", type=float, default=0.00001,
                        help="Minimum improvement to reset patience counter")
    parser.add_argument("--seed", type=int, default=42)

    # Head architecture (aligned with EncoderMPRAHead reference defaults)
    parser.add_argument("--nl-size", type=int, nargs='+', default=[512],
                        help="Hidden layer size(s). E.g. --nl-size 1024 or --nl-size 1024 512")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="Dropout rate (0 to disable)")
    parser.add_argument("--activation", type=str, default="relu",
                        choices=["relu", "gelu"])
    parser.add_argument("--pooling-type", type=str, default="flatten",
                        choices=["flatten", "sum", "mean", "max", "center"])
    parser.add_argument("--center-bp", type=int, default=256,
                        help="Center window size in bp (for non-flatten pooling)")

    # Augmentation
    parser.add_argument("--reverse-complement", action="store_true", default=True,
                        help="Enable reverse complement augmentation (default: on)")
    parser.add_argument("--no-reverse-complement", action="store_true",
                        help="Disable reverse complement augmentation")

    # Two-stage training
    parser.add_argument("--second-stage-lr", type=float, default=None,
                        help="LR for stage 2 (encoder unfreezing). Omit to skip stage 2.")
    parser.add_argument("--second-stage-epochs", type=int, default=50,
                        help="Epochs for stage 2")

    args = parser.parse_args()
    if args.no_reverse_complement:
        args.reverse_complement = False

    # Build run name: target + optional prefix + auto-generated params
    param_tag = f"{args.target}_lr{args.lr:.0e}_wd{args.weight_decay}_bs{args.batch_size}_s{args.seed}"
    if args.run_name is not None:
        args.run_name = f"{args.run_name}_{param_tag}"
    else:
        args.run_name = param_tag
    if args.checkpoint_dir is None:
        args.checkpoint_dir = PROJ_DIR / "checkpoints" / args.target / args.run_name

    print(f"Run name: {args.run_name}")
    print(f"Target: {args.target}")
    print(f"JAX devices: {jax.devices()}")
    print(f"Head config: nl_size={args.nl_size}, dropout={args.dropout}, "
          f"activation={args.activation}, pooling={args.pooling_type}")
    print(f"Augmentation: reverse_complement={args.reverse_complement}")
    if args.second_stage_lr is not None:
        print(f"Two-stage: stage2_lr={args.second_stage_lr}, "
              f"stage2_epochs={args.second_stage_epochs}")

    # ---- Data ----
    fdr_thresh = args.fdr_threshold if args.fdr_threshold > 0 else None
    splits = load_data(args.data, target=args.target,
                       fdr_threshold=fdr_thresh, seed=args.seed)
    enc = one_hot_encoder.DNAOneHotEncoder(dtype=np.float32)
    X_train, y_train = encode_split(splits["train"], enc)
    X_valid, y_valid = encode_split(splits["valid"], enc)
    X_test, y_test = encode_split(splits["test"], enc)
    print(f"Encoded: train={X_train.shape}, valid={X_valid.shape}, test={X_test.shape}")

    # ---- Model ----
    HEAD_NAME = "spf_head"
    DIAG_HEAD = "encoder_diag"

    head_metadata = {
        'nl_size': args.nl_size[0] if len(args.nl_size) == 1 else args.nl_size,
        'do': args.dropout if args.dropout > 0 else None,
        'activation': args.activation,
        'pooling_type': args.pooling_type,
        'center_bp': args.center_bp,
    }

    register_custom_head(
        HEAD_NAME,
        SPFHead,
        CustomHeadConfig(
            type=CustomHeadType.GENOME_TRACKS,
            output_type=dna_output.OutputType.RNA_SEQ,
            num_tracks=1,
            metadata=head_metadata,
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

    # ---- Optimizer (Stage 1: head only, frozen encoder) ----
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
    train_step_fn = make_train_step(
        model, optimizer, loss_fn, HEAD_NAME, strand_reindexing,
    )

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

    # ---- Helper: collect predictions on a split ----
    def collect_preds(X, y):
        preds_list = []
        for batch in make_batches(X, y, args.batch_size, organism_idx, HEAD_NAME):
            preds = predict_step(model._params, model._state, batch)
            # Squeeze to (batch,) regardless of head output shape
            while preds.ndim > 1:
                preds = preds.squeeze(-1)
            preds_list.append(np.array(preds, dtype=np.float32))
        return np.concatenate(preds_list)

    # ---- Diagnostic: check encoder embeddings and head predictions ----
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

        enc_np = np.array(enc_out, dtype=np.float32)
        print(f"  Encoder output shape:  {enc_np.shape}")
        print(f"  Encoder mean (global): {enc_np.mean():.6f}")
        print(f"  Encoder std (global):  {enc_np.std():.6f}")
        print(f"  Encoder std across samples (feat-avg): "
              f"{enc_np.mean(axis=-1).std():.6f}")
        print(f"  Encoder min:           {enc_np.min():.6f}")
        print(f"  Encoder max:           {enc_np.max():.6f}")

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

    # ==================================================================
    # Stage 1: Head-only training (frozen encoder)
    # ==================================================================
    print(f"\n{'='*60}")
    print("Stage 1: Head-only training (frozen encoder)")
    print(f"  LR={args.lr}, WD={args.weight_decay}, BS={args.batch_size}")
    print(f"  Epochs={args.epochs}, Patience={args.patience}")
    print(f"  RC augmentation={args.reverse_complement}")
    print(f"{'='*60}")

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_valid_loss = float("inf")
    epochs_no_improve = 0
    epoch1_preds = None
    best_preds = None
    best_epoch = 0
    best_params = None  # keep best params in memory for stage 2
    train_loss_history = []
    valid_loss_history = []

    with model._device_context:
        for epoch in range(1, args.epochs + 1):
            # Train
            train_losses = []
            for batch in make_batches(X_train, y_train, args.batch_size,
                                      organism_idx, HEAD_NAME,
                                      shuffle=True, seed=args.seed + epoch,
                                      reverse_complement_aug=args.reverse_complement):
                model._params, opt_state, loss_val = train_step_fn(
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

            print(f"[S1] Epoch {epoch:03d} | train_loss={train_loss:.4f} "
                  f"| valid_loss={valid_loss:.4f}", end="")

            # Snapshot predictions after first epoch
            if epoch == 1:
                epoch1_preds = collect_preds(X_test, y_test)

            # Checkpoint + early stopping
            if valid_loss < best_valid_loss - args.patience_min_delta:
                best_valid_loss = valid_loss
                epochs_no_improve = 0
                best_epoch = epoch
                best_preds = collect_preds(X_test, y_test)
                best_params = copy.deepcopy(
                    jax.device_get(model._params)
                )
                model.save_checkpoint(
                    str(args.checkpoint_dir / "stage1_best"),
                    save_full_model=False,
                )
                print(" * (saved)")
            else:
                epochs_no_improve += 1
                print(f"  (no improve {epochs_no_improve}/{args.patience})")

            if args.patience > 0 and epochs_no_improve >= args.patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break

    s1_train_hist = train_loss_history
    s1_valid_hist = valid_loss_history
    s1_best_epoch = best_epoch
    s1_best_preds = best_preds

    # ==================================================================
    # Stage 2: Unfreeze encoder (optional)
    # ==================================================================
    s2_train_hist = []
    s2_valid_hist = []
    s2_best_preds = None
    s2_best_epoch = 0

    if args.second_stage_lr is not None:
        print(f"\n{'='*60}")
        print("Stage 2: Unfreezing encoder")
        print(f"  LR={args.second_stage_lr}, Epochs={args.second_stage_epochs}")
        print(f"{'='*60}")

        # Restore best stage 1 params
        if best_params is not None:
            model._params = jax.device_put(
                best_params, model._device_context._device
            )
            print("Restored best Stage 1 params")

        # Create optimizer with all parameters trainable
        optimizer_s2 = create_optimizer(
            model._params,
            trainable_head_names=[HEAD_NAME],
            learning_rate=args.second_stage_lr,
            weight_decay=args.weight_decay,
            heads_only=False,  # all params get gradients
        )
        opt_state_s2 = optimizer_s2.init(model._params)
        train_step_s2 = make_train_step(
            model, optimizer_s2, loss_fn, HEAD_NAME, strand_reindexing,
        )

        best_valid_loss_s2 = float("inf")
        epochs_no_improve_s2 = 0

        with model._device_context:
            for epoch in range(1, args.second_stage_epochs + 1):
                # Train
                train_losses = []
                for batch in make_batches(
                    X_train, y_train, args.batch_size, organism_idx,
                    HEAD_NAME, shuffle=True,
                    seed=args.seed + args.epochs + epoch,
                    reverse_complement_aug=args.reverse_complement,
                ):
                    model._params, opt_state_s2, loss_val = train_step_s2(
                        model._params, model._state, opt_state_s2, batch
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
                s2_train_hist.append(train_loss)
                s2_valid_hist.append(valid_loss)

                print(f"[S2] Epoch {epoch:03d} | train_loss={train_loss:.4f} "
                      f"| valid_loss={valid_loss:.4f}", end="")

                if valid_loss < best_valid_loss_s2 - args.patience_min_delta:
                    best_valid_loss_s2 = valid_loss
                    epochs_no_improve_s2 = 0
                    s2_best_epoch = epoch
                    s2_best_preds = collect_preds(X_test, y_test)
                    model.save_checkpoint(
                        str(args.checkpoint_dir / "stage2_best"),
                        save_full_model=False,
                    )
                    print(" * (saved)")
                else:
                    epochs_no_improve_s2 += 1
                    print(f"  (no improve "
                          f"{epochs_no_improve_s2}/{args.patience})")

                if args.patience > 0 and epochs_no_improve_s2 >= args.patience:
                    print(f"\nEarly stopping at epoch {epoch}")
                    break

    # ==================================================================
    # Evaluation on test set
    # ==================================================================
    print(f"\n{'='*60}")
    print("Evaluating on test set...")
    print(f"{'='*60}")

    # Use best predictions from best stage
    if s2_best_preds is not None:
        y_pred_norm = s2_best_preds
        final_best_epoch = s2_best_epoch
        stage_label = "Stage 2"
    elif s1_best_preds is not None:
        y_pred_norm = s1_best_preds
        final_best_epoch = s1_best_epoch
        stage_label = "Stage 1"
    else:
        with model._device_context:
            y_pred_norm = collect_preds(X_test, y_test)
        final_best_epoch = args.epochs
        stage_label = "final"

    # Predictions and targets are raw (no normalization)
    y_pred = y_pred_norm
    y_true = y_test

    mse = np.mean((y_pred - y_true) ** 2)
    r_pearson, p_pearson = pearsonr(y_pred, y_true)
    r_spearman, p_spearman = spearmanr(y_pred, y_true)

    print(f"\nTest Results ({stage_label}, best epoch {final_best_epoch}):")
    print(f"  MSE:      {mse:.4f}")
    print(f"  Pearson:  {r_pearson:.4f} (p={p_pearson:.2e})")
    print(f"  Spearman: {r_spearman:.4f} (p={p_spearman:.2e})")
    print(f"  N test:   {len(y_true)}")

    if epoch1_preds is not None:
        mse1 = np.mean((epoch1_preds - y_true) ** 2)
        r1, _ = pearsonr(epoch1_preds, y_true)
        rho1, _ = spearmanr(epoch1_preds, y_true)
        print(f"\nEpoch 1 Results:")
        print(f"  MSE:      {mse1:.4f}")
        print(f"  Pearson:  {r1:.4f}")
        print(f"  Spearman: {rho1:.4f}")

    # ---- Save evaluation plot ----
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
            all_vals.append(epoch1_preds)
        all_vals.append(y_pred)
        vmin = min(v.min() for v in all_vals)
        vmax = max(v.max() for v in all_vals)
        lims = [vmin, vmax]

        # Epoch 1
        if epoch1_preds is not None:
            r1, _ = pearsonr(epoch1_preds, y_true)
            rho1, _ = spearmanr(epoch1_preds, y_true)
            axes[0].scatter(y_true, epoch1_preds, alpha=0.15, s=3)
            axes[0].plot(lims, lims, "r--", alpha=0.5)
            axes[0].set_title(f"Epoch 1: r={r1:.3f}, rho={rho1:.3f}")
        else:
            axes[0].set_title("Epoch 1: N/A")
        axes[0].set_xlabel("Actual")
        axes[0].set_ylabel("Predicted")
        axes[0].set_xlim(lims)
        axes[0].set_ylim(lims)

        # Best epoch
        axes[1].scatter(y_true, y_pred, alpha=0.15, s=3)
        axes[1].plot(lims, lims, "r--", alpha=0.5)
        axes[1].set_xlabel("Actual")
        axes[1].set_ylabel("Predicted")
        axes[1].set_title(
            f"Best ({stage_label} ep{final_best_epoch}): "
            f"r={r_pearson:.3f}, rho={r_spearman:.3f}"
        )
        axes[1].set_xlim(lims)
        axes[1].set_ylim(lims)

        # Loss curve (both stages combined)
        all_train = s1_train_hist + s2_train_hist
        all_valid = s1_valid_hist + s2_valid_hist
        epochs_range = range(1, len(all_train) + 1)
        axes[2].plot(epochs_range, all_train, label="Train")
        axes[2].plot(epochs_range, all_valid, label="Valid")
        if s2_train_hist:
            stage_boundary = len(s1_train_hist) + 0.5
            axes[2].axvline(stage_boundary, color="blue", linestyle=":",
                            alpha=0.5, label="Stage 2 start")
        best_epoch_in_plot = s1_best_epoch
        if s2_best_preds is not None:
            best_epoch_in_plot = len(s1_train_hist) + s2_best_epoch
        axes[2].axvline(best_epoch_in_plot, color="gray", linestyle=":",
                        alpha=0.7, label=f"Best (epoch {best_epoch_in_plot})")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("Loss (MSE)")
        axes[2].set_title("Training Loss")
        axes[2].legend()

        plt.suptitle(
            f"AlphaGenome FT -> {args.target} (Mouse) [{args.run_name}]",
            fontsize=13,
        )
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
