# MiniMax H3 sparse attention scope conventions

**English** · [简体中文](sparse_scope.md)

## TL;DR

**We recommend `sparse_scope=joint-video`: it includes reference-video visual tokens in the sparse attention scope alongside target-video tokens, reducing the extra computation introduced by reference videos. This does not affect FL2VA tasks.**

This document describes sparse attention scopes for MiniMax H3 Ref2VA. These scopes are conventions used by acceleration methods, not masks
built into H3 dense attention.

## Notation

The left side of each arrow is the query; the right side is the key/value:

```text
Q -> KV
```

The token roles used below are:

| Symbol | Meaning |
|---|---|
| `T` | Text and VLM context |
| `V` | Target-video tokens |
| `A` | Target-audio tokens |
| `Ref_V` | Visual tokens from reference videos |
| `Ref_I` | Visual tokens from static reference images |
| `Ref_A` | Reference-audio tokens |
| `R` | All reference conditions: `Ref_V + Ref_I + Ref_A` |

Matrix rows represent queries and columns represent K/V. Each cell describes
computation between the corresponding token roles, within the original
attention mask:

- **dense:** exact computation.
- **sparse:** sparse selection or approximation.

## Ref2VA

### 1. `sparse_scope=target-video`

Only attention within the target video is sparse; interactions involving
reference videos remain **dense**:

```text
V -> V sparse
```

| Query \ K/V | `T + R + A` | `V` |
|---|---:|---:|
| `T + R + A` | **dense** | **dense** |
| `V` | **dense** | **sparse** |

### 2. `sparse_scope=joint-video`

Reference-video visual tokens with multiple temporal positions (`Ref_V`)
and target-video tokens (`V`) share one sparse scope:

```text
(Ref_V + V) -> (Ref_V + V) sparse
```

Static reference images, text, and audio remain **dense**.

| Query \ K/V | `T + Ref_I + Ref_A + A` | `Ref_V + V` |
|---|---:|---:|
| `T + Ref_I + Ref_A + A` | **dense** | **dense** |
| `Ref_V + V` | **dense** | **sparse** |

### 3. comfy-kitchen Sol

For Ref2VA with target audio, Sol's logical scope during sparse execution under [ComfyUI's default policy](https://github.com/Comfy-Org/ComfyUI/blob/738cdaa347236403a112d06f4cd66cab2d19ae61/comfy_extras/nodes_sparse_attention.py#L105-L121) is:

```text
(T + R + V) -> V sparse
```

| Query \ K/V | `T + R + A` | `V` |
|---|---:|---:|
| `A` | **dense** | **dense** |
| `T + R + V` | **dense** | **sparse** |

Reference tokens can be retained exactly as K/V while still using sparse
computation as queries.

<details>
<summary><strong>Veda R2VA: visual-to-visual dual-pool</strong></summary>

Veda R2VA places reference visual and target-video tokens together in the
sparse visual quadrant:

```text
(Ref_V + Ref_I + V) -> (Ref_V + Ref_I + V) sparse
```

All four directions between `Ref_V + Ref_I` and `V` are sparse:

| Query \ K/V | `T + Ref_A + A` | `Ref_V + Ref_I` | `V` |
|---|---:|---:|---:|
| `T + Ref_A + A` | **dense** | **dense** | **dense** |
| `Ref_V + Ref_I` | **dense** | **sparse** | **sparse** |
| `V` | **dense** | **sparse** | **sparse** |

However, K/V do not compete in one shared Top-K pool. Each visual query
selects from two separate K/V pools:

```text
(Ref_V + Ref_I + V) -> [Ref_V + Ref_I]K_Ref + [V]K_V
```

The released H3 R2VA Preview uses fixed tile budgets:

```text
(Ref_V + Ref_I + V) -> [Ref_V + Ref_I]32 + [V]32
```

For each visual query tile and attention head, it selects at most 32
reference visual key tiles and 32 target-video key tiles. These are 32
**tiles**, not 32 tokens; each tile contains 128 tokens. The two budgets are
independent, rather than shares of a total budget allocated by token count,
so the effective retention rates for `Ref_V + Ref_I` and `V` may differ.

In Veda, all interactions involving `T + Ref_A + A` are **dense**.

</details>
