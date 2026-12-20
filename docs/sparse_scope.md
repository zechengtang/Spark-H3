# MiniMax H3 稀疏注意力范围说明

[English](sparse_scope.en.md) · **简体中文**

## TL;DR

**建议使用 `sparse_scope=joint-video`：将参考视频的视觉 token 也纳入稀疏注意力范围，与目标视频共同计算，减少参考视频带来的额外计算开销；不影响 FL2VA 任务。**

本文说明 MiniMax H3 Ref2VA 的稀疏注意力范围。这里的范围是加速方法的约定，不是 H3 dense attention 自带的 mask。

## 记号

箭头左侧是 query，右侧是 key/value：

```text
Q -> KV
```

本文使用以下 token 角色：

| 记号 | 含义 |
|---|---|
| `T` | 文本与 VLM context |
| `V` | 目标视频 token |
| `A` | 目标音频 token |
| `Ref_V` | 参考视频的视觉 token |
| `Ref_I` | 静态参考图的视觉 token |
| `Ref_A` | 参考音频 token |
| `R` | 全部参考条件，即 `Ref_V + Ref_I + Ref_A` |

下文矩阵的行表示 query，列表示 K/V；每个单元格描述对应角色之间的计算，均以原有 attention mask 允许的范围为限：

- **dense**：精确计算。
- **sparse**：采用稀疏选择或近似计算。

<a name="ref2va-任务加速解决方案"></a>

## Ref2VA

### 1. `sparse_scope=target-video`

仅稀疏目标视频内部的注意力，涉及参考视频的交互保持 **dense**：

```text
V -> V sparse
```

| Query \ K/V | `T + R + A` | `V` |
|---|---:|---:|
| `T + R + A` | **dense** | **dense** |
| `V` | **dense** | **sparse** |

### 2. `sparse_scope=joint-video`

将多时间位置的参考视频视觉 token（`Ref_V`）与目标视频 token（`V`）纳入同一个稀疏域：

```text
(Ref_V + V) -> (Ref_V + V) sparse
```

静态参考图、文本和音频保持 **dense**。

| Query \ K/V | `T + Ref_I + Ref_A + A` | `Ref_V + V` |
|---|---:|---:|
| `T + Ref_I + Ref_A + A` | **dense** | **dense** |
| `Ref_V + V` | **dense** | **sparse** |

### 3. comfy-kitchen Sol

在 ComfyUI [默认策略](https://github.com/Comfy-Org/ComfyUI/blob/738cdaa347236403a112d06f4cd66cab2d19ae61/comfy_extras/nodes_sparse_attention.py#L105-L121)下，含目标音频的 Ref2VA 进入稀疏阶段时，Sol 的逻辑范围为：

```text
(T + R + V) -> V sparse
```

| Query \ K/V | `T + R + A` | `V` |
|---|---:|---:|
| `A` | **dense** | **dense** |
| `T + R + V` | **dense** | **sparse** |

参考 token 作为 K/V 时可以被精确保留，但作为 query 时仍可能使用稀疏计算。

<details>
<summary><strong>Veda R2VA：visual-to-visual dual-pool</strong></summary>

Veda R2VA 将 reference visual 与目标视频共同放入稀疏视觉象限：

```text
(Ref_V + Ref_I + V) -> (Ref_V + Ref_I + V) sparse
```

这里 `Ref_V + Ref_I` 与 `V` 之间的四个方向都稀疏：

| Query \ K/V | `T + Ref_A + A` | `Ref_V + Ref_I` | `V` |
|---|---:|---:|---:|
| `T + Ref_A + A` | **dense** | **dense** | **dense** |
| `Ref_V + Ref_I` | **dense** | **sparse** | **sparse** |
| `V` | **dense** | **sparse** | **sparse** |

但 K/V 不是放在一个共享 Top-K 中竞争。每个视觉 query 分别从两个 K/V 池选择：

```text
(Ref_V + Ref_I + V) -> [Ref_V + Ref_I]K_Ref + [V]K_V
```

当前发布的 H3 R2VA Preview 使用固定 tile 预算：

```text
(Ref_V + Ref_I + V) -> [Ref_V + Ref_I]32 + [V]32
```

即每个视觉 query tile、每个 head 最多选择 32 个 reference visual key tiles 和 32 个 target-video key tiles。这里是 32 个 **tile**，不是 32 个 token；每个 tile 有 128 个 token。两个池的额度相互独立，不从一个总预算中按 token 数量瓜分，因此 `Ref_V + Ref_I` 与 `V` 的实际保留率可以不同。

Veda 中，涉及 `T + Ref_A + A` 的交互均为 **dense**。

</details>
