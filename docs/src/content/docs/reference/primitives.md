---
title: Primitives
description: Declare external operations and use fixed-rank and generic primitive contracts.
---

A primitive declares an operation's identity, parameters, and tensor ports. STIR checks the connections and shape contract for each instance. Execution requires a backend implementation and bindings for datatypes and external constants.

## Declare a fixed-rank primitive

```stir
primitive module project<B, D, H>(in x[B, D], out y[B, H]) {
    const weight[D, H];
}

module projection(in x[2, 4], out y) {
    projected = project<H=3>(x=x, y=y);
}
```

The input shape determines `B=2` and `D=4`. The call supplies `H=3` because `H` appears only in the output and weight shapes. The instance owns a weight of shape `[4, 3]`, and `y` takes the declared output shape `[2, 3]`.

Write an explicit shape for each tensor port. A primitive with no constants can end in a semicolon. A body can declare `const` resources and select declarations with structural `IF` blocks. Use an `abstract module` when a caller needs to select a provider during elaboration. [Modules and connections](../modules/)

## Describe the operation

Use a shared primitive when the operation, axes, and numerical behavior match. Combine existing operations for a fixed sequence of transformations. For example, a split at `D` followed by two equal chunks of the remainder divides `[B, T, 3 * D]` into three `[B, T, D]` views in feature order.

When a specialized primitive is necessary, specify the formula or reference operation, input and output layouts, axes, parameter meanings and numerical edge cases. For example, unweighted RMS normalization over the last axis computes `x / sqrt(mean(x * x, axis=-1, keepdim=true) + epsilon)`. It preserves shape and leaves the mean of `x` in place. State whether the implementation accumulates in higher precision.

See [Model primitives](../model-primitives/) for the operations defined in individual families.

Use [scalar initializers](../state-and-bindings/#give-a-scalar-a-fixed-value) for fixed fills. An attention mask also needs a polarity and a rule for rows with no valid keys.

## Use a generic primitive

A `generic primitive module` can use `in x&` to capture the whole shape of an input. Within the contract, `x.dim` gives its dimensions, bounds, and any jagged descriptor. Write `out y&expression` for a complete output shape. Each instance has fixed ranks after elaboration.

The Torch shape library provides `pad` and its output contract.

```stir
from torch.shape_ops import pad;

module pad_sequence<D>(
    in extent n[],
    in extent right[],
    in x[n, D],
    in fill[],
    out y
) {
    padded = pad<AXIS=0, LEFT=0, RIGHT=right>(x=x, value=fill, y=y);
}
```

With `D=4`, `n=3`, and `right=2`, the input shape is `[3, 4]` and the output shape is `[5, 4]`. The imported contract uses `pad_dim` to add the nonnegative padding widths along axis zero. `AXIS` is static, while the unmarked parameter `RIGHT` uses a runtime scalar marked `in extent`. The primitive depends on the producer of any runtime parameter, even when that value has no corresponding tensor port. [Torch shape contracts](https://github.com/sharadc/STIR/blob/main/src/torch/shape_ops.stir)

## Select entries along an axis

The rank-four index contract replaces the selected dimension with the length of
the index tensor. The other dimensions keep their order.

```stir
from torch.advanced_index_4d import index_axis;

module select_heads<B, Q, H, D, R>(
    in x[B, Q, H, D], in indices[R], out y[B, Q, R, D]
) {
    selected = index_axis<AXIS=2>(x=x, indices=indices, y=y);
}
```

`AXIS=2` selects the head dimension when STIR elaborates the module. The
integer values in `indices` choose the heads at runtime. Negative indices are
relative to the end of that dimension. [Rank-four indexing contract](https://github.com/sharadc/STIR/blob/main/src/torch/advanced_index_4d.stir)

## Pass shape metadata and operation controls

| Parameter | Accepted values |
| --- | --- |
| Unmarked | An integer, eligible scalar runtime extent, or jagged dimension descriptor. |
| `static` | A compile-time integer, such as the axis in `pad<AXIS=0, ...>`. |
| Tuple in a generic primitive | A fixed-length tuple. Static tuples contain compile-time integers. Unmarked tuples can include eligible scalar extents. |

A shape can supply an inferred parameter through an exact input extent. Pass raw length vectors through extent-qualified input ports. To bind a primitive parameter from a jagged axis, use its dimension descriptor, which carries its row domain and length dependencies. [Shapes and extents](../shapes/)

Use a `paramfn` for an extent expression and a `dimfn` for a complete generic output shape. For example, a generic permutation can use a static tuple such as `ORDER=(2, 0, 1)` with a dimension function that reorders the captured shape. [Shape functions](../shape-functions/)
