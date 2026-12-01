---
title: Shapes and extents
description: Specify fixed ranks, runtime sizes, capacity bounds, and jagged dimensions.
---

## Shape notation

A tensor's rank is fixed when its module instance is elaborated. Each dimension has a nonnegative integer extent. The extent can be known during elaboration, supplied at runtime, or read from a tensor's shape descriptor.

| Declaration | Meaning |
| --- | --- |
| `x[]` | A scalar with rank zero. |
| `x[1]` | A rank-one tensor containing one element. |
| `x[B, D]` | A rank-two tensor with the exact extents `B` and `D`. |
| `x` | Infer the shape, including rank. |
| `x[(n:MAX_T)]` | A rank-one tensor with extent `n` and capacity `MAX_T`. |
| `x[(_:MAX_T)]` | A rank-one tensor with an anonymous runtime extent and capacity `MAX_T`. |

Use explicit input shapes, or whole-shape captures for generic primitives. A concrete output can infer its shape. A `const` or `state` whose brackets are omitted must have a shape that can be resolved from the graph. A scalar has no axes to bound, but its value can be constrained when used as an extent.

## Runtime extents

Mark an input as `in extent` when its value is used in shape calculations or primitive parameter bindings.

```text
module bounded_sequence<D, MAX_T>(
    in extent tokens[],
    in x[(tokens:MAX_T), D],
    out y
)
{
    y = x;
}
```

The first axis of `x` has exactly `tokens` elements, and `tokens` must be an integer in `0..MAX_T`. A capacity is a static upper bound. Storage layout, padding, and strides are backend choices.

With `(_:MAX_T)`, the actual extent comes from the tensor descriptor. Separate anonymous dimensions are independent even if they have equal capacities. Use a shared named extent to express equality, or check the required relationship at runtime. Shape-preserving operations carry the original dimension identities forward.

Zero-length axes and empty jagged rows are valid wherever the operation permits them. For example, a cache can have zero tokens before the first inference call.

### Check named and anonymous dimensions

```text
module bounded_inputs<D, MAX_T>(
    in extent tokens[],
    in a[(tokens:MAX_T), D],
    in b[(_:MAX_T), D],
    out a_view,
    out b_view
)
{
    a_view = a;
    b_view = b;
}
```

With `D=4` and `MAX_T=8`, `a` must have `tokens` rows. The actual shape of `b` supplies its row count. Both axes use the same capacity and can have different sizes.

| `tokens` | Shape of `a` | Shape of `b` | Result |
| --- | --- | --- | --- |
| 0 | `[0, 4]` | `[3, 4]` | Accepted. Each output keeps its input shape. |
| 8 | `[8, 4]` | `[0, 4]` | Accepted. A named dimension can reach its capacity. |
| 9 | `[9, 4]` | `[3, 4]` | Rejected because the named dimension of `a` exceeds capacity. |
| 8 | `[8, 4]` | `[9, 4]` | Rejected because the descriptor-provided dimension of `b` exceeds capacity. |

### Computed extent values

Mark a named instance with `extent` to make its outputs available to shape expressions. Every input to that instance must already have extent provenance.

```text
primitive module add(in a[], in b[], out y[]);
primitive module arange<N>(out y[N]);

module positions(in extent past[], in extent count[], out y)
{
    extent total = add(a=past, b=count);
    range = arange<N=total.y>(y=y);
}
```

The range depends on `total.y` even though `arange` has no tensor inputs. Ordinary instances produce ordinary outputs. Local aliases inherit the source category, and an ordinary input port ends shape eligibility at that interface. A marked concrete instance must forward an eligible value or use an explicitly marked inner instance to produce it. The marker applies to the named call, with no separate extent qualifier on output declarations.

Use `const extent` or `state extent` when a resource supplies values to shapes. A next-state value keeps its state's category. Extent qualification applies to tensors of any fixed rank. A scalar parameter needs a rank-zero value, and `jagged(...)` needs a dense rank-one length vector. Integer, nonnegativity, and capacity obligations apply when values determine dimensions. Structural parameters, structural conditions, and generation bounds still require compile-time information.

## Jagged dimensions

A jagged axis can have a different extent for each row of the leading batch axis.

```text
module jagged_sequence<B, D, MAX_T>(
    in extent lengths[B],
    in x[B, (jagged(lengths):MAX_T), D],
    out y
)
{
    y = x;
}
```

For `lengths = [2, 5, 3]`, the three rows have exactly two, five, and three entries along that axis. Each length is independently bounded by `MAX_T`. A tensor supports one jagged axis after the leading batch axis. In `scores[B, HEADS, T, jagged(lengths)]`, row `b` uses `lengths[b]` for every head and query.

Length expressions can combine scalars and vectors pointwise, as in `jagged(past + count)` or `jagged(exact_div(lengths, 2))`. Multiple vectors must share a provably equal batch domain. A primitive parameter can capture a jagged dimension descriptor from a tensor shape. A raw vector supplies the lengths to `jagged(...)`, which constructs the dimension descriptor.

If the batch extent is provably one, `[1, jagged(lengths), ...]` is represented with a dense extent equal to the first row length. It retains its dependency on the vector and all capacity checks. A descriptor whose formula depends only on scalar extents is uniform and becomes a dense symbolic dimension. Sampled equality between row lengths leaves a vector-dependent descriptor jagged.

Jagged broadcasting requires aligned jagged axes and a common leading batch extent. Broadcasting and other axis transformations preserve the batch domain. A jagged cache may resize each row within its declared capacity as part of a [state transition](../state-and-bindings/#bounded-cache-updates).

### Check a batch with an empty row

In `jagged_sequence`, set `B=2`, `D=4`, and `MAX_T=8`. With `lengths=[0, 3]`, the rows have shapes `[0, 4]` and `[3, 4]`. The output keeps both row lengths. With `lengths=[0, 9]`, the second row exceeds capacity even though the first row is empty.
