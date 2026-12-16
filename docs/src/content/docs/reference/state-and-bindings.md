---
title: Constants and state
description: Declare weights and datatypes, define next-state values, and bound growing caches.
---

## Constant resources and datatypes

A `const` declares an immutable resource owned by a module instance. The declaration `const weight[INPUT_DIM, OUTPUT_DIM];` gives its logical shape. A backend binds the weight's exact contents and numerical representation. Datatypes are supplied externally for all tensors. Shape contracts determine logical element counts, while byte sizes also depend on datatype and storage layout.

A static integer literal, parameter expression, or parameter-function call used as a tensor input becomes a read-only rank-zero constant. For example, `scaled = mul(a=x, b=FACTOR);` passes the static integer `FACTOR` as a scalar tensor. It retains its expression and lexical parameter provenance, and is eligible as an extent. Use connected operations to compute tensor values from runtime data.

### Give a scalar a fixed value

Write an initializer when the algorithm fixes the scalar's value. Keep the declaration open when a binding provides a checkpoint value such as a normalization epsilon.

```stir
from torch.selection_ops import where;

module attention_bias<B, Q, K>(in blocked[B, Q, K], out bias) {
    const zero[] = 0;
    const minimum[] = finfo_min;
    masked = where(condition=blocked, a=minimum, b=zero, y=bias);
}
```

Pass a Boolean mask with `true` for blocked positions. Bind both scalars to the attention bias dtype. The result has shape `[B, Q, K]`. A blocked position gets that dtype's lowest finite value and a visible position gets zero.

| Declaration | Value after binding |
| --- | --- |
| `const one[] = 1;` | The exact integer 1 in the bound dtype. Zero, negative integers and an explicit `+` sign are also valid. |
| `const minimum[] = finfo_min;` | The most negative **finite** value of the bound floating-point dtype. |
| `const negative_infinity[] = -inf;` | Negative infinity in a floating-point dtype that supports it. |
| `const epsilon[];` | The binding supplies both the value and the dtype. |

Only a scalar `const` with explicit `[]` accepts an initializer. Its value is data. Use an integer parameter or an extent port for a dimension. The binding must represent the literal exactly and any supplied value must agree with it. Scalar initializers do not accept decimal fractions, expressions, or names of other resources.

Choose the fill that the operation specifies. For example, a row filled with the same finite value has a uniform ordinary softmax, while a row of negative infinities can yield NaNs. Either fill still leaves a full-width product at full cost. Use a gather before the product to express computation on selected rows.

### Bind a weight and a scalar factor

```stir
primitive module project<M, K, N>(in x[M, K], in weight[K, N], out y[M, N]);
primitive module scale_matrix<M, N>(in x[M, N], in factor[], out y[M, N]);

module scaled_projection<B, D, H, FACTOR>(in x[B, D], out y)
{
    const weight[D, H];

    product = project(x=x, weight=weight);
    scaled = scale_matrix(x=product.y, factor=FACTOR, y=y);
}
```

With `B=2`, `D=4`, `H=3`, and `FACTOR=2`, the backend binds a `[4, 3]` tensor to `weight`. Elaboration provides the integer value `2` as a scalar tensor at `factor`. Both operations produce shape `[2, 3]`. Their implementations and tensor datatypes come from the backend.

## Entry values and updates

A `state` declares a persistent resource. The name of the state always reads its value at invocation entry. `next(state)` reads or defines its next value. The spelling is the same whether it appears as an assignment destination, a source, or a module output argument.

```stir
primitive module add(in a[], in b[], out y[]);

module accumulator(in enabled[], in increment[], out previous[], out current[])
{
    state total[];

    previous = total;
    current = next(total);
    if (enabled) {
        update = add(a=total, b=increment, y=next(total));
    }
}
```

`previous` reads the entry value, and `current` reads the value defined for the next invocation. When the condition is false, `next(total)` holds the entry value. Textual order leaves the meaning of both reads the same.

There can be at most one active next-state update per invocation. A recurrence such as `next(s) = f(s)` depends on the prior invocation's state. A self-dependency such as `next(s) = f(next(s))` is a cycle within the same invocation and is rejected.

Group related state tensors and update them by field name. [Bundle state updates](../bundles/#group-constants-and-update-state)

## State storage and lifetimes

Entry and next values are two logical versions of **one persistent allocation**. A backend must preserve entry reads until they finish and make the updated contents visible to readers of `next(state)`. If both versions are needed at once, lowering may require temporary storage or a suitable read/write schedule. A returned entry value also needs lifetime handling so it continues to represent the entry contents after an update.

## Bounded cache updates

A state view can resize a bounded axis within its capacity. The update preserves rank, fixed axes, batch domain, and extent category.

```stir
primitive module append<B, Q, D>(
    in extent past[B],
    in a[B, jagged(past), D],
    in b[B, Q, D],
    out y[B, jagged(past + Q), D]
);

module cache_append<B, Q, D, MAX_T>(
    in extent past[B],
    in values[B, Q, D],
    out updated
)
{
    state cache[B, (jagged(past):MAX_T), D];

    joined = append(past=past, a=cache, b=values, y=next(cache));
    updated = next(cache);
}
```

The next cache view has shape `[B, jagged(past + Q), D]`. Each row must satisfy `past[b] + Q <= MAX_T`. At the next invocation, the supplied lengths must agree with the committed state descriptor unless the resource is reset or rebound. Paged storage, packing, and scheduling are backend choices governed by the same logical shape contract.

### Follow consecutive cache updates

Set `B=2`, `Q=2`, `D=4`, and `MAX_T=8`. Each call appends two entries per row. Commit each accepted next state and use its lengths as `past` for the following call.

| Call | Entry lengths | Lengths after append | Capacity check |
| --- | --- | --- | --- |
| 1 | `[0, 3]` | `[2, 5]` | Both rows fit. |
| 2 | `[2, 5]` | `[4, 7]` | Both rows fit. |
| 3 | `[4, 7]` | Would be `[6, 9]` | Rejected because the second row would grow to 9, above its capacity of 8. |

## Call a cached text decoder

For entries with `B`, `Q`, and `past[B]`, set `B` to the positive
batch size and `Q` to the positive query length per sequence. Pass integer
token IDs from the checkpoint tokenizer. A `[B * Q]` input is the
batch-major flattening of a `[B, Q]` input. Each `past[b]` is the
absolute number of earlier tokens consumed for sequence `b`.

| Call | Inputs | State after the call |
| --- | --- | --- |
| Prefill | New prompt, zero `past`, empty key/value history | First cache snapshot |
| Single-token continuation | `Q=1`, one new ID per sequence, current `past` and saved cache | Cache advanced by one per sequence |
| Chunked continuation | `Q>1`, new token chunk, current `past` and saved cache | Cache advanced by `Q` per sequence |

For example, prefill one five-token prompt with `B=1, Q=5, past=[0]`.
For the next call, use `B=1, Q=1, past=[5]` and carry the first call's
next cache snapshot. Each next snapshot goes back to its corresponding
layer. Use the binding's datatypes and logical state layout. A windowed
entry may retain only the recent part of the key/value history. Its
`past[b]` still counts the full prefix.

Some entries expose `CACHED`, `DECODE`, or `LAST_ONLY`. Use the family
guide's phase table for the elaboration settings and input extents, and
carry any additional state named there. Single-token decode uses one
query position per sequence. The entry signature tells you whether the
query width is an elaboration parameter such as `Q` or a runtime extent.
