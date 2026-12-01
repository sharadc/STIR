---
title: Constants and state
description: Declare weights and datatypes, define next-state values, and bound growing caches.
---

## Constant resources and datatypes

A `const` declares an immutable resource owned by a module instance. The declaration `const weight[INPUT_DIM, OUTPUT_DIM];` gives its logical shape. A backend binds the weight's exact contents and numerical representation. Datatypes are supplied externally for all tensors. Shape contracts determine logical element counts, while byte sizes also depend on datatype and storage layout.

A static integer literal, parameter expression, or parameter-function call used as a tensor input becomes a read-only rank-zero constant. For example, `scaled = mul(a=x, b=FACTOR);` passes the static integer `FACTOR` as a scalar tensor. It retains its expression and lexical parameter provenance, and is eligible as an extent. Use connected operations to compute tensor values from runtime data.

## Entry values and updates

A `state` declares a persistent resource. The name of the state always reads its value at invocation entry. `next(state)` reads or defines its next value. The spelling is the same whether it appears as an assignment destination, a source, or a module output argument.

```text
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

## State storage and lifetimes

Entry and next values are two logical versions of **one persistent allocation**. A backend must preserve entry reads until they finish and make the updated contents visible to readers of `next(state)`. If both versions are needed at once, lowering may require temporary storage or a suitable read/write schedule. A returned entry value also needs lifetime handling so it continues to represent the entry contents after an update.

## Bounded cache updates

A state view can resize a bounded axis within its capacity. The update preserves rank, fixed axes, batch domain, and extent category.

```text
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
