---
title: Control flow
description: Generate static module hierarchy and express runtime branches and loops.
---

| Syntax | When it takes effect |
| --- | --- |
| `IF`, `FOR`, and `condition ? yes : no` | During elaboration, using compile-time conditions and bounds. |
| `if`, `for`, and `condition ?? yes : no` | During invocation, using runtime values in checked regions. |

## Structural generation

A named `FOR` creates instances in indexed scopes over a half-open range. This example requires a positive `LAYERS` and connects the output of each layer to the input of the next.

```text
primitive module normalize<D>(in x[D], out y[D]);

module stack<LAYERS, D>(in x[D], out y[D])
{
    FOR layers[i in 0:LAYERS] {
        layer = normalize<D>();
        layer.x = (i == 0) ? x : layers[i - 1].layer.y;
    }
    y = layers[LAYERS - 1].layer.y;
}
```

Each named scope owns a distinct layer. Tensor edges establish the execution order. A structural condition selects the graph to elaborate for that iteration, so the first iteration only resolves the `x` side of the conditional connection.

Use an unnamed loop, `FOR (i in START:END)`, to apply connections or replacements to existing instances. Its index is local to the iteration. The body can contain connections, replacements, structural conditionals, and nested unnamed loops. Declare new instances, resources, and aliases outside an unnamed loop.

## Conditional connections

### Structural selection

`condition ? yes : no` requires a compile-time signed integer. Elaboration resolves only the selected arm. This lets the first iteration of `stack` use `x` without resolving a layer at index `-1`. Both arms must have valid syntax.

Use `?` in compile-time settings such as static arguments and capacity bounds, or to select a value or destination structurally. An output argument such as `y=(FLAG ? fast_input : slow_input)` selects which destination the call drives.

### Runtime value selection

`condition ?? yes : no` selects a value at invocation. The checker validates both arms even when the predicate is a literal. Only the selected arm runs and incurs its deferred checks. For tensors, both arms must have the same rank. Use extent-qualified values in a predicate that selects between different shapes.

```text
module choose_vector_value(
    in extent choose_short[],
    in short[2],
    in long[3],
    out y
)
{
    y = (choose_short > 0) ?? short : long;
}
```

The output has shape `[2]` when `choose_short` is positive and `[3]` otherwise. Use a runtime `if` statement to choose which destination to drive. Use `??` in shape expressions and runtime primitive arguments when their inputs have extent provenance. [Runtime checks in parameter functions](../shape-functions/#check-only-the-selected-extent)

Both operators select the first arm for a positive integer-valued scalar and the second for zero or a negative integer. For an ordinary numeric scalar `p` that may be fractional, use the comparison `p > 0` as a runtime predicate. Both operators associate to the right and bind more loosely than arithmetic and comparisons. Parenthesize the entire conditional inside angle brackets, as in `project<H=(WIDE > 0 ? 4096 : 2048)>(x=x)` or `arange<N=(keep_count > 0 ?? count : 0)>(y=y)`.

## Runtime branches

Lowercase `if` checks both branches and executes the active branch at invocation time. It uses the same scalar predicate rule as `??`. Sibling branches share a namespace, so assign their module instances distinct names. Each ordinary result must have exactly one producer on every active path, and reads must come from an active branch. A joined result can vary in extent while keeping its rank. State without an active update holds its entry value.

### Join branches with different lengths

```text
module choose_vector(
    in extent choose_short[],
    in short[2],
    in long[3],
    out y
)
{
    if (choose_short > 0) {
        y = short;
    }
    else {
        y = long;
    }
}
```

With `choose_short=1`, `y` has shape `[2]`. With `choose_short=0`, it has shape `[3]`. The rank is one on both paths. Remove the `else` block and the checker rejects the program because `y` has no producer on the false path.

## Runtime loops

A runtime `for` has a named family, a half-open range `start:stop`, and explicit carries. Bounds are scalar integer extents and must satisfy `0 <= start <= stop`. The body is checked once. The loop index is a scalar extent.

```text
primitive module add(in a[], in b[], out y[]);

module repeat_add(in extent count[], in increment[], in seed[], out result[])
{
    for steps[i in 0:count; carry total=seed] {
        step = add(a=total, b=increment);
        next(total) = step.y;
    }
    result = total;
}
```

Each carry has one `next()` definition on every path, with matching rank, shape, and datatype. An extent-qualified seed needs extent-qualified updates. With zero iterations, the final carry is its seed. Carries belong to the invocation, and a body value leaves the loop through an explicit carry. Declare persistent state outside the loop and update it from the final carry.

Use an address such as `steps[*].step` for a uniform connection, replacement, or binding selection. The wildcard addresses the checked body across all iterations. Numbered paths such as `steps[0].step` are reserved for statically generated families. Select uniform replacements outside runtime regions. A child module can declare its own fixed replacements, which apply on each iteration.

### Follow a loop carry

In `repeat_add`, bind `add` to scalar addition and supply `seed=2` and `increment=2`. The loop's final carry drives `result`.

| `count` | Values carried through `total` | `result` |
| --- | --- | --- |
| 0 | Seed `2` | `2` |
| 3 | Seed `2`, then `4`, `6`, and `8` | `8` |
