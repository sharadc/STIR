---
title: Control flow
description: Generate static module hierarchy and express runtime branches and loops.
---

| Syntax | When it takes effect |
| --- | --- |
| `IF` and `FOR` | During elaboration, using compile-time conditions and bounds. |
| `if` and `for` | During invocation, using runtime values in checked regions. |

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

`condition ? yes : no` selects `yes` for a positive condition and `no` for zero or a negative condition. It associates to the right and has lower precedence than arithmetic and comparisons. It can appear in input connections, output arguments, state updates, and shape expressions. Parenthesize it inside a structural argument, as in `project<H=(WIDE > 0 ? 4096 : 2048)>(x=x)`.

An elaboration-time condition resolves only the selected value. A runtime condition retains both paths as a guarded join. Branch results must have the same rank. Use an extent-qualified condition if it determines a shape.

## Runtime branches

Lowercase `if` checks both branches and executes the active branch at invocation time. Each ordinary result must have exactly one producer on every active path. Branch-local modules keep distinct hierarchy paths, and reads must come from an active branch. A joined result can vary in extent while keeping its rank. State without an active update holds its entry value.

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

A runtime `for` has a named family, a half-open range of nonnegative scalar extents, and explicit carries. The body is checked once. The loop index is a scalar extent.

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
