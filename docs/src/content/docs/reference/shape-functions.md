---
title: Shape functions
description: Compute integer dimensions with paramfn and whole output shapes with dimfn.
---

## Parameter functions

A `paramfn` computes an integer expression from its arguments in the scope where it is defined. Use it to name a dimension calculation.

```text
paramfn head_dim(MODEL_DIM, HEADS) = exact_div(MODEL_DIM, HEADS);

module head_view<MODEL_DIM, HEADS>(
    in x[HEADS, head_dim(MODEL_DIM, HEADS)],
    out y
)
{
    y = x;
}
```

Parameter functions take positional arguments and can be imported or aliased. They evaluate forward once their arguments are resolved. An observed head width alone cannot infer the arguments to `head_dim`.

| Expression | Requirements and result |
| --- | --- |
| `exact_div(a, b)` | Gives an integral quotient. A static divisor must be nonzero and a runtime divisor must be a positive scalar. |
| `bcd(a, b)` | Requires equal extents or a singleton and gives the broadcast extent. Zero and one broadcast to zero. |
| `minimum(a, b)` | Gives the smaller value. |
| `floor_div(a, b)`, `remainder(a, b)` | Give the floor quotient or remainder with a positive divisor. |

Functions can use integer arithmetic, unary signs, and other parameter functions. Unresolved integrality, broadcast compatibility, and divisor constraints become runtime checks. A check survives simplification of the surrounding expression.

A function can accept eligible runtime scalars, dense rank-one length vectors, or jagged descriptors. Scalar operands broadcast across rows. Vector operands share a batch domain and retain their dependencies even if the function returns a constant. Use `?` with a compile-time predicate and `??` with a scalar extent predicate. Evaluating the `??` operator requires a runtime expression.

### Check exact division at runtime

```text
paramfn even_length(N) = exact_div(N, 2) * 2;

module even_sequence<D>(in extent n[], in x[even_length(n), D], out y)
{
    y = x;
}
```

With `D=4` and `n=6`, the division yields three pairs and `y` has shape `[6, 4]`. With `n=5`, the division fails its integrality check. Multiplying the quotient by two still requires that the quotient be integral.

### Check only the selected extent

```text
paramfn maybe_half(P, N) = (P > 0) ?? exact_div(N, 2) : N;

module optional_half(in extent halve[], in extent n[], in x[maybe_half(halve, n)], out y)
{
    y = x;
}
```

The shape of `x` must match the selected extent. The checker validates both arms. Runtime integrality, divisor, and broadcast checks from an arm apply only when that arm is selected, including when later arithmetic simplifies away its result.

| `halve` | `n` | Required shape of `x` and resulting shape of `y` |
| --- | --- | --- |
| 0 | 5 | `[5]`. |
| 1 | 6 | `[3]`. |
| 1 | 5 | Invocation fails because the selected quotient is fractional. |

## Generic primitive contracts

A `generic primitive module` can capture the entire input shape and compute a complete output shape. `in x&` captures a rank and its dimensions, and `out y&expression` declares the resulting shape. A capture can appear alongside fixed-rank ports, such as a scalar `in value[]`.

```text
generic primitive module negate(in x&, out y&x.dim);
```

`x.dim` reads local input shape metadata, including bounds and jagged descriptors. It requires only the tensor's shape. Each elaborated instance still has fixed input and output ranks. Its input shapes must resolve from producers or independent graph contracts.

Generic primitives may accept fixed-length tuples as parameters. A `static` tuple contains integers, as in `ORDER=(2, 0, 1)`. An unmarked tuple can include eligible scalar extents, as in `REPEATS=(1, n, 1)`. Tuple parameters have a static length and serve as shape metadata or operation controls.

## Dimension functions

A `dimfn` returns a complete dimension tuple. It is callable from a generic primitive output contract or another `dimfn`. Use a single expression such as `dimfn identity_shape(S) = S;`, or a block when the contract needs checks or structural control.

```text
dimfn insert_unit_axis(S, AXIS) {
    require(AXIS >= 0);
    require(AXIS <= len(S));
    IF (has_jagged(S)) {
        require(AXIS > 0);
    }
    return S[:AXIS] + (1,) + S[AXIS:];
}

generic primitive module insert_axis<static AXIS>(
    in x&, out y&insert_unit_axis(x.dim, AXIS));
```

The primitive inserts a singleton axis at `AXIS`. The checks cover the valid insertion range and keep a jagged tensor's batch axis first.

Tuples include `()`, `(N,)`, and `(B, Q, D)`. Tuple `+` concatenates. Indexing and half-open slicing accept negative indices and omitted slice endpoints. `len`, `has_jagged`, `jagged_axis`, and `is_tuple` inspect metadata. A trailing variadic parameter such as `...REST` collects a fixed tuple of shape arguments.

A block permits local assignments, `require(predicate);`, structural `IF` and `FOR`, and `return`. Arguments and tuple elements are immutable. Local variables can be reassigned. Branches, loop bounds, indices, and tuple lengths resolve during elaboration. Use `?` for conditional selection inside a dimension function. Individual extents can remain symbolic, and a scalar or per-row requirement that remains unresolved becomes a runtime guard in the caller's region. A false requirement fails checking. Arithmetic and tuple transformations preserve dependencies and derive bounds where possible. A removed axis can still carry a guard that must be satisfied.

Dimension functions use ordinary imports, aliases, and forward declarations. Calls must be acyclic. They manipulate shape metadata, with tensor operations declared separately.

### Common shape contracts

An operation library can declare and import dimension functions for contracts like these.

| Contract | Shape rule |
| --- | --- |
| Broadcasting | Align trailing axes, fill missing leading axes with ones, and apply `bcd` independently to each axis. A jagged operand keeps its leading batch domain. |
| Reduction | A static axis or nonempty tuple of distinct axes selects dimensions. `KEEPDIM=0` removes them and `KEEPDIM=1` sets their extents to one. A scalar has no reduction axis, and a jagged input retains its leading batch axis. |
| Padding | Add nonnegative scalar padding widths to a selected static axis. |
| Flattening | Multiply the extents of a selected axis and the following axis. |
| Unflattening | Replace an extent `N` with `[FACTOR, exact_div(N, FACTOR)]` for a positive factor. A zero input extent is valid. |

Axis transformations preserve untouched dimensions, bounds, and jagged domains. Runtime padding widths and unflattening factors carry the corresponding nonnegativity, positivity, and integrality obligations.

### Broadcast a row bias

The dimension function checks the ranks of a matrix and a bias vector. It keeps the matrix's row count and applies `bcd` to the column and bias extents.

```text
dimfn matrix_with_bias(MATRIX, BIAS) {
    require(len(MATRIX) == 2);
    require(len(BIAS) == 1);
    return (MATRIX[0], bcd(MATRIX[1], BIAS[0]));
}

generic primitive module add_bias(
    in x&, in bias&, out y&matrix_with_bias(x.dim, bias.dim));

module bias_example<BIAS_WIDTH>(in x[2, 3], in bias[BIAS_WIDTH], out y)
{
    add = add_bias(x=x, bias=bias, y=y);
}
```

| Bias shape | Result with matrix shape `[2, 3]` |
| --- | --- |
| `[3]` | `[2, 3]`. Each row uses the three bias values. |
| `[1]` | `[2, 3]`. The singleton broadcasts across the columns. |
| `[2]` | Rejected during elaboration. The extents 3 and 2 differ, and both exceed one. |
