---
title: A first module
description: Read a complete projection example and follow its shape inference.
---

This program describes a projection from width `D` to width `H` for a batch of `B` inputs. The primitive declares the matrix multiplication contract, and the concrete module connects it to a weight and the public input and output.

```text
primitive module matmul<M, K, N>(in a[M, K], in b[K, N], out c[M, N]);

module projection<B, D, H>(in x[B, D], out y)
{
    const weight[D, H];

    y = product.c;
    product = matmul(a=x, b=weight);
}
```

## Follow the tensor shapes

1. The caller specializes `projection` with structural parameters. With `B=2`, `D=4`, and `H=3`, `x` has shape `[2, 4]` and `weight` has shape `[4, 3]`.
2. The two input shapes determine `matmul`'s parameters `M=2`, `K=4`, and `N=3`. The shared `K` requires the inner dimensions to agree.
3. The primitive declares `c[M, N]`. The connection `y = product.c` gives `y` the inferred shape `[2, 3]`.

The connection to `y` appears before the declaration of `product`. Elaboration resolves both statements and derives execution dependencies from the connections.

## Prepare the graph for execution

The projection declares a weight's shape and ownership. A backend supplies its contents and datatype, binds the datatypes of the other tensors, and provides an implementation of the `matmul` primitive.

Continue with the rules for [modules and connections](../reference/modules/) or see how to give an input a [runtime extent](../reference/shapes/#runtime-extents).
