---
title: Modules and connections
description: Declare module interfaces, infer structural parameters, and select implementations.
---

## Module declarations

A module declares named input and output ports. `in x[B, D]` declares a rank-two input, `in scale[]` declares a scalar, and `out y` asks a concrete module to infer the output shape. Put parameters in angle brackets after the module name and omit the brackets for a module with no parameters.

| Declaration | Contract |
| --- | --- |
| `module` | A concrete graph of child instances and connections. Inputs have explicit shapes. Outputs may declare or infer their shapes. |
| `abstract module` | A replaceable interface with explicit input and output shapes. It can own constants, including constants selected by structural conditions. |
| `primitive module` | An external operation with a fixed identity. Its declared shapes define the interface. |
| `generic primitive module` | An external operation that can capture whole input shapes and compute output shapes. |

An abstract or primitive declaration can end with a semicolon or have a body that declares constants and selects them with structural `IF` blocks. Constant resources belong to each instance. Tensor connections and state declarations belong in concrete modules.

For fixed-rank declarations, generic shape captures, and backend operation boundaries, see [Primitives](../primitives/).

Declare a port as a bundle to pass related tensors together by their field names. [Bundles](../bundles/)

## Connections and producers

A connection such as `y = product.c` identifies the producer of `y`. Each required ordinary value or input endpoint has one producer. Forward references, out-of-order assignments, and hierarchical endpoint names are resolved against the completed graph.

Named arguments take their direction from the callee's port declaration. For a call `p = project(x=x, y=y)`, an input port `x` connects the enclosing value to `p.x`, and an output port `y` connects `p.y` to the enclosing value. These same connections can be written as `p.x = x` and `y = p.y` after declaring the instance with empty parentheses. Use one form per connection.

Every required input must resolve to a producer. Unresolved names, duplicate drivers, and cycles among values computed within one invocation are errors.

## Structural parameters

Parameters on concrete and abstract modules resolve before elaboration completes. Ordinary parameters are signed integers. An explicitly `static` parameter can also accept an immutable record or list of records. A positive integer is true in a structural condition. Zero and negative values are false.

Parameters have no defaults. Positional arguments bind in declaration order and precede named arguments. You can omit a parameter when exact shapes at connected inputs determine it. For example, an input `x[N, D]` connected to a tensor of shape `[8, 4096]` determines `N=8` and `D=4096`. All constraints on the same parameter must agree.

An exact equation can determine one missing factor after the other factor is known. If `HEADS * HEAD_DIM = 8192` and `HEADS=64`, the second factor is `128`. A maximum capacity gives an inequality, so `x[(_:MAX_T)]` cannot infer `MAX_T` from a dimension of `128`. Output shapes also cannot infer parameters. Parameter functions evaluate forward once their arguments are known.

### Static records and lists

Use `static NAME = expression;` for immutable elaboration data at file or module scope. Record fields contain integers, and records in a list may have different fields.

```stir
static ATTENTION = 1;
static MIXER = 2;
static PLAN = [{kind: ATTENTION, heads: 8}, {kind: MIXER, width: 32}];

primitive module attention_layer<N, static HEADS>(in x[N], out y[N]);
primitive module mixer_layer<N, static WIDTH>(in x[N], out y[N]);

module planned_stack<D>(in x[D], out y)
{
    FOR layers[i in 0:len(PLAN)] {
        static CFG = PLAN[i];
        previous = (i == 0) ? x : layers[i - 1].block.y;
        IF (CFG.kind == ATTENTION) {
            block = attention_layer<HEADS=CFG.heads>(x=previous);
        }
        else {
            block = mixer_layer<WIDTH=CFG.width>(x=previous);
        }
    }
    y = layers[len(PLAN) - 1].block.y;
}
```

Specialize `planned_stack` with `D=16`. Each iteration selects its layer from `CFG.kind` and reads the fields used by that kind.

| Instance | Selected primitive | Parameters |
| --- | --- | --- |
| `layers[0].block` | `attention_layer` | `N=16` inferred from `x`, `HEADS=8` from the plan |
| `layers[1].block` | `mixer_layer` | `N=16` inferred from the first layer's output, `WIDTH=32` from the plan |

Both layers preserve the input width, so `y` has shape `[16]`. Use `len(PLAN)` for the structural loop bound or `contains(PLAN, kind=ATTENTION)` to test whether the plan includes attention. A concrete or abstract module can receive the whole plan through a `static` parameter. Pass individual integer fields to primitives.

### Primitive extent parameters

An unmarked primitive parameter can bind a static integer, scalar runtime extent, or jagged dimension descriptor. Inference uses exact input extents, including a shape descriptor's actual extent for an anonymous bounded dimension.

```stir
primitive module scale_vector<N>(in x[N], in factor[], out y[N]);

module scale_sequence(in extent count[], in x[count], in factor[], out y)
{
    scaled = scale_vector<N=count>(x=x, factor=factor, y=y);
}
```

Here the call could omit `N=count` because the input shape determines `N`. A parameter marked `static` in a primitive declaration requires a compile-time integer, even when it has no bearing on the shape. Generic primitives also accept fixed-length tuple parameters. [Primitive parameters](../primitives/#pass-shape-metadata-and-operation-controls)

If a runtime-produced value supplies a primitive parameter, its producer must run before the primitive. This dependency applies even to a primitive with no input ports.

## Imports and overloads

Import names with `from namespace import name;` and use `as` to give an imported definition a local name. A dotted namespace such as `math_ops.linear` maps to a source path such as `math_ops/linear.stir`. Imports apply to modules, parameter functions, and dimension functions. A module import brings its entire overload family. Imported names must be unique in the local scope.

For a source filename with punctuation, quote the filename and its `.stir` extension, as in `from "Model-8B.stir" import decoder;`.

An overload signature consists of the module name and the ordered input ranks and extent qualifiers. A generic input may capture a whole shape in place of a fixed rank. Scalars count as rank-zero inputs. All definitions with the same number of inputs must use the same input names in the same order, and a port name keeps its direction across the family.

After collecting inline arguments and separate input connections, elaboration selects a definition in this order.

1. Eliminate candidates with incompatible input counts, ranks, or extent qualifiers. An ordinary input can accept an extent value as a fallback.
2. Prefer a rank pattern that is at least as specific on every input and stricter on at least one. Incomparable matching rank patterns are ambiguous.
3. For identical rank patterns, prefer an exact qualifier match at the first differing input. With inputs `a` and `b` both extent-qualified, an overload requiring extent on `a` and an ordinary `b` wins over one requiring extent only on `b`.

Outputs, bounds, parameter values, and datatypes play no part in overload selection. Selection waits for input ranks or qualifiers that could change the choice. A parameter or shape error in the chosen definition is reported at that call.

### Select a fixed-rank or generic overload

```stir
primitive module copy_value(in x[], out y[]);
generic primitive module copy_value(in x&, out y&x.dim);

module copy_inputs(in scalar[], in vector[3], out scalar_y, out vector_y)
{
    scalar_copy = copy_value(x=scalar, y=scalar_y);
    vector_copy = copy_value(x=vector, y=vector_y);
}
```

| Call | Matching input patterns | Selection and output shape |
| --- | --- | --- |
| `scalar_copy` | Rank zero and whole-shape capture | The rank-zero overload is more specific. `scalar_y` has shape `[]`. |
| `vector_copy` | Whole-shape capture | The generic overload gives `vector_y` shape `[3]`. |

### Recognize an ambiguous overload

This program produces an ambiguous overload error. Each declaration matches both inputs and fixes the rank of a different port.

```stir
generic primitive module copy_other(in a[], in b&, out y&b.dim);
generic primitive module copy_other(in a&, in b[], out y&a.dim);

module ambiguous_copy(in a[], in b[], out y)
{
    selection = copy_other(a=a, b=b, y=y);
}
```

For this scalar pair, an overload with fixed rank zero on both inputs would be more specific than both generic patterns.

## Implementation replacement

Use `replace path with provider;` to select the implementation of a concrete or abstract descendant instance. Primitive instances retain their external identities.

```stir
abstract module activation<D>(in x[D], out y[D]);
primitive module relu<N>(in x[N], out y[N]);

module block<D>(in x[D], out y[D])
{
    transform = activation<D>(x=x, y=y);
}

module relu_block<D>(in x[D], out y[D])
{
    body = block(x=x, y=y);
    replace body.transform with relu;
}
```

In this example, `relu` infers `N` from its input. Every winning provider starts with an empty parameter environment. Its explicit arguments are evaluated in the scope of the replacement, and its connected inputs determine any remaining inferable parameters. The original parameter values are used only to check the original interface.

The selected provider must preserve port names, directions, input ranks, extent qualifiers, and explicit shape contracts. For an inferred concrete output, the selected body supplies the output shape. Surrounding connections still have to agree.

Replacements are independent of statement order and can appear in structural `IF` and `FOR` blocks. An outer caller overrides an inner replacement. Two active replacements for the same target from the same owner are an error. Descendant paths resolve against the selected parent body. Only the selected body contributes operations, constants, state, and dependencies.
