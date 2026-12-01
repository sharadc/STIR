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

```text
static ATTENTION = 1;
static MIXER = 2;
static PLAN = [{kind: ATTENTION, heads: 8}, {kind: MIXER, width: 32}];
```

Use `PLAN[i].kind` to inspect a layer, `len(PLAN)` for a structural loop bound, or `contains(PLAN, kind=ATTENTION)` to select a structural branch. A concrete or abstract module can receive the plan through a `static` parameter. Pass individual integer fields to primitives.

### Primitive extent parameters

An unmarked primitive parameter can bind a static integer, scalar runtime extent, or jagged dimension descriptor. Inference uses exact input extents, including a shape descriptor's actual extent for an anonymous bounded dimension.

```text
primitive module scale_vector<N>(in x[N], in factor[], out y[N]);

module scale_sequence(in extent count[], in x[count], in factor[], out y)
{
    scaled = scale_vector<N=count>(x=x, factor=factor, y=y);
}
```

Here the call could omit `N=count` because the input shape determines `N`. A parameter marked `static` in a primitive declaration requires a compile-time integer, even when it has no bearing on the shape. [Generic primitives](../shape-functions/#generic-primitive-contracts) also accept fixed-length tuple parameters.

If a runtime-produced value supplies a primitive parameter, its producer must run before the primitive. This dependency applies even to a primitive with no input ports.

## Imports and overloads

Import names with `from namespace import name;` and use `as` to give an imported definition a local name. A dotted namespace such as `math_ops.linear` maps to a source path such as `math_ops/linear.stir`. Imports apply to modules, parameter functions, and dimension functions. A module import brings its entire overload family. Imported names must be unique in the local scope.

An overload signature consists of the module name and the ordered input ranks and extent qualifiers. A generic input may capture a whole shape in place of a fixed rank. Scalars count as rank-zero inputs. All definitions with the same number of inputs must use the same input names in the same order, and a port name keeps its direction across the family.

After collecting inline arguments and separate input connections, elaboration selects a definition in this order.

1. Eliminate candidates with incompatible input counts, ranks, or extent qualifiers. An ordinary input can accept an extent value as a fallback.
2. Prefer a rank pattern that is at least as specific on every input and stricter on at least one. Incomparable matching rank patterns are ambiguous.
3. For identical rank patterns, prefer an exact qualifier match at the first differing input. With inputs `a` and `b` both extent-qualified, an overload requiring extent on `a` and an ordinary `b` wins over one requiring extent only on `b`.

Outputs, bounds, parameter values, and datatypes play no part in overload selection. Selection waits for input ranks or qualifiers that could change the choice. A parameter or shape error in the chosen definition is reported at that call.

## Implementation replacement

Use `replace path with provider;` to select the implementation of a concrete or abstract descendant instance. Primitive instances retain their external identities.

```text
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
