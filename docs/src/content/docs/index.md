---
title: Symbolic Transformer IR
description: Learn how STIR describes neural-network graphs, tensor shapes, and state.
---

STIR is a declarative language for describing neural networks, with an initial focus on transformers. A STIR program defines a graph of operations and the shape contracts for the tensors flowing between them. **Elaboration** resolves parameters, expands generated modules, and checks that the completed connections and shapes agree.

STIR can express graphs whose tensor sizes vary between calls. For example, an attention cache can grow up to a declared capacity, and each sequence in a batch can have its own cached length. The source describes these relationships and the state transition. A backend binds datatypes, constants, and primitive implementations.

## Read a STIR program

[Build a projection](./getting-started/) to see how a module connects its inputs, a weight, and an inferred output.

Use the language reference when writing a contract or composing a model.

- Describe module interfaces, parameters, and connections. [Modules](./reference/modules/)
- Declare backend operations and use their shape contracts. [Primitives](./reference/primitives/)
- Group related tensors into ports, constants, and state. [Bundles](./reference/bundles/)
- Express runtime sizes, capacity bounds, and per-row lengths. [Shapes and extents](./reference/shapes/)
- Calculate dimensions from scalar values and whole shapes. [Shape functions](./reference/shape-functions/)
- Generate repeated blocks and express runtime branches and loops. [Control flow](./reference/control-flow/)
- Declare weights and persistent caches. [Constants and state](./reference/state-and-bindings/)

## Examples

- Follow a loop carry through a runtime branch and a structural replacement. [Runtime regions](./examples/runtime-regions/)
- Browse [Public Models](./models/) by use case and architecture family.
- Look up a checkpoint in the [Hugging Face Model Map](./models/hugging-face/).
