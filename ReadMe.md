# STIR

**Symbolic Transformer IR** is a declarative language for neural-network graphs,
with an initial focus on transformers. A STIR program describes how modules
connect and what shapes their tensors must satisfy.

During elaboration, STIR resolves structural parameters, expands repeated modules,
and validates the completed graph. Tensor ranks are fixed, while dimensions can
depend on runtime values. For example, an attention cache can grow within a declared
capacity and use a different sequence length for each row in a batch.

STIR also describes state transitions. The state name reads the entry value and
`next(state)` describes the value to carry into the next invocation. Backends bind
weight values, numerical datatypes, and primitive implementations.

## Documentation

- Follow a projection from its input and weight shapes to an inferred output. [A first module](https://sharadc.github.io/STIR/getting-started/)
- Read the rules for modules, shapes, control flow, and state. [Language reference](https://sharadc.github.io/STIR/)
- Browse [Public Models](https://sharadc.github.io/STIR/models/) by use case and architecture family.
- Find the STIR entry for a checkpoint in the [Hugging Face Model Map](https://sharadc.github.io/STIR/models/hugging-face/).
- Build the documentation site locally or publish it to GitHub Pages. [Documentation site](docs/README.md)

## STIR sources

- Read the projection, runtime conditional, optional exact division, and loop examples. [Teaching programs](example/)
- Browse the Llama 2, 3, and 4 entry points and shared decoders. [Llama programs](src/llm/llama/)
- Read the ResNet-18 and ResNet-50 entry points and their residual blocks. [ResNet programs](src/vision/resnet/)
- Inspect the imported primitive and dimension contracts. [Torch contracts](src/torch/)
