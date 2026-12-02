---
title: Bundles
description: Group named tensors into module ports, constants, and persistent state.
---

A bundle groups related tensors under named fields. Use the same bundle declaration for a port or resource wherever those fields travel together. Each field has a tensor shape or names a nested bundle.

## Declare and connect bundles

Declare a bundle with `bundle` and use it after a port or resource name. Bundle parameters supply dimensions to its fields, including fields in nested bundles.

```stir
bundle key_value<N, D> {
    keys[N, D];
    values[N, D];
}

bundle attention_input<N, D> {
    cache: key_value<N, D>;
    query[D];
}

module copy_pair<N, D>(
    in src: key_value<N, D>,
    out dst: key_value<N, D>
)
{
    dst = src;
}

module forward_cache(
    in input: attention_input<3, 4>,
    out cache: key_value<3, 4>,
    out keys[3, 4]
)
{
    copied = copy_pair(src=input.cache, dst=cache);
    keys = copied.dst.keys;
}
```

The call connects `input.cache` to `copied.src` as a whole. Both source fields have shape `[3, 4]`, so the call infers `N=3` and `D=4`. The output argument connects both fields of `copied.dst` to `cache`. The last connection uses a dotted path to read just the keys. Both `cache.keys` and the separate output `keys` have shape `[3, 4]`.

## Group constants and update state

In a module with parameters `N` and `D`, `const initial: key_value<N, D>;` declares two immutable tensors named `initial.keys` and `initial.values`. Their contents are bound externally.

A state bundle uses the same field paths for entry and next-state values. This program updates just the keys.

```stir
bundle key_value<N, D> {
    keys[N, D];
    values[N, D];
}

module replace_keys<N, D>(
    in replacement: key_value<N, D>,
    out current: key_value<N, D>
)
{
    state cache: key_value<N, D>;

    next(cache.keys) = replacement.keys;
    current = next(cache);
}
```

For `N=3` and `D=4`, both output fields have shape `[3, 4]`. `current.keys` uses the replacement keys, and `current.values` holds the entry value of `cache.values`.

Add `next(cache) = replacement;` to the same body and the checker rejects two active updates to `cache.keys`. A whole-bundle update already updates each of its fields.

## How bundles elaborate

Elaboration expands a bundle declaration into individual tensor fields. Whole-bundle connections match named field paths, and each matched field follows the usual shape and single-producer rules. A qualifier on the bundle declaration, such as `in extent`, applies to each field.

Both arms of a whole-bundle conditional must have identical named fields. Bundle expansion checks this layout before a structural `?` selects an arm. A runtime `??` selects the corresponding fields together. [Runtime shape rules](../control-flow/#runtime-value-selection)

Use bundles for tensors that share an interface. Use static records for integer configuration such as layer kinds and widths. [Static records and lists](../modules/#static-records-and-lists)
