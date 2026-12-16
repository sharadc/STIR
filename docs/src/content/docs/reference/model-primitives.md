---
title: Model primitives
description: Mathematical operations, layouts, masks and numerical conventions for model-specific primitives.
---

These operations are declared in model files. Follow a name to its STIR declaration for the full port shapes. Axes are zero-based. A last-axis operation applies independently to every preceding index.

For shared library operations see [Primitives](../primitives/). For fixed fills see [Scalar initializers](../state-and-bindings/#give-a-scalar-a-fixed-value).

## Attention

Scaled dot-product attention computes `softmax(scale * Q @ transpose(K) + bias) @ V` over keys, with dropout disabled. The default scale is the reciprocal square root of the head width. Head-major means batch, heads, tokens, features. Torch Boolean masks admit true keys. An entirely blocked row in Torch SDPA returns zeros.

| Declaration | Operation |
| --- | --- |
| [`cosmos3_edge_sdpa`](https://github.com/sharadc/STIR/blob/main/src/multimodal/cosmos3_edge/Alpamayo2-Edge-Robotics-Answer-Text.stir#L139) | Multiply head-major scores by scale. True entries of allowed[1,1,Q,T] admit keys, shared across heads. |
| [`hjepa_sequence_sdpa`](https://github.com/sharadc/STIR/blob/main/src/world/hjepa/hjepa_macro_actions.stir#L11) | Use default-scale attention with an additive key bias[B,HEADS,1,L] broadcast across query rows. No causal mask is added. |
| [`hjepa_vit_sdpa`](https://github.com/sharadc/STIR/blob/main/src/world/hjepa/hjepa_encoder.stir#L10) | Apply unmasked, noncausal head-major attention with an explicit score multiplier scale. |
| [`hy_simulmt_sdpa`](https://github.com/sharadc/STIR/blob/main/src/multimodal/hy_simulmt/hy_simulmt_audio.stir#L86) | Apply head-major attention with the supplied scale and additive mask[1,1,T,T]. Same-block scores receive zero and other scores receive the finite BF16 minimum. |
| [`jepa_masked_sdpa`](https://github.com/sharadc/STIR/blob/main/src/world/jepa_wms/jepa_pointmaze.stir#L14) | Cast query and key to the value dtype before default-scale attention. True entries in the shared Boolean mask[N,N] admit the current frame and earlier frames. |
| [`lewam_masked_sdpa`](https://github.com/sharadc/STIR/blob/main/src/world/lewam/lewam_blocks.stir#L9) | Apply default-scale attention and add the shared FP32 bias[B,1,N,N]. Zero admits the key and negative infinity blocks it. |
| [`muse_eagle4_masked_sdpa`](https://github.com/sharadc/STIR/blob/main/src/llm/muse/drafts/muse_eagle4_draft_body.stir#L53) | Apply head-major attention with explicit scale. The Boolean keep[Q,K] is shared by all heads and true admits the key. No extra causal mask is applied. |
| [`nanowhale_sdpa`](https://github.com/sharadc/STIR/blob/main/src/llm/deepseek/nanowhale/forward.stir#L18) | Apply head-major attention with q as query and kv as both keys and values. Multiply scores by scale and add bias[1,1,Q,Q]. The supplied bias provides all causal masking. |
| [`qantara_masked_sdpa`](https://github.com/sharadc/STIR/blob/main/src/world/qantara/qantara.stir#L15) | Use default-scale attention with a shared Boolean mask[L,L]. True admits the source key. Even columns are actions and odd columns are states. Both slots in the current block can see the selected modality in this and earlier blocks. |
| [`recurloop_sdpa`](https://github.com/sharadc/STIR/blob/main/src/llm/recurloop/recurloop_block.stir#L35) | Transpose token-major query[B,Q,H,128] and keys and values[B,L,H,128] to head-major order. Apply default-scale attention with an upper-left causal mask when CAUSAL=1 and no mask when CAUSAL=0. Return contiguous token-major output. |
| [`unlimited_svg_clip_sdpa`](https://github.com/sharadc/STIR/blob/main/src/multimodal/unlimited_svg/Unlimited-SVG-Prepared-Vision.stir#L121) | Apply unmasked, noncausal attention to [B,HEADS,T,HD] with the default head scale. |
| [`unlimited_svg_sam_sdpa`](https://github.com/sharadc/STIR/blob/main/src/multimodal/unlimited_svg/Unlimited-SVG-SAM-Encoder.stir#L185) | Use default-scale head-major attention with additive bias[B,H,T,T] containing the relative height and width scores. |
| [`vectabass_sdpa`](https://github.com/sharadc/STIR/blob/main/src/llm/vectabass/vectabass_denoiser.stir#L9) | Use default-scale head-major attention. True entries of visible[B,1,Q,Q] admit the corresponding keys across all heads. |

## Contraction

| Declaration | Operation |
| --- | --- |
| [`nanowhale_grouped_projection`](https://github.com/sharadc/STIR/blob/main/src/llm/deepseek/nanowhale/forward.stir#L20) | View weight as [G,RANK,WIDTH]. At every [B,Q,G] position multiply x by that group's transposed matrix, reducing WIDTH to yield RANK. Groups never mix. |
| [`unlimited_svg_sam_relative_contract`](https://github.com/sharadc/STIR/blob/main/src/multimodal/unlimited_svg/Unlimited-SVG-SAM-Encoder.stir#L183) | Dot grid[b,h,w,:] with table[h,k,:] for AXIS=0 or table[w,k,:] for AXIS=1. Reduce HD and return [B,S,S,S], with k last. |
| [`wavlm_add_scores`](https://github.com/sharadc/STIR/blob/main/src/audio/wavlm/wavlm_base.stir#L24) | For each of E rows compute bias + query @ key. Query has shape [F,K] and key is already transposed to [K,F]. Both coefficients in the batched product are 1. |

## Conversion

| Declaration | Operation |
| --- | --- |
| [`ernie_55_dsa_bf16`](https://github.com/sharadc/STIR/blob/main/src/llm/ernie55/ERNIE-5.5-Flash-BF16-Indexed-MLA.stir#L235) | Convert each element to BF16 using the bound Torch cast, preserving the shape. |
| [`phase_precision`](https://github.com/sharadc/STIR/blob/main/src/audio/aurora_tts/aurora_tts_ops.stir#L9) | Cast each phase in [1,T] to FP64 for WIDE=1 or FP32 for WIDE=0 before trigonometry. Preserve the time axis. |

## Elementwise

| Declaration | Operation |
| --- | --- |
| [`beam_dflash2_fma`](https://github.com/sharadc/STIR/blob/main/src/llm/beam/drafts/Beam-1.0-501B-A23B-DFlash2-body.stir#L9) | Compute a\*b+c element by element with a fused FP32 multiply-add. Round once to FP32 before the subsequent BF16 write. |
| [`clamp_upper`](https://github.com/sharadc/STIR/blob/main/src/audio/tiny_voca/tiny_voca_ops.stir#L5) | Clamp each input from above at the integer MAXIMUM. Leave smaller values unchanged. |
| [`log10`](https://github.com/sharadc/STIR/blob/main/src/audio/aurora_tts/aurora_tts_ops.stir#L3) | Apply log10 to every element and preserve shape. For real inputs, zero gives negative infinity and negative values give NaN. |
| [`mish`](https://github.com/sharadc/STIR/blob/main/src/world/tdmpc2/tdmpc2.stir#L5) | Compute x\*tanh(softplus(x)) elementwise over [B,D], using the Torch Mish activation. |
| [`rotary_angles`](https://github.com/sharadc/STIR/blob/main/src/vision/vjepa21/vjepa21_ops.stir#L6) | Multiply each position[B,H,N] by every frequency[F] without reduction, returning [B,H,N,F]. |
| [`vits_ceil`](https://github.com/sharadc/STIR/blob/main/src/audio/vits/vits_duration.stir#L17) | Round nonnegative frame lengths toward positive infinity in the input dtype, preserving exact integers. |

## Fill

| Declaration | Operation |
| --- | --- |
| [`cepstrum_buffer`](https://github.com/sharadc/STIR/blob/main/src/audio/tiny_voca/tiny_voca_ops.stir#L7) | Allocate zeros in the dtype and device of reference. Preserve batch and frame axes, replacing the last dimension with FFT. |
| [`diffcoder_zero_prefix`](https://github.com/sharadc/STIR/blob/main/src/llm/stable_diffcoder/stable_diffcoder_transfer.stir#L7) | Create zeros with the prototype logit row's shape [1,1,V], dtype and device. |
| [`djepa_time_positions`](https://github.com/sharadc/STIR/blob/main/src/world/djepa/djepa_transport.stir#L9) | Return FP32 linspace from 0 to 1 with T samples, including both endpoints when T > 1. A single sample is zero. |
| [`frame_ones`](https://github.com/sharadc/STIR/blob/main/src/audio/aurora_tts/aurora_tts_ops.stir#L6) | Create BF16 ones of shape [1,1,T] for the frame axis. |
| [`lewam_fill_matrix`](https://github.com/sharadc/STIR/blob/main/src/world/lewam/lewam_mot.stir#L11) | Fill [B,N] with the scalar value in the bound output dtype. |
| [`lewam_fill_sequence`](https://github.com/sharadc/STIR/blob/main/src/world/lewam/lewam_mot.stir#L12) | Fill [B,N,D] with the scalar value in the bound output dtype. |
| [`lewam_fill_vector`](https://github.com/sharadc/STIR/blob/main/src/world/lewam/lewam_mot.stir#L10) | Fill a vector of length B with the scalar value in the bound output dtype. |
| [`lewam_flow_time`](https://github.com/sharadc/STIR/blob/main/src/world/lewam/lewam_mot.stir#L13) | Return a length-B FP32 vector filled with NUMERATOR divided by DENOMINATOR. The denominator must be nonzero. |
| [`new_tile_ones`](https://github.com/sharadc/STIR/blob/main/src/multimodal/granite_docling/docling_500m_components.stir#L12) | Allocate one value of 1 for each of the N tiles in the dtype and device of x[N,D]. |
| [`new_zero_counts`](https://github.com/sharadc/STIR/blob/main/src/multimodal/granite_docling/docling_500m_components.stir#L11) | Allocate B zero counts in the dtype and device of x[N,D]. |
| [`new_zero_rows`](https://github.com/sharadc/STIR/blob/main/src/multimodal/granite_docling/docling_500m_components.stir#L10) | Allocate [B,D] zeros using the dtype and device of x[N,D]. |
| [`new_zeros_from_mask`](https://github.com/sharadc/STIR/blob/main/src/multimodal/qwen3_vl/qwen3_vl_mixed.stir#L11) | Allocate zeros of shape [V,D] in the dtype and device of x[N,D]. V is the total number of true positions in mask[B,Q]. |
| [`parvulus_solver_time`](https://github.com/sharadc/STIR/blob/main/src/world/parvulus/Parvulus.stir#L10) | Return a length-B FP32 vector filled with INDEX times the reciprocal of positive STEPS. One scalar solver time is shared across the batch. |
| [`pocketwam_fill`](https://github.com/sharadc/STIR/blob/main/src/world/pocketwam/pocketwam_trunk.stir#L10) | Fill [B,N] on the scalar's device. A Boolean input gives a Boolean matrix, otherwise the entries are int64. |
| [`pocketwam_time_vector`](https://github.com/sharadc/STIR/blob/main/src/world/pocketwam/PocketWAM-3M.stir#L8) | Broadcast the scalar time to B FP32 entries on the same device. |
| [`qantara_clean_time`](https://github.com/sharadc/STIR/blob/main/src/world/qantara/qantara.stir#L13) | Return [B,T] ones with the dtype and device of like[B]. All historical time slots represent clean data. |
| [`vits_zeros_like`](https://github.com/sharadc/STIR/blob/main/src/audio/vits/vits_layers.stir#L4) | Return a zero tensor in the shape, dtype and device of x. |

## Fourier transform

| Declaration | Operation |
| --- | --- |
| [`cepstrum_fft`](https://github.com/sharadc/STIR/blob/main/src/audio/tiny_voca/tiny_voca_ops.stir#L8) | Take the unnormalized real FFT along the final FFT samples of every [B,F] row and return complex bins 0 through floor(FFT/2). |
| [`fft_imaginary`](https://github.com/sharadc/STIR/blob/main/src/audio/tiny_voca/tiny_voca_ops.stir#L9) | Read the imaginary part of each complex element as a real tensor with the original shape. |
| [`rfft_audio`](https://github.com/sharadc/STIR/blob/main/src/audio/google_speech_embedding/google_speech_ops.stir#L3) | Compute the unnormalized real FFT of each frame on its last axis. Trim or zero-pad to FFT samples and return the nonnegative frequencies as complex values. |

## Framing

| Declaration | Operation |
| --- | --- |
| [`unfold_audio`](https://github.com/sharadc/STIR/blob/main/src/audio/google_speech_embedding/google_speech_ops.stir#L1) | Form a view of WINDOW samples beginning at each multiple of HOP along axis 0. Drop the incomplete last frame and use no padding. |

## Index

| Declaration | Operation |
| --- | --- |
| [`argsort_rows`](https://github.com/sharadc/STIR/blob/main/src/vision/vjepa21/vjepa21_ops.stir#L8) | Return ascending argsort indices along axis 1 of x[B,T]. Tied elements have no guaranteed relative order. |
| [`hjepa_clamp_window`](https://github.com/sharadc/STIR/blob/main/src/world/hjepa/hjepa_hierarchy.stir#L12) | Return min(x,LAST) elementwise. Clamp only the upper bound, preserving [R,S] and the index dtype. |
| [`hqwen3_mamba2_roll`](https://github.com/sharadc/STIR/blob/main/src/llm/amazon/hqwen3/Mamba2-primed-HQwen3-8B-Instruct-Prepared.stir#L12) | Roll the last axis of [B,C,KERNEL] by -1. The oldest row wraps to the last position before the following write. |
| [`index_columns`](https://github.com/sharadc/STIR/blob/main/src/audio/tiny_voca/tiny_voca_ops.stir#L6) | Select ids[T] on axis 1 of x[B,N] in the supplied order. Every row uses the same indices, including repeats. |
| [`mimi_rvq_code`](https://github.com/sharadc/STIR/blob/main/src/audio/mimi/Mimi-24k-Decoder.stir#L11) | Select the zero-based codebook INDEX on axis 1 of codes[B,K,F], leaving batch and frame axes in order. |
| [`nanowhale_cis_selection`](https://github.com/sharadc/STIR/blob/main/src/llm/deepseek/nanowhale/forward.stir#L16) | Select the same positions[Q] along axis 1 of both planes of [2,MAX_T,HALF], preserving order and repeats. |
| [`replace_rows`](https://github.com/sharadc/STIR/blob/main/src/multimodal/qwen3_vl/qwen3_vl_mixed.stir#L13) | Copy x[V,D] and replace true rows of mask[V] in order with values[N,D]. N must match the number of true rows. |
| [`replay_gather`](https://github.com/sharadc/STIR/blob/main/src/llm/perplexity/pplx_decider_flash_v1_3_isolated.stir#L50) | Gather rows of x[N,D] at each [R,L] index, preserving row order and repeated indices. Output shape is [R,L,D]. |
| [`replay_write`](https://github.com/sharadc/STIR/blob/main/src/llm/perplexity/pplx_decider_flash_v1_3_isolated.stir#L51) | Return x[N,D] with rows at indices[K] replaced by values[K,D]. Use distinct destination indices. Writes replace entire rows without accumulation. |
| [`select_mask`](https://github.com/sharadc/STIR/blob/main/src/multimodal/qwen3_vl/qwen3_vl_mixed.stir#L9) | Read x[B,Q] where the Boolean mask is true, in row-major order. N must equal the total number of true positions. |
| [`token_flags`](https://github.com/sharadc/STIR/blob/main/src/audio/tiny_voca/tiny_voca_ops.stir#L2) | Index the one-dimensional flags table with each token ID. Return one flag per [batch,token] position. |
| [`unlimited_svg_sam_relative_indices`](https://github.com/sharadc/STIR/blob/main/src/multimodal/unlimited_svg/Unlimited-SVG-SAM-Encoder.stir#L179) | Build a square table of integer offsets. At query i and key j store i-j+S-1, in the range 0 through 2\*S-2. |
| [`unlimited_svg_sam_relative_lookup`](https://github.com/sharadc/STIR/blob/main/src/multimodal/unlimited_svg/Unlimited-SVG-SAM-Encoder.stir#L180) | Look up a row of table[N,HD] for each of the S by S relative offsets. Return [S,S,HD]. |

## Masks

| Declaration | Operation |
| --- | --- |
| [`diffcoder_mark_transfer`](https://github.com/sharadc/STIR/blob/main/src/llm/stable_diffcoder/stable_diffcoder_transfer.stir#L12) | Create an all-false Boolean row of length N and write true at the K indices in selection. Token values supply no data. |
| [`diffcoder_mask_confidence`](https://github.com/sharadc/STIR/blob/main/src/llm/stable_diffcoder/stable_diffcoder_transfer.stir#L9) | Keep confidence where eligible is true and use negative infinity elsewhere, elementwise across the N token positions. |
| [`ernie_55_dsa_exclude_remote`](https://github.com/sharadc/STIR/blob/main/src/llm/ernie55/ERNIE-5.5-Flash-BF16-Indexed-MLA.stir#L231) | Preserve scores[B,Q,T] where remote[Q,T] is true and replace the other entries by negative infinity before ranking. |
| [`ernie_55_dsa_remote`](https://github.com/sharadc/STIR/blob/main/src/llm/ernie55/ERNIE-5.5-Flash-BF16-Indexed-MLA.stir#L230) | A key j is remote for query i when (T-Q+i)-j >= WINDOW. Return [Q,T] shared by all batches. Only the shape and device of bias are used. |
| [`ernie_55_dsa_scatter_true`](https://github.com/sharadc/STIR/blob/main/src/llm/ernie55/ERNIE-5.5-Flash-BF16-Indexed-MLA.stir#L232) | Create an all-false Boolean mask shaped like prototype[B,Q,T]. Scatter true along the last axis at the K selected indices of each row. Repeated indices remain true. |
| [`ernie_55_hca_negative_bias`](https://github.com/sharadc/STIR/blob/main/src/llm/ernie55/ERNIE-5.5-Flash-BF16-HCA.stir#L114) | Create an additive bias in x's dtype with the shape [B,1,Q,C] of invisible. True positions get negative infinity and the rest get zero. |
| [`hjepa_padding_bias`](https://github.com/sharadc/STIR/blob/main/src/world/hjepa/hjepa_macro_actions.stir#L9) | Form [B,L] in the dtype of like. Each true pad position gets negative infinity and every other position gets zero. |
| [`hjepa_window_in_bounds`](https://github.com/sharadc/STIR/blob/main/src/world/hjepa/hjepa_hierarchy.stir#L11) | Compare x with LIMIT elementwise and return true for x &lt; LIMIT. This check supplies only the upper bound. |
| [`logical_not`](https://github.com/sharadc/STIR/blob/main/src/audio/aurora_tts/aurora_tts_ops.stir#L4) | Invert every Boolean element, preserving the mask layout. |
| [`masked_fill`](https://github.com/sharadc/STIR/blob/main/src/audio/aurora_tts/aurora_tts_ops.stir#L5) | Broadcast x and mask. Write value where the mask is true and copy x elsewhere. |
| [`nanowhale_causal_bias`](https://github.com/sharadc/STIR/blob/main/src/llm/deepseek/nanowhale/forward.stir#L15) | Create [1,1,Q,Q] in x's dtype with negative infinity strictly above the diagonal and zero elsewhere. Broadcast across batches and heads. |
| [`wavlm_padding_bias`](https://github.com/sharadc/STIR/blob/main/src/audio/wavlm/wavlm_base.stir#L28) | Produce a BF16 [B,F] additive bias with negative infinity where missing is true and zero elsewhere. |

## Normalization

| Declaration | Operation |
| --- | --- |
| [`modernbert_biasless_layer_norm`](https://github.com/sharadc/STIR/blob/main/src/llm/granite/embedding/modernbert_encoder.stir#L13) (modernbert encoder, line 13) | Normalize each last-axis row of D features using its mean and population variance. Multiply by weight[D] after dividing centered values by sqrt(variance+epsilon). There is no additive bias. |
| [`modernbert_biasless_layer_norm`](https://github.com/sharadc/STIR/blob/main/src/llm/modernbert/modernbert_sequence_classifier.stir#L8) (modernbert sequence classifier, line 8) | Normalize each last-axis row of D features using its mean and population variance. Multiply by weight[D] after dividing centered values by sqrt(variance+epsilon). There is no additive bias. |
| [`recurloop_feedback_norm`](https://github.com/sharadc/STIR/blob/main/src/llm/recurloop/recurloop_decoder.stir#L10) | Normalize each last-axis row of [B,Q,D] as x/sqrt(mean(x\*x)+epsilon), with the supplied epsilon and no weight, bias or mean subtraction. |
| [`recurloop_head_norm`](https://github.com/sharadc/STIR/blob/main/src/llm/recurloop/recurloop_block.stir#L32) | Apply unweighted RMS normalization to each last-axis vector of 128 rotated features in [B,Q,H,128]. Use Torch RMSNorm's default epsilon for the computation dtype. Do not subtract a mean. |

## Reduction

| Declaration | Operation |
| --- | --- |
| [`ernie_55_dsa_row_max`](https://github.com/sharadc/STIR/blob/main/src/llm/ernie55/ERNIE-5.5-Flash-BF16-Indexed-MLA.stir#L234) | Take the maximum along the last axis of [B,H,Q,T] and keep that axis at size one. Discard the argmax indices. |

## Resize

| Declaration | Operation |
| --- | --- |
| [`aligned_linear1d`](https://github.com/sharadc/STIR/blob/main/src/audio/aurora_tts/aurora_tts_ops.stir#L8) | Linearly resample [1,C,T] along time to OUT samples with aligned corners. For OUT > 1, output i uses position i\*(T-1)/(OUT-1). A single output uses position zero. |
| [`resize_naflex_position_grid`](https://github.com/sharadc/STIR/blob/main/src/multimodal/lfm2_vl/naflex_vision.stir#L7) | Convert a [1,D,SIDE,SIDE] BF16 position grid to FP32. Resize each channel to [PH,PW] by antialiased bilinear interpolation with half-pixel centers and unaligned corners. Return FP32. |
| [`unlimited_svg_sam_crop`](https://github.com/sharadc/STIR/blob/main/src/multimodal/unlimited_svg/Unlimited-SVG-SAM-Encoder.stir#L178) | Take the top-left S by S region of x[B,P,P,D] and return contiguous storage. S must be at most P. |
| [`unlimited_svg_sam_linear_resize`](https://github.com/sharadc/STIR/blob/main/src/multimodal/unlimited_svg/Unlimited-SVG-SAM-Encoder.stir#L182) | Resample each channel of [1,HD,N] linearly to T samples using half-pixel centers with edge clamping. Cast to the bound output dtype after interpolation. |
| [`unlimited_svg_sam_pad`](https://github.com/sharadc/STIR/blob/main/src/multimodal/unlimited_svg/Unlimited-SVG-SAM-Encoder.stir#L176) | Zero-pad the bottom and right edges of x[B,S,S,D] by PAD each. Preserve the batch and channel dimensions. |

## Rotary tables

| Declaration | Operation |
| --- | --- |
| [`jepa_rotary_tables`](https://github.com/sharadc/STIR/blob/main/src/world/jepa_wms/jepa_rope.stir#L6) | Flatten the T frames in row-major order on a G by G grid, with column changing fastest. For each of time, row and column multiply the coordinate by frequencies 1/(10000^(2\*i/R)) for i from 0 to R/2-1. R is even. Generate frequencies in BF16, take cosine and sine of each angle and tile each half-width result twice to produce six [1,1,T\*G\*G,R] tables. |

## Search

| Declaration | Operation |
| --- | --- |
| [`search_frame_owner`](https://github.com/sharadc/STIR/blob/main/src/audio/tiny_voca/tiny_voca_ops.stir#L3) | For every frame in each batch row return the insertion index after all equal values in sorted ends. This is the count of end positions less than or equal to the frame index and can equal N. |

## Spline

| Declaration | Operation |
| --- | --- |
| [`rational_quadratic_spline_inverse`](https://github.com/sharadc/STIR/blob/main/src/audio/vits/vits_duration.stir#L12) | Independently invert a monotone rational quadratic spline for each [batch,channel,token]. Softmax each set of BINS width and height logits, applying a minimum fraction of 0.001 per bin, then scale to [-tail_bound,tail_bound]. Interior slopes are softplus(derivatives)+0.001 and endpoint slopes are 1. Locate x in the height intervals, solve the bin quadratic for its root in [0,1], and map that fraction onto the width interval. Return x outside the interval. Endpoints are fixed. |

## Split

| Declaration | Operation |
| --- | --- |
| [`jepa_adaln_chunks`](https://github.com/sharadc/STIR/blob/main/src/world/jepa_wms/jepa_pointmaze.stir#L9) | Split the last dimension into six adjacent D-wide views. Use shift, scale and gate for attention first, then shift, scale and gate for the MLP. |
| [`jepa_unbind_pairs`](https://github.com/sharadc/STIR/blob/main/src/world/jepa_wms/jepa_rope.stir#L11) | Unbind the final axis of length two into the even and odd components at each [B,H,N,P] position, in order. |
| [`lewm_chunk3`](https://github.com/sharadc/STIR/blob/main/src/world/lewm/lewm.stir#L9) | Take consecutive D-wide views of the last axis of x[B,T,3\*D] as first, second and third. |
| [`lewm_chunk6`](https://github.com/sharadc/STIR/blob/main/src/world/lewm/lewm.stir#L12) | Split the last dimension into six consecutive D-wide views. Return shift, scale and gate for attention followed by shift, scale and gate for the MLP. |
| [`unbind_qkv`](https://github.com/sharadc/STIR/blob/main/src/world/genie_v0/genie_v0.stir#L9) | Unbind axis 2 of [B,N,3,HEADS,HD] into query, key and value, in that order. Preserve the head layout. |

## Stack

| Declaration | Operation |
| --- | --- |
| [`concat_prosody`](https://github.com/sharadc/STIR/blob/main/src/audio/tiny_voca/tiny_voca_ops.stir#L10) | Concatenate the three singleton feature channels pitch, voice and energy in that order on the last axis of [B,F,1]. |
| [`djepa_candidate_features`](https://github.com/sharadc/STIR/blob/main/src/world/djepa/djepa_relational.stir#L9) | Concatenate lewm, td, lewm_rank and td_rank on the feature axis in that order. The two D-wide vectors precede the two scalar ranks per candidate. |
| [`djepa_stack_transport_features`](https://github.com/sharadc/STIR/blob/main/src/world/djepa/djepa_transport.stir#L11) | Append a last axis to [B,C,T] containing lewm_rank, td_rank, target_rank, gate and time, in that order. |
| [`jepa_stack_pairs`](https://github.com/sharadc/STIR/blob/main/src/world/jepa_wms/jepa_rope.stir#L14) | Stack first then second on a new axis after [B,H,N,P]. Each pair is stored in that order. |
| [`qantara_pair`](https://github.com/sharadc/STIR/blob/main/src/world/qantara/qantara.stir#L9) (qantara, line 9) | Stack action[B,N] and state[B,N] on axis 2, in that order. The result has shape [B,N,2]. |
| [`qantara_pair`](https://github.com/sharadc/STIR/blob/main/src/world/qantara/qantara.stir#L10) (qantara, line 10) | Stack action[B,N,D] and state[B,N,D] on axis 2, in that order. The D features remain last. |
| [`stack_channels`](https://github.com/sharadc/STIR/blob/main/src/audio/aurora_tts/aurora_tts_ops.stir#L7) | Stack position and log_duration, in that order, on axis 1. Each frame has two channels. |
| [`stack_frame_features`](https://github.com/sharadc/STIR/blob/main/src/audio/tiny_voca/tiny_voca_ops.stir#L4) | Stack position, remaining and log_length on the last axis of [B,T] to form triples. |
| [`stack_rotary`](https://github.com/sharadc/STIR/blob/main/src/audio/tiny_voca/tiny_voca_ops.stir#L1) | Stack real then imaginary on a new last axis of length two, preserving [B,H,T,R]. |
| [`stack_rotary_pair`](https://github.com/sharadc/STIR/blob/main/src/vision/vjepa21/vjepa21_ops.stir#L2) | Stack first then second along a new final axis of length two after [B,H,N,F]. |
| [`voice2policy_stack_feature_layer`](https://github.com/sharadc/STIR/blob/main/src/audio/voice2policy/Voice2Policy-Audio-Reader.stir#L10) | Stack a single [B,T,1024] feature tensor at axis 0 to preserve a leading layer dimension of length 1. |
