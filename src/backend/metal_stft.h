#pragma once

// Metal DFT kernel for the harmonic STFT (Part B of cpu_harmonic_stft).
// Part A (harmonic synthesis) remains on CPU due to its sequential phase
// recurrence. Part B — the DFT over (k, frame) pairs — is perfectly
// parallel and is dispatched here as a 2D Metal kernel.
//
// Only available when KOKOPOP_HAS_METAL is defined.
// Implemented in metal_stft.mm (Objective-C++).

#ifdef KOKOPOP_HAS_METAL

struct MetalStftState;

// Create / destroy.
// n_fft and hop must match KOKOPOP_STFT_N / KOKOPOP_STFT_HOP.
// Returns nullptr on failure.
MetalStftState * metal_stft_create(int n_fft, int hop);
void             metal_stft_destroy(MetalStftState *);

// Compute the magnitude+phase DFT for every (k, frame) pair.
//
//   source    : [n_samples]          float (windowed harmonic waveform,
//                                    output of Part A)
//   har_data  : [22 * target_frames] float — written by this call.
//               Layout mirrors cpu_harmonic_stft:
//                 magnitude : har_data[k * target_frames + frame]
//                             for k = 0 .. n_fft/2
//                 phase     : har_data[(k + n_fft/2 + 1) * target_frames + frame]
//                             for k = 0 .. n_fft/2
//
// Returns false, leaving har_data untouched, when the GPU did not run it.
[[nodiscard]] bool metal_stft_compute(
    MetalStftState * state,
    const float    * source,
    float          * har_data,
    int              n_samples,
    int              target_frames);

// Compute the inverse STFT on the GPU.
//
//   post   : [22 * n_frames] float — same layout as the input to cpu_istft:
//              log-magnitude : post[k * n_frames + frame]  for k = 0..n_fft/2
//              phase         : post[(k + n_fft/2+1) * n_frames + frame]
//   output : [out_len] float — normalized audio samples in [-1, 1]
//
// Three Metal passes: IDFT per (frame, n) → overlap-add → normalize+clamp.
// Returns false, leaving output untouched, when the GPU did not run it.
[[nodiscard]] bool metal_istft_compute(
    MetalStftState * state,
    const float    * post,
    float          * output,
    int              n_frames,
    int              out_len);

#endif // KOKOPOP_HAS_METAL
