Methods
=======

Spatial Domain
--------------
* **Adaptive LSB**: Uses Multi-bit LSB routing combined with edge-detection.
* **PVD-Plus**: A Pixel-Value Differencing evolution optimized for complex textures.
* **HILL Cost**: High-pass, Low-pass, Low-pass filtering (state of the art).
* **Matrix F5**: Hamming code matrix optimization for spatial data.
* **HILL STC**: Syndrome-Trellis scaling over HILL cost maps (Rust accelerated).

Frequency Domain
----------------
* **DCT JSteg**: Modifies middle-frequency DCT coefficients.
* **DWT Subband**: Modifies wavelet-domain energy.
* **JPEG Robust**: Uses redundant embedding and ECC to survive multiple compressions.
* **Spread Spectrum**: Pseudo-noise sequence modulation for extreme reliability.

Audio Domain
------------
* **LSB PCM**: Direct time-domain modification.
* **Phase Coding**: Frequency-domain phase manipulation.
* **Echo Hiding**: Modifies the cepstrum to add overlapping echoes.

Document and Video
------------------
* **Linguistic**: Edits trailing whitespace properties of text.
* **PDF Meta**: Safe injection into post-EOF binary limits.
* **HTML Semantic**: Modifies comment schemas.
* **Video LSB**: Spatial steganography using frame-by-frame LSB replacement with a password-seeded PRNG permutation. Uses the SVID_LSB lossless container.
* **Motion Vector**: Modulates the parity of phase-correlation motion vectors (dx+dy mod 2) with minimum-distortion pixel shifts. Uses the SVID_MV lossless container.
* **H.264 NAL**: Encodes messages natively into H.264 NAL SEI units parsing raw video streams.

Network
-------
* **TCP ISN**: Encodes data directly into TCP Initial Sequence Numbers over raw sockets.
