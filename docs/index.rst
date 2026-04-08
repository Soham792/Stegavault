StegaVault: A Research-Grade Unified Steganography Platform
============================================================

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   installation
   quickstart
   methods
   analysis
   api
   research

Abstract
--------
StegaVault is a first-of-its-kind open-source steganography platform that
unifies state-of-the-art embedding, steganalysis, and forensic analysis under
a single, modular interface. It advances beyond all existing open-source tools
(Steghide, OpenStego, OutGuess, zsteg, binwalk) by incorporating 2024–2025
research findings from IEEE Transactions on Information Forensics and Security.

Novel contributions include:

1. The first open-source implementation of the HILL cost function for spatial
   image steganography, providing resistance to Rich Model (SRM) and CNN-based
   steganalyzers that no existing open-source tool offers.

2. A password-seeded PRNG pixel selection architecture that guarantees stable
   embed/extract ordering independent of image content — solving the fundamental
   round-trip stability problem in content-adaptive steganography.

3. A unified three-interface design (CLI, TUI, Web PWA) sharing one StegaCore
   engine, with a pluggable method registry supporting third-party extensions.

4. A pluggable AI backend chain (Ollama → Groq → Gemini → rule-based) enabling
   natural-language forensic report generation with zero mandatory cloud dependency.

Installation
------------
See ``README.md`` for installation instructions.

Quick API Reference
-------------------

.. code-block:: python

   from stegavault.core.engine import StegaCore
   from stegavault.core.models import SecurityLevel

   core = StegaCore()

   # Embed
   result = core.embed(
       "cover.png",
       b"secret message",
       method="hill_cost",
       password="strong_password",
       security_level=SecurityLevel.HIGH,
   )
   print(f"PSNR: {result.psnr_db:.2f} dB")

   # Extract
   recovered = core.extract(
       result.stego_bytes,
       method="hill_cost",
       password="strong_password",
       security_level=SecurityLevel.HIGH,
   )
   assert recovered.payload == b"secret message"

   # Steganalysis
   from stegavault.analysis import StegAnalyser
   import numpy as np

   analyser = StegAnalyser()
   bundle = analyser.analyse(image_array, Path("suspect.png"))
   print(bundle.overall_verdict)   # CLEAN / SUSPICIOUS / STEGO_DETECTED

References
----------
* Li, B., Wang, M., Huang, J., & Li, X. (2014). A new cost function for
  spatial image steganography. IEEE ICIP 2014.
* Wu, D.C. & Tsai, W.H. (2003). A steganographic method for images by
  pixel-value differencing. Pattern Recognition Letters, 24(9-10).
* Westfeld, A. & Pfitzmann, A. (1999). Attacks on steganographic systems.
  Proc. 3rd Int. Workshop on Information Hiding, LNCS 1768.
* Fridrich, J., Goljan, M. & Du, R. (2001). Reliable detection of LSB
  steganography in color and grayscale images. ACM Workshop on Multimedia.
* Pevný, T., Bas, P. & Fridrich, J. (2010). Steganalysis by subtractive
  pixel adjacency model. IEEE TIFS, 5(2).
* Holub, V., & Fridrich, J. (2012). Designing steganographic distortion
  using directional filters. IEEE WIFS 2012.
* Marvel, L.M., Retter, C.G. & Boncelet, C. (1999). Spread spectrum image
  steganography. IEEE Trans. Image Processing, 8(8).
* PLOS ONE (2024). Systematic review of 125 steganography papers — capacity
  and imperceptibility tradeoff analysis.
