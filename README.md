# ECE335 interactive notebooks (GitHub Pages)

Public course site: **https://ece335.github.io**

Marimo **source** notebooks live in [ECE335/interactive-notebooks](https://github.com/ECE335/interactive-notebooks) (`lectures/`). This repository publishes the WASM HTML.

**For agents:** the full create/export checklist is [AGENT.md](https://github.com/ECE335/interactive-notebooks/blob/main/AGENT.md) in the source repo.

| Notebook | Source | URL |
|:---|:---|:---|
| Crystal Lattices | [lectures/crystal-lattices](https://github.com/ECE335/interactive-notebooks/tree/main/lectures/crystal-lattices) | [ece335.github.io/crystal-lattice](https://ece335.github.io/crystal-lattice) |
| Miller Indices | [lectures/miller-indices](https://github.com/ECE335/interactive-notebooks/tree/main/lectures/miller-indices) | [ece335.github.io/miller-indices](https://ece335.github.io/miller-indices) |
| Packing Density in Crystals | [lectures/packing-density](https://github.com/ECE335/interactive-notebooks/tree/main/lectures/packing-density) | [ece335.github.io/packing-density](https://ece335.github.io/packing-density) |
| Quantum Physics | [lectures/quantum-intro](https://github.com/ECE335/interactive-notebooks/tree/main/lectures/quantum-intro) | [ece335.github.io/quantum-intro](https://ece335.github.io/quantum-intro) |
| Energy Bands | [lectures/energy-bands](https://github.com/ECE335/interactive-notebooks/tree/main/lectures/energy-bands) | [ece335.github.io/energy-bands](https://ece335.github.io/energy-bands) |
| Density of States and Fermi–Dirac Statistics | [lectures/density-of-states](https://github.com/ECE335/interactive-notebooks/tree/main/lectures/density-of-states) | [ece335.github.io/density-of-states](https://ece335.github.io/density-of-states) |
| Extrinsic Semiconductor | [lectures/extrinsic-equilibrium](https://github.com/ECE335/interactive-notebooks/tree/main/lectures/extrinsic-equilibrium) | [ece335.github.io/extrinsic-equilibrium](https://ece335.github.io/extrinsic-equilibrium) |
| Band Bending | [lectures/band-bending](https://github.com/ECE335/interactive-notebooks/tree/main/lectures/band-bending) | [ece335.github.io/band-bending](https://ece335.github.io/band-bending) |
| Carrier Diffusion | [lectures/diffusion-continuity](https://github.com/ECE335/interactive-notebooks/tree/main/lectures/diffusion-continuity) | [ece335.github.io/diffusion-continuity](https://ece335.github.io/diffusion-continuity) |
| pn Junction under Applied Bias | [lectures/pn-junction-bias](https://github.com/ECE335/interactive-notebooks/tree/main/lectures/pn-junction-bias) | [ece335.github.io/pn-junction-bias](https://ece335.github.io/pn-junction-bias) |
| Junction Capacitance | [lectures/junction-capacitance](https://github.com/ECE335/interactive-notebooks/tree/main/lectures/junction-capacitance) | [ece335.github.io/junction-capacitance](https://ece335.github.io/junction-capacitance) |
| pn Junction Current | [lectures/pn-junction-current](https://github.com/ECE335/interactive-notebooks/tree/main/lectures/pn-junction-current) | [ece335.github.io/pn-junction-current](https://ece335.github.io/pn-junction-current) |
| Metal–Semiconductor Junction | [lectures/metal-semiconductor](https://github.com/ECE335/interactive-notebooks/tree/main/lectures/metal-semiconductor) | [ece335.github.io/metal-semiconductor](https://ece335.github.io/metal-semiconductor) |
| MOS Capacitor | [lectures/mos-capacitor](https://github.com/ECE335/interactive-notebooks/tree/main/lectures/mos-capacitor) | [ece335.github.io/mos-capacitor](https://ece335.github.io/mos-capacitor) |
| MOSFET I–V | [lectures/mosfet-iv](https://github.com/ECE335/interactive-notebooks/tree/main/lectures/mosfet-iv) | [ece335.github.io/mosfet-iv](https://ece335.github.io/mosfet-iv) |
| pn Junction under Illumination and Solar Cells | [lectures/pn-junction-light](https://github.com/ECE335/interactive-notebooks/tree/main/lectures/pn-junction-light) | [ece335.github.io/pn-junction-light](https://ece335.github.io/pn-junction-light) |
| Bipolar Junction Transistor | [lectures/bjt](https://github.com/ECE335/interactive-notebooks/tree/main/lectures/bjt) | [ece335.github.io/bjt](https://ece335.github.io/bjt) |

## Adding a notebook later

1. Add the marimo `.py` file in `ECE335/interactive-notebooks` under `lectures/<topic>/`.
2. Export with `marimo export html-wasm … --mode run` into a root folder here named for the public URL.
3. Add a card to `index.html`.
