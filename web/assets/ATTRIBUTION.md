# Third-party 3D assets

## opensim_hand.bin / opensim_hand.json (hand bones)

- **What:** 27 bone surface meshes of a right hand: 8 carpals (scaphoid, lunate, triquetrum, pisiform, trapezium,
  trapezoid, capitate, hamate), 5 metacarpals, and 14 phalanges (thumb proximal and distal, plus the proximal, middle
  and distal phalanges of fingers 2-5). They were converted from VTK PolyData (`.vtp`). The coordinates were mapped
  to the viewer's frame in cm and each long bone was re-expressed in a bone-local frame. The shapes are unchanged:
  no smoothing or decimation. Conversion script: `viewer/tools/convert_opensim_hand.py`.
- **Source files:** `https://raw.githubusercontent.com/opensim-org/opensim-models/master/Geometry/arm_r_<bone>.vtp`.
  These are the meshes used by the OpenSim *Arm26* model, `Models/Arm26/arm26.osim`, in the GitHub repository
  opensim-org/opensim-models. Downloaded 2026-11-04.
- **Licence:** Creative Commons Attribution 3.0 (CC BY 3.0), http://creativecommons.org/licenses/by/3.0/. It is
  stated in the `<credits>` element of `arm26.osim`: "License: Creative Commons (CCBY 3.0). You are free to distribute,
  remix, tweak, and build upon this work, even commercially, as long as you credit us for the original creation."
- **Authors / credit:** The OpenSim Development Team (Reinbolt, J; Seth, A; Habib, A; Hamner, S), adapted from a
  model originally created by Kate Holzbaur.
- **Cite:** Holzbaur, K.R.S., Murray, W.M., Delp, S.L. A Model of the Upper Extremity for Simulating Musculoskeletal
  Surgery and Analyzing Neuromuscular Control. *Annals of Biomedical Engineering* 33, 829-840 (2005).
- **Changes made:** format conversion, a change of axes and units (OpenSim metres, y along the arm, become viewer
  cm, x along the arm), and per-bone local frames. At runtime each bone is stretched between the simulator's joint
  positions and scaled to the subject's hand width.

Not used: the Arm26 radius and ulna meshes (`arm_r_radius.vtp`, `arm_r_ulna.vtp`) have only about 210 vertices each.
The forearm bones are therefore procedural (`viewer/limb.js`) and placed to match `sim/anatomy.py`.

All other geometry (skin, radius/ulna, muscles, nerves, electrodes) is procedural code in this repository.
